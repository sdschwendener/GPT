use anyhow::{ensure, Context, Result};
use axum::{
    body::Body,
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use candle_core::{quantized::gguf_file, Device, Tensor};
use candle_transformers::{generation::LogitsProcessor, models::quantized_llama};
use hearth::{
    artifact::{read_json, Artifact, Message},
    data,
    network::Network,
    training,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, Mutex};
use tokio_stream::wrappers::ReceiverStream;
mod jobs;

enum Weights {
    Dense(Box<Network>),
    Gguf(Box<quantized_llama::ModelWeights>),
}
struct Engine {
    weights: Weights,
    device: Device,
}
#[derive(Clone)]
struct App {
    engine: Option<Arc<Mutex<Engine>>>,
    artifact: Option<Arc<Artifact>>,
    info: Value,
    jobs: Arc<jobs::Jobs>,
}
fn load(path: &Path) -> Result<(Engine, Artifact)> {
    let mut a = Artifact::open(path)?;
    let device = training::device(&std::env::var("HEARTH_DEVICE").unwrap_or_else(|_| {
        if cfg!(feature = "cuda") {
            "cuda:0".into()
        } else {
            "cpu".into()
        }
    }))?;
    let weights = if a.cfg.model.is_dir() {
        let model = Network::load(&a, &device, "frozen", 0, 0)?;
        a.cfg.context = model.cfg.max_position_embeddings;
        Weights::Dense(Box::new(model))
    } else {
        let mut file = File::open(&a.cfg.model)?;
        let ct = gguf_file::Content::read(&mut file)?;
        if ct
            .metadata
            .get("general.architecture")
            .context("missing architecture")?
            .to_string()?
            == "qwen35"
        {
            let packed = std::env::var("HEARTH_QWEN_Q4").as_deref() == Ok("1");
            let mode = if packed { "packed" } else { "frozen" };
            let model = Network::load(&a, &device, mode, 0, 0)?;
            a.cfg.context = model.cfg.max_position_embeddings;
            Weights::Dense(Box::new(model))
        } else {
            a.cfg.context = a
                .cfg
                .context
                .min(
                    ct.metadata
                        .get("llama.context_length")
                        .context("missing context")?
                        .to_u32()? as usize,
                )
                .min(quantized_llama::MAX_SEQ_LEN);
            Weights::Gguf(Box::new(quantized_llama::ModelWeights::from_gguf(
                ct, &mut file, &device,
            )?))
        }
    };
    ensure!(a.cfg.context >= 2, "checkpoint has no usable context");
    a.prompt(&[Message {
        role: "user".into(),
        content: "Hello".into(),
    }])
    .context("template preflight")?;
    Ok((Engine { weights, device }, a))
}
#[derive(Deserialize)]
struct Request {
    messages: Vec<Message>,
    #[serde(default = "default_limit")]
    max_tokens: usize,
    #[serde(default = "default_temp")]
    temperature: f64,
    seed: Option<u64>,
    #[serde(default)]
    delta: bool,
    #[serde(default)]
    stream: bool,
    model: Option<String>,
}
fn default_limit() -> usize {
    256
}
fn default_temp() -> f64 {
    0.7
}
type Tx = mpsc::Sender<Result<String, std::io::Error>>;
struct Output {
    text: String,
    count: usize,
    reason: &'static str,
    ttft: f64,
}
impl Engine {
    fn generate(
        &mut self,
        a: &Artifact,
        r: &Request,
        mut ids: Vec<u32>,
        tx: &Tx,
        mut chunk: impl FnMut(&str, &str) -> Result<()>,
    ) -> Result<Output> {
        let budget = r.max_tokens.min(a.cfg.context - ids.len());
        let seed = r.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        });
        let mut sampler = LogitsProcessor::new(seed, Some(r.temperature), None);
        let mut cache = vec![];
        let mut decoder = a.tok.decode_stream(true);
        let mut text = String::new();
        let mut generated = Vec::new();
        let mut pending_decode = false;
        let mut pos = 0;
        let mut count = 0;
        let mut reason = "length";
        let mut ttft = 0.;
        let began = Instant::now();
        for i in 0..budget {
            ensure!(!tx.is_closed(), "client disconnected");
            let logits = match &mut self.weights {
                Weights::Dense(w) => w.forward(&ids, ids.len() - 1, pos, Some(&mut cache))?,
                Weights::Gguf(w) => w.forward(
                    &Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?,
                    pos,
                )?,
            };
            pos += ids.len();
            let id = sampler.sample(&logits.squeeze(0)?)?;
            if i == 0 {
                ttft = began.elapsed().as_secs_f64();
            }
            if a.cfg.stop_ids.contains(&id) {
                reason = "stop";
                break;
            }
            count += 1;
            ids.clear();
            ids.push(id);
            generated.push(id);
            if let Some(part) = decoder.step(id).map_err(anyhow::Error::msg)? {
                text += &part;
                chunk(&text, &part)?;
                pending_decode = false;
            } else {
                pending_decode = true;
            }
        }
        if pending_decode {
            let final_text = a.tok.decode(&generated, true).map_err(anyhow::Error::msg)?;
            let tail = final_text
                .strip_prefix(&text)
                .context("streaming decoder prefix changed")?;
            if !tail.is_empty() {
                chunk(&final_text, tail)?;
            }
            text = final_text;
        }
        Ok(Output {
            text,
            count,
            reason,
            ttft,
        })
    }
}
type ApiError = (StatusCode, Json<Value>);
fn err(code: StatusCode, msg: impl ToString) -> ApiError {
    (code, Json(json!({"error":{"message":msg.to_string()}})))
}
async fn complete(s: App, r: Request, openai: bool) -> Result<Response, ApiError> {
    let a = s
        .artifact
        .ok_or_else(|| err(StatusCode::SERVICE_UNAVAILABLE, "no model loaded"))?;
    if openai && r.model.as_deref() != Some(&a.cfg.name) {
        return Err(err(StatusCode::NOT_FOUND, "unknown model"));
    }
    if !(1..=4096).contains(&r.max_tokens) || !(0.0..=2.0).contains(&r.temperature) {
        return Err(err(StatusCode::BAD_REQUEST, "invalid generation settings"));
    }
    let mut engine = s
        .engine
        .unwrap()
        .try_lock_owned()
        .map_err(|_| err(StatusCode::TOO_MANY_REQUESTS, "engine busy"))?;
    let prep = a.clone();
    let (r, ids) = tokio::task::spawn_blocking(move || {
        let ids = prep.prompt(&r.messages)?;
        Ok::<_, anyhow::Error>((r, ids))
    })
    .await
    .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    let n = ids.len();
    if n == 0 || n >= a.cfg.context {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "conversation exceeds model context",
        ));
    }
    let (tx, rx) = mpsc::channel(4);
    let sse = openai && r.stream;
    let buffered = openai && !r.stream;
    let worker = tokio::task::spawn_blocking(move || -> Result<Value> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let created = stamp.as_secs();
        let id = format!("chatcmpl-{}", stamp.as_nanos());
        let envelope = |choices: Value, object: &str| json!({"id":id,"created":created,"model":a.cfg.name,"object":object,"choices":choices});
        let send = |v: Value| -> Result<()> {
            let frame = if sse {
                format!("data: {v}\n\n")
            } else {
                format!("{v}\n")
            };
            tx.blocking_send(Ok(frame)).context("disconnected")
        };
        let delta = |v: Value, finish: Value| {
            envelope(
                json!([{"index":0,"delta":v,"finish_reason":finish}]),
                "chat.completion.chunk",
            )
        };
        if sse {
            send(delta(json!({"role":"assistant"}), Value::Null))?;
        }
        let began = Instant::now();
        let out = match engine.generate(&a, &r, ids, &tx, |whole, part| {
            if buffered {
                return Ok(());
            }
            send(if sse {
                delta(json!({"content":part}), Value::Null)
            } else if r.delta {
                json!({"delta":part})
            } else {
                json!({"text":whole})
            })
        }) {
            Ok(o) => o,
            Err(e) => {
                if !buffered {
                    let _ = send(json!({"error":e.to_string()}));
                }
                return Err(e);
            }
        };
        if buffered {
            let mut v = envelope(
                json!([{"index":0,"message":{"role":"assistant","content":out.text},"finish_reason":out.reason}]),
                "chat.completion",
            );
            v["usage"] =
                json!({"prompt_tokens":n,"completion_tokens":out.count,"total_tokens":n+out.count});
            return Ok(v);
        }
        if sse {
            send(delta(json!({}), json!(out.reason)))?;
            tx.blocking_send(Ok("data: [DONE]\n\n".into()))?;
        } else {
            send(
                json!({"done":true,"tokens":out.count,"finish_reason":out.reason,"ttft_s":out.ttft,"elapsed_s":began.elapsed().as_secs_f64()}),
            )?;
        }
        Ok(Value::Null)
    });
    if buffered {
        let value = worker
            .await
            .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?
            .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        return Ok(Json(value).into_response());
    }
    Ok(Response::builder()
        .header(
            "content-type",
            if sse {
                "text/event-stream"
            } else {
                "application/x-ndjson"
            },
        )
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap())
}
async fn serve(path: Option<&str>) -> Result<()> {
    let loaded = path.map(|p| load(Path::new(p))).transpose()?;
    let (info, engine, artifact) = match loaded {
        Some((e, a)) => {
            let v = json!({"name":a.cfg.name,"revision":a.revision,"context":a.cfg.context,"architecture":match &e.weights {Weights::Dense(w)=>w.architecture(),Weights::Gguf(_)=>"llama"},"format":if a.cfg.model.is_dir(){"safetensors"}else{"gguf"},"device":format!("{:?}",e.device),"files":a.hashes,"storage_types":a.storage_types,"loaded":true});
            (v, Some(Arc::new(Mutex::new(e))), Some(Arc::new(a)))
        }
        None => (json!({"loaded":false}), None, None),
    };
    let app=Router::new().route("/",get(||async{Html(include_str!("../ui/index.html"))}))
 .route("/api/model",get(|State(s):State<App>|async move{Json(s.info)}))
 .route("/health",get(|State(s):State<App>|async move{(if s.engine.is_some(){StatusCode::OK}else{StatusCode::SERVICE_UNAVAILABLE},Json(s.info))}))
 .route("/v1/models",get(|State(s):State<App>|async move{Json(json!({"object":"list","data":s.artifact.map(|a|json!({"id":a.cfg.name,"object":"model","owned_by":"local"})).into_iter().collect::<Vec<_>>()}))}))
 .route("/api/chat",post(|State(s):State<App>,Json(r):Json<Request>|complete(s,r,false)))
 .route("/v1/chat/completions",post(|State(s):State<App>,Json(r):Json<Request>|complete(s,r,true)))
 .merge(jobs::routes()).with_state(App{engine,artifact,info,jobs:Arc::new(jobs::Jobs::default())});
    let port = std::env::var("HEARTH_PORT")
        .unwrap_or("3000".into())
        .parse::<u16>()?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("Hearth listening at http://{}", listener.local_addr()?);
    axum::serve(listener, app).await?;
    Ok(())
}
#[tokio::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice(){
 [op] if op=="--help"||op=="help"=>{println!("{}",include_str!("../usage.txt"));Ok(())},
 [op,p] if op=="gradient-worker"=>training::distributed::worker(p.as_ref()),
 [op,p] if op=="inspect"=>{let a=Artifact::open(p.as_ref())?;println!("{}",serde_json::to_string_pretty(&json!({"revision":a.revision,"files":a.hashes,"storage_types":a.storage_types,"config":a.cfg}))?);Ok(())},
 [op,base,adapter,out] if op=="merge-adapter"=>training::merge_adapter(base.as_ref(),adapter.as_ref(),out.as_ref()),
 [op,p] if op=="train"||op=="resume"=>training::run(Path::new(p),op=="resume"),
 [op,p,step,out] if op=="export"=>training::export(p.as_ref(),step.parse()?,out.as_ref()),
 [op,b,c,s,out,split] if op=="blind"=>training::blind(b.as_ref(),c.as_ref(),s.as_ref(),out.as_ref(),split),
 [op,k,r] if op=="grade"=>{println!("{}",training::grade(k.as_ref(),r.as_ref())?);Ok(())},
 [op,b,c,s,t,m] if op=="eval"=>{println!("{}",training::evaluate(b.as_ref(),c.as_ref(),s.as_ref(),t,m.parse()?)?);Ok(())},
 [op,m,i,o] if op=="distill-data"=>training::sequence(m.as_ref(),i.as_ref(),o.as_ref()),
 [op,m,p] if op=="data"&&m=="validate"=>{let rows=data::read(p.as_ref(),false)?;println!("{}",json!({"examples":rows.len(),"sha256":hearth::artifact::file_hash(p.as_ref())?}));Ok(())},
 [op,m,i,o] if op=="data"&&m=="split"=>data::split(i.as_ref(),o.as_ref()),
 [op,m] if op=="serve"=>serve(Some(m)).await,
 [op] if op=="serve"=>serve(None).await,
 []=>serve(None).await,[m]=>serve(Some(m)).await,
 _=>anyhow::bail!("usage: hearth [serve] MODEL | data validate DATA | data split INPUT OUTPUT | train RUN | resume RUN | export RUN STEP NEW_DIR | eval BASE CANDIDATE DATA TARGET MARGIN | distill-data TEACHER INPUT OUTPUT")
 }
}
