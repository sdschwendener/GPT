use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, Read},
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

pub fn file_hash(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut file = BufReader::new(File::open(path).with_context(|| path.display().to_string())?);
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(
        File::open(path).with_context(|| path.display().to_string())?,
    ))?)
}
/// Published conditional Qwen checkpoints nest their text backbone under text_config.
pub fn text_config(root: &Value) -> Result<&Value> {
    let config = if root["model_type"] == "qwen3_5" {
        let text = &root["text_config"];
        ensure!(
            text["model_type"]
                .as_str()
                .is_none_or(|t| t == "qwen3_5_text")
                && text.is_object(),
            "invalid Qwen3.5 text backbone"
        );
        text
    } else {
        ensure!(
            matches!(root["model_type"].as_str(), Some("llama" | "qwen3_5_text")),
            "unsupported dense architecture"
        );
        root
    };
    ensure!(
        config["attention_bias"] != true
            && config["mlp_bias"] != true
            && config["hidden_act"].as_str().unwrap_or("silu") == "silu",
        "unsupported attention bias or activation"
    );
    Ok(config)
}
#[derive(Clone, Deserialize, Serialize)]
pub struct Config {
    pub name: String,
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub template: String,
    pub stop_ids: Vec<u32>,
    pub context: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_checks: Vec<PromptCheck>,
}
#[derive(Clone, Deserialize, Serialize, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}
#[derive(Clone, Deserialize, Serialize)]
pub struct PromptCheck {
    pub messages: Vec<Message>,
    pub tokens: Vec<u32>,
}
pub struct Artifact {
    pub cfg: Config,
    pub tok: Tokenizer,
    pub files: Vec<PathBuf>,
    pub revision: String,
    pub hashes: BTreeMap<String, String>,
    pub storage_types: BTreeSet<String>,
    template: Option<minijinja::Environment<'static>>,
    special: Value,
}
impl Artifact {
    pub fn open(path: &Path) -> Result<Self> {
        let mut cfg: Config = read_json(path)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        cfg.model = dir.join(&cfg.model);
        cfg.tokenizer = dir.join(&cfg.tokenizer);
        ensure!(
            cfg.context >= 2 && !cfg.stop_ids.is_empty(),
            "need context and stop IDs"
        );
        let mut tok = Tokenizer::from_file(&cfg.tokenizer).map_err(anyhow::Error::msg)?;
        // Context checks and completion labels need the complete, unpadded sequence.
        tok.with_truncation(None).map_err(anyhow::Error::msg)?;
        tok.with_padding(None);
        ensure!(
            cfg.stop_ids.iter().all(|id| tok.id_to_token(*id).is_some()),
            "stop ID absent from tokenizer"
        );
        let mut hashes = BTreeMap::new();
        hashes.insert("tokenizer".into(), file_hash(&cfg.tokenizer)?);
        let mut files = vec![];
        let mut storage_types = BTreeSet::new();
        let max_id = tok
            .get_vocab(true)
            .values()
            .copied()
            .max()
            .context("empty tokenizer")? as usize;
        if cfg.model.is_dir() {
            hashes.insert("config".into(), file_hash(&cfg.model.join("config.json"))?);
            let model: Value = read_json(&cfg.model.join("config.json"))?;
            let model = text_config(&model)?;
            let vocab = model["vocab_size"].as_u64().context("missing vocabulary")? as usize;
            ensure!(max_id < vocab, "tokenizer exceeds model vocabulary");
            let index = cfg.model.join("model.safetensors.index.json");
            if index.exists() {
                let data: Value = read_json(&index)?;
                let mut names = BTreeSet::new();
                for v in data["weight_map"]
                    .as_object()
                    .context("missing weight_map")?
                    .values()
                {
                    let name = v.as_str().context("invalid shard")?;
                    ensure!(
                        Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name),
                        "invalid shard name"
                    );
                    names.insert(name);
                }
                let mut entries = 0;
                for n in names {
                    let p = cfg.model.join(n);
                    let mapped = unsafe { candle_core::safetensors::MmapedSafetensors::new(&p)? };
                    for (key, tensor) in mapped.tensors() {
                        storage_types.insert(format!("{:?}", tensor.dtype()));
                        ensure!(
                            data["weight_map"][&key].as_str() == Some(n),
                            "shard index mismatch for {key}"
                        );
                        entries += 1;
                    }
                    files.push(p);
                }
                ensure!(
                    entries == data["weight_map"].as_object().unwrap().len(),
                    "incomplete shard index"
                );
                ensure!(!files.is_empty(), "empty shard index");
            } else {
                let path = cfg.model.join("model.safetensors");
                let mapped = unsafe { candle_core::safetensors::MmapedSafetensors::new(&path)? };
                for (_, tensor) in mapped.tensors() {
                    storage_types.insert(format!("{:?}", tensor.dtype()));
                }
                files.push(path);
            }
        } else {
            let content =
                candle_core::quantized::gguf_file::Content::read(&mut File::open(&cfg.model)?)?;
            ensure!(
                matches!(
                    content
                        .metadata
                        .get("general.architecture")
                        .context("missing architecture")?
                        .to_string()?
                        .as_str(),
                    "llama" | "qwen35"
                ),
                "unsupported GGUF architecture"
            );
            let (vocab, _) = content
                .tensor_infos
                .get("token_embd.weight")
                .context("missing embedding")?
                .shape
                .dims2()?;
            ensure!(max_id < vocab, "tokenizer exceeds GGUF vocabulary");
            for tensor in content.tensor_infos.values() {
                storage_types.insert(format!("{:?}", tensor.ggml_dtype));
            }
            files.push(cfg.model.clone());
        }
        for (i, p) in files.iter().enumerate() {
            hashes.insert(format!("weights.{i}"), file_hash(p)?);
        }
        let folder = cfg.tokenizer.parent().context("missing tokenizer folder")?;
        let mut special = json!({});
        let mut template = None;
        if cfg.template == "auto" {
            let meta: Value = read_json(&folder.join("tokenizer_config.json"))?;
            let file = folder.join("chat_template.jinja");
            let source = if file.exists() {
                fs::read_to_string(file)?
            } else {
                meta["chat_template"]
                    .as_str()
                    .context("missing string chat_template")?
                    .to_owned()
            };
            for key in ["bos_token", "eos_token", "pad_token"] {
                special[key] = json!(meta[key]
                    .as_str()
                    .or_else(|| meta[key]["content"].as_str())
                    .unwrap_or(""));
            }
            hashes.insert("template".into(), digest(source.as_bytes()));
            let mut env = minijinja::Environment::new();
            env.set_undefined_behavior(minijinja::UndefinedBehavior::Strict);
            env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            env.add_function(
                "raise_exception",
                |message: String| -> std::result::Result<String, minijinja::Error> {
                    Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        message,
                    ))
                },
            );
            env.set_trim_blocks(true);
            env.set_lstrip_blocks(true);
            env.add_template_owned("chat", source)?;
            template = Some(env);
        } else {
            ensure!(
                matches!(cfg.template.as_str(), "plain" | "llama3" | "chatml"),
                "unsupported template"
            );
        }
        let revision = digest(&serde_json::to_vec(&(
            &hashes,
            &cfg.template,
            &special,
            &cfg.stop_ids,
            cfg.context,
        ))?);
        ensure!(
            cfg.expected_revision
                .as_ref()
                .is_none_or(|expected| expected == &revision),
            "artifact digest differs from pinned revision"
        );
        let artifact = Self {
            cfg,
            tok,
            files,
            revision,
            hashes,
            storage_types,
            template,
            special,
        };
        for check in &artifact.cfg.prompt_checks {
            ensure!(
                artifact.prompt(&check.messages)? == check.tokens,
                "chat template golden token mismatch"
            );
        }
        Ok(artifact)
    }
    pub fn prompt(&self, msg: &[Message]) -> Result<Vec<u32>> {
        self.chat_ids(msg, true)
    }
    pub(crate) fn chat_ids(&self, msg: &[Message], generate: bool) -> Result<Vec<u32>> {
        ensure!(
            !msg.is_empty()
                && msg.iter().all(
                    |m| matches!(m.role.as_str(), "user" | "assistant" | "system")
                        && !m.content.trim().is_empty()
                ),
            "invalid messages"
        );
        let text = if let Some(env) = &self.template {
            let mut ctx = self.special.clone();
            ctx["messages"] = json!(msg);
            ctx["tools"] = json!([]);
            ctx["documents"] = json!([]);
            ctx["add_generation_prompt"] = json!(generate);
            env.get_template("chat")?.render(ctx)?
        } else {
            let mut p = if self.cfg.template == "llama3" {
                "<|begin_of_text|>".to_owned()
            } else {
                String::new()
            };
            for m in msg {
                p += &match self.cfg.template.as_str() {
                    "llama3" => format!(
                        "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                        m.role, m.content
                    ),
                    "chatml" => format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content),
                    _ => format!("{}: {}\n", m.role, m.content),
                };
            }
            if generate {
                p += match self.cfg.template.as_str() {
                    "llama3" => "<|start_header_id|>assistant<|end_header_id|>\n\n",
                    "chatml" => "<|im_start|>assistant\n",
                    _ => "assistant:",
                };
            }
            p
        };
        Ok(self
            .tok
            .encode(text, self.cfg.template == "plain")
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec())
    }
}
