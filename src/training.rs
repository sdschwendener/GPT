#[path = "distributed.rs"]
pub mod distributed;
use crate::{
    artifact::{digest, file_hash, read_json, Artifact},
    data::{self, Row},
    network::Network,
};
use anyhow::{ensure, Context, Result};
use candle_core::{safetensors, DType, Device, Tensor};
use candle_nn::ops;
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

#[derive(Deserialize, Serialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    Sft,
    Dapt,
    Dpo,
    Distill,
    Grpo,
}
#[derive(Deserialize, Serialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Run {
    pub model: PathBuf,
    pub dataset: PathBuf,
    pub suite: Option<PathBuf>,
    pub output: PathBuf,
    pub objective: Objective,
    pub mode: String,
    pub rank: usize,
    pub seed: u64,
    pub steps: usize,
    pub lr: f64,
    pub warmup_steps: usize,
    pub accumulation: usize,
    pub clip_norm: f64,
    pub weight_decay: f64,
    pub teacher: Option<PathBuf>,
    pub temperature: f64,
    pub group: usize,
    pub rehearsal_weight: f64,
    pub max_tokens: usize,
    pub beta: f64,
    pub ratio_clip: f64,
    pub asynchronous: bool,
    pub activation_checkpointing: bool,
    pub device: String,
    pub devices: Vec<String>,
    pub workers: Vec<distributed::Worker>,
    pub precision: String,
    pub eval_every: usize,
    pub checkpoint_every: usize,
    pub target_domain: String,
    pub protected_domains: Vec<String>,
    pub min_sources: usize,
    pub protected_margin: f64,
}
impl Default for Run {
    fn default() -> Self {
        Self {
            model: "model.json".into(),
            dataset: "data.jsonl".into(),
            suite: None,
            output: "run".into(),
            objective: Objective::Sft,
            mode: "lora".into(),
            rank: 8,
            seed: 42,
            steps: 10,
            lr: 0.0001,
            warmup_steps: 0,
            accumulation: 1,
            clip_norm: 1.,
            weight_decay: 0.01,
            teacher: None,
            temperature: 1.,
            group: 4,
            rehearsal_weight: 0.1,
            max_tokens: 32,
            beta: 0.1,
            ratio_clip: 0.2,
            asynchronous: false,
            activation_checkpointing: false,
            device: "cpu".into(),
            devices: vec![],
            workers: vec![],
            precision: "f32".into(),
            eval_every: 10,
            checkpoint_every: 1,
            target_domain: "target".into(),
            protected_domains: Vec::new(),
            min_sources: 8,
            protected_margin: 0.02,
        }
    }
}
pub fn device(name: &str) -> Result<Device> {
    if name == "cpu" {
        return Ok(Device::Cpu);
    }
    let i = name
        .strip_prefix("cuda:")
        .context("device must be cpu or cuda:N")?
        .parse()?;
    Ok(Device::new_cuda(i)?)
}
impl Run {
    fn evaluates(&self, step: usize) -> bool {
        step == self.steps || step.is_multiple_of(self.eval_every)
    }
    fn checkpoints(&self, step: usize) -> bool {
        self.evaluates(step) || step.is_multiple_of(self.checkpoint_every)
    }
    fn checkpoint_hash(&self, step: usize) -> Result<String> {
        file_hash(&self.output.join(format!("step-{step}/meta.json")))
    }
    fn network(&self, a: &Artifact, mode: &str) -> Result<Network> {
        let devices = if self.devices.is_empty() {
            vec![device(&self.device)?]
        } else {
            self.devices
                .iter()
                .map(|s| device(s))
                .collect::<Result<Vec<_>>>()?
        };
        let dtype = match self.precision.as_str() {
            "f32" => DType::F32,
            "bf16" => DType::BF16,
            _ => anyhow::bail!("precision must be f32 or bf16"),
        };
        Network::placed(a, &devices, dtype, mode, self.rank, self.seed)
    }
    pub fn open(path: &Path) -> Result<Self> {
        let mut c: Self = read_json(path)?;
        let folder = path.canonicalize()?.parent().unwrap().to_owned();
        for w in &mut c.workers {
            if w.host.is_none() {
                w.run = w.run.as_ref().map(|p| folder.join(p));
                w.binary = w.binary.as_ref().map(|p| folder.join(p));
            }
        }
        c.model = folder.join(c.model);
        c.dataset = folder.join(c.dataset);
        c.suite = c.suite.map(|s| folder.join(s));
        c.output = folder.join(c.output);
        c.teacher = c.teacher.map(|p| folder.join(p));
        ensure!(
            c.steps > 0
                && c.eval_every > 0
                && c.checkpoint_every > 0
                && c.lr > 0.
                && c.warmup_steps <= c.steps
                && c.clip_norm > 0.
                && c.accumulation > 0
                && c.temperature > 0.
                && c.weight_decay >= 0.
                && c.beta >= 0.
                && c.protected_margin >= 0.
                && c.min_sources >= 8
                && c.max_tokens > 0,
            "invalid run configuration"
        );
        ensure!(
            matches!(c.mode.as_str(), "full" | "lora" | "qlora") && c.rank > 0,
            "invalid trainable parameter configuration"
        );
        ensure!(
            c.objective != Objective::Grpo
                || (c.group >= 2 && c.accumulation == 1 && c.ratio_clip > 0. && c.ratio_clip < 1.),
            "GRPO requires group >= 2, accumulation 1 and clip in (0,1)"
        );
        ensure!(
            !c.asynchronous || c.objective == Objective::Grpo,
            "async applies to GRPO"
        );
        ensure!(
            c.objective != Objective::Dpo || c.beta > 0.,
            "DPO requires positive beta"
        );
        ensure!(
            !c.activation_checkpointing || matches!(c.objective, Objective::Sft | Objective::Dapt),
            "activation checkpointing supports SFT and DAPT"
        );
        let parallel_items = if c.objective == Objective::Grpo {
            c.group
        } else {
            c.accumulation
        };
        ensure!(
            c.workers.len() < parallel_items,
            "increase accumulation or GRPO group size to give every rank work"
        );
        ensure!(c.rehearsal_weight >= 0., "negative rehearsal weight");
        Ok(c)
    }
}

fn text_ids(a: &Artifact, text: &str) -> Result<Vec<u32>> {
    Ok(a.tok
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}
fn encode(a: &Artifact, row: &Row, answer: &str) -> Result<(Vec<u32>, Vec<u32>)> {
    let (p, mut t) = if row.messages.is_empty() {
        let ids = text_ids(a, &row.document)?;
        ensure!(!ids.is_empty(), "empty document");
        (ids[..1].to_vec(), ids[1..].to_vec())
    } else if a.cfg.template == "plain" {
        (a.prompt(&row.messages)?, text_ids(a, answer)?)
    } else {
        let prompt = a.prompt(&row.messages)?;
        let mut chat = row.messages.clone();
        chat.push(crate::artifact::Message {
            role: "assistant".into(),
            content: answer.into(),
        });
        let mut full = a.chat_ids(&chat, false)?;
        ensure!(
            full.starts_with(&prompt),
            "template changes prompt tokens on {}",
            row.id
        );
        let target = full.split_off(prompt.len());
        (prompt, target)
    };
    if row.messages.is_empty() {
        t.push(a.cfg.stop_ids[0]);
    } else if let Some(end) = t.iter().position(|id| a.cfg.stop_ids.contains(id)) {
        let tail = a
            .tok
            .decode(&t[end + 1..], false)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            end > 0 && tail.trim().is_empty(),
            "unexpected stop token on {}",
            row.id
        );
        t.truncate(end + 1);
    } else {
        ensure!(!t.is_empty(), "empty answer on {}", row.id);
        t.push(a.cfg.stop_ids[0]);
    }
    ensure!(
        !p.is_empty() && p.len() + t.len() - 1 <= a.cfg.context,
        "example {} exceeds context",
        row.id
    );
    Ok((p, t))
}
fn advantage(rewards: &[f64]) -> Vec<f64> {
    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    let sd =
        (rewards.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / rewards.len() as f64).sqrt();
    rewards.iter().map(|x| (x - mean) / (sd + 1e-8)).collect()
}
#[derive(Serialize, Deserialize, Clone)]
struct Sample {
    tokens: Vec<u32>,
    old: Vec<f32>,
    reward: f64,
    text: String,
}
#[derive(Serialize, Deserialize, Clone)]
struct Rollout {
    behavior: usize,
    step: usize,
    example: String,
    prompt: Vec<u32>,
    samples: Vec<Sample>,
}
fn sample(
    net: &Network,
    a: &Artifact,
    prompt: &[u32],
    budget: usize,
    temp: f64,
    rng: &mut StdRng,
) -> Result<(Vec<u32>, Vec<f32>, String)> {
    ensure!(
        !prompt.is_empty() && prompt.len() < net.cfg.max_position_embeddings,
        "prompt exceeds generation context"
    );
    let mut ids = prompt.to_vec();
    let mut old = vec![];
    let mut kv = vec![];
    for _ in 0..budget.min(net.cfg.max_position_embeddings - prompt.len()) {
        let position = if old.is_empty() { 0 } else { ids.len() - 1 };
        let input = &ids[position..];
        let logits = net
            .forward(input, input.len() - 1, position, Some(&mut kv))?
            .detach();
        let (id, lp) = if temp == 0. {
            (logits.argmax(1)?.get(0)?.to_scalar::<u32>()?, 0.)
        } else {
            let lps = ops::log_softmax(&(logits / temp)?, 1)?
                .get(0)?
                .to_vec1::<f32>()?;
            let target = rng.random::<f64>();
            let mut sum = 0.;
            let mut k = lps.len() - 1;
            for (i, p) in lps.iter().enumerate() {
                sum += f64::from(*p).exp();
                if target < sum {
                    k = i;
                    break;
                }
            }
            (k as u32, lps[k])
        };
        ids.push(id);
        old.push(lp);
        if a.cfg.stop_ids.contains(&id) {
            break;
        }
    }
    let tokens = ids.split_off(prompt.len());
    let visible = if tokens.last().is_some_and(|id| a.cfg.stop_ids.contains(id)) {
        &tokens[..tokens.len() - 1]
    } else {
        &tokens
    };
    let text = a.tok.decode(visible, true).map_err(anyhow::Error::msg)?;
    Ok((tokens, old, text))
}
fn rollout(
    net: &Network,
    a: &Artifact,
    c: &Run,
    row: &Row,
    step: usize,
    behavior: usize,
) -> Result<Rollout> {
    let prompt = a.prompt(&row.messages)?;
    let mut samples = vec![];
    let mut rng = StdRng::seed_from_u64(c.seed.wrapping_add(step as u64));
    for _ in 0..c.group {
        let (tokens, old, text) = sample(net, a, &prompt, c.max_tokens, c.temperature, &mut rng)?;
        let reward = f64::from(row.accepts(&text));
        samples.push(Sample {
            tokens,
            old,
            reward,
            text,
        });
    }
    Ok(Rollout {
        behavior,
        step,
        example: row.id.clone(),
        prompt,
        samples,
    })
}
impl Rollout {
    fn validate(&self, step: usize, example: &str) -> Result<()> {
        ensure!(
            self.step == step
                && self.example == example
                && self.behavior <= step
                && step - self.behavior <= 1,
            "duplicate, stale or mismatched trajectory"
        );
        Ok(())
    }
}
fn grpo_range(
    net: &Network,
    reference: &Network,
    c: &Run,
    r: &Rollout,
    grads: &mut HashMap<String, Tensor>,
    range: std::ops::Range<usize>,
) -> Result<Option<f64>> {
    let adv = advantage(&r.samples.iter().map(|s| s.reward).collect::<Vec<_>>());
    if adv.iter().all(|a| *a == 0.) {
        return Ok(None);
    }
    let mut total = 0.;
    for i in range {
        let s = &r.samples[i];
        let adv = adv[i];
        let logp = |n: &Network| -> Result<Tensor> {
            let mut ids = r.prompt.clone();
            ids.extend_from_slice(&s.tokens[..s.tokens.len() - 1]);
            let logits = n.logits(&ids, r.prompt.len() - 1)?;
            let labels = Tensor::new(s.tokens.as_slice(), &n.device)?.unsqueeze(1)?;
            Ok(ops::log_softmax(&(logits / c.temperature)?, 1)?
                .gather(&labels, 1)?
                .squeeze(1)?)
        };
        let current = logp(net)?;
        let old = Tensor::new(s.old.as_slice(), &net.device)?;
        let ratio = current.sub(&old)?.exp()?;
        let direct = (&ratio * adv)?;
        let clipped = (ratio.clamp(1. - c.ratio_clip, 1. + c.ratio_clip)? * adv)?;
        let mut loss = direct.minimum(&clipped)?.neg()?;
        if c.beta > 0. {
            let delta = logp(reference)?.detach().sub(&current)?;
            loss = (loss + ((delta.exp()?.sub(&delta)? - 1.)? * c.beta)?)?;
        }
        let loss = (loss.mean_all()? / r.samples.len() as f64)?;
        total += f64::from(loss.to_scalar::<f32>()?);
        ensure!(total.is_finite(), "non-finite GRPO loss");
        net.accumulate(&loss, grads, None)?;
    }
    Ok(Some(total))
}
fn supervised(
    net: &Network,
    reference: Option<&Network>,
    teacher: Option<&Network>,
    a: &Artifact,
    c: &Run,
    row: &Row,
    (p, t): (Vec<u32>, Vec<u32>),
) -> Result<Tensor> {
    let (logits, scores) = net.selected(&p, &t)?;
    match c.objective {
        Objective::Sft | Objective::Dapt => Ok(scores.mean_all()?.neg()?),
        Objective::Dpo => {
            let (_, reject) = encode(a, row, &row.rejected)?;
            ensure!(
                t != reject,
                "preference pair has identical tokens on {}",
                row.id
            );
            let margin = (scores.sum_all()? - net.selected(&p, &reject)?.1.sum_all()?)?;
            let reference = reference.context("missing reference")?;
            let base = (reference.selected(&p, &t)?.1.sum_all()?
                - reference.selected(&p, &reject)?.1.sum_all()?)?;
            let neg = ((base - margin)? * c.beta)?;
            Ok(Tensor::stack(&[neg.zeros_like()?, neg], 0)?.log_sum_exp(0)?)
        }
        Objective::Distill => {
            let teacher = teacher.context("missing teacher")?;
            let logq =
                ops::log_softmax(&(teacher.selected(&p, &t)?.0.detach() / c.temperature)?, 1)?;
            let logp = ops::log_softmax(&(logits / c.temperature)?, 1)?;
            Ok(((logq.exp()? * (logq - logp)?)?.sum(1)?.mean_all()? * c.temperature.powi(2))?)
        }
        Objective::Grpo => anyhow::bail!("expected supervised objective"),
    }
}

#[derive(Default)]
struct Adam {
    moments: HashMap<String, Tensor>,
    updates: usize,
}
impl Adam {
    fn step(
        &mut self,
        net: &Network,
        c: &Run,
        gradients: HashMap<String, Tensor>,
    ) -> Result<(f64, f64)> {
        let mut norm2 = 0.;
        for name in net.vars.keys() {
            let Some(g) = gradients.get(name) else {
                continue;
            };
            norm2 += f64::from(g.sqr()?.sum_all()?.to_scalar::<f32>()?)
        }
        ensure!(norm2.is_finite(), "non-finite gradient");
        let scale = (c.clip_norm / (norm2.sqrt() + 1e-12)).min(1.);
        self.updates += 1;
        let t = self.updates as f64;
        let lr = c.lr * (t / c.warmup_steps.max(1) as f64).min(1.);
        for (name, grad) in gradients {
            let g = (grad.detach() * scale)?;
            let p = &net.vars[&name];
            let mk = format!("m.{name}");
            let vk = format!("v.{name}");
            let oldm = self.moments.remove(&mk);
            let oldv = self.moments.remove(&vk);
            let mut m = (&g * 0.1)?;
            let mut v = (g.sqr()? * 0.001)?;
            if let Some(old) = oldm {
                m = (m + (old * 0.9)?)?;
            }
            if let Some(old) = oldv {
                v = (v + (old * 0.999)?)?;
            }
            let direction = (m.affine(1. / (1. - 0.9f64.powf(t)), 0.)?
                / (v.affine(1. / (1. - 0.999f64.powf(t)), 0.)?.sqrt()? + 1e-8)?)?;
            let next = ((p.detach() * (1. - lr * c.weight_decay))? - (direction * lr)?)?;
            p.set(&next)?;
            self.moments.insert(mk, m);
            self.moments.insert(vk, v);
        }
        Ok((norm2.sqrt(), lr))
    }
}
pub(crate) fn atomic(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension("pending");
    fs::write(&tmp, data)?;
    fs::rename(tmp, path)?;
    Ok(())
}
// Limit each serialized shard to approximately 256 MiB (a single tensor can be larger).
fn write_shards<'a>(
    dir: &Path,
    prefix: &str,
    sizes: impl Iterator<Item = (&'a String, usize)>,
    load: impl Fn(&str) -> Result<Tensor>,
) -> Result<(Value, Value)> {
    let mut chunks: Vec<Vec<&String>> = vec![];
    let mut size = 0;
    for (name, bytes) in sizes.collect::<BTreeMap<_, _>>() {
        if chunks.is_empty() || size + bytes > 256 * 1024 * 1024 {
            chunks.push(Vec::new());
            size = 0;
        }
        chunks.last_mut().unwrap().push(name);
        size += bytes;
    }
    let count = chunks.len();
    let mut hashes = BTreeMap::new();
    let mut index = BTreeMap::new();
    for (i, chunk) in chunks.into_iter().enumerate() {
        let name = if count == 1 {
            format!("{prefix}.safetensors")
        } else {
            format!("{prefix}-{:05}-of-{count:05}.safetensors", i + 1)
        };
        let mut tensors = HashMap::new();
        for key in chunk {
            tensors.insert(key.clone(), load(key)?);
            index.insert(key.clone(), name.clone());
        }
        let path = dir.join(&name);
        safetensors::save(&tensors, &path)?;
        hashes.insert(name, file_hash(&path)?);
    }
    Ok((json!(hashes), json!({"metadata":{},"weight_map":index})))
}
fn checkpoint(
    out: &Path,
    n: &Network,
    opt: &Adam,
    step: usize,
    metrics: Value,
    next: Option<&Rollout>,
) -> Result<()> {
    let dest = out.join(format!("step-{step}"));
    let tmp = out.join(format!(".step-{step}"));
    if tmp.exists() {
        fs::remove_dir_all(&tmp)?;
    }
    fs::create_dir(&tmp)?;
    let mut all: HashMap<_, _> = n
        .vars
        .iter()
        .map(|(k, v)| (format!("param.{k}"), v.detach()))
        .collect();
    all.extend(opt.moments.iter().map(|(k, v)| (k.clone(), v.clone())));
    let began = Instant::now();
    let sizes = all
        .iter()
        .map(|(k, t)| (k, t.elem_count() * t.dtype().size_in_bytes()));
    let (hashes, _) = write_shards(&tmp, "state", sizes, |k| Ok(all[k].clone()))?;
    let next_hash = if let Some(group) = next {
        let path = tmp.join("next.json");
        save_json(&path, group)?;
        Some(file_hash(&path)?)
    } else {
        None
    };
    save_json(
        &tmp.join("meta.json"),
        &json!({
            "step": step, "updates": opt.updates, "files": hashes, "metrics": metrics,
            "run": file_hash(&out.join("identity.json"))?, "next_sha256": next_hash,
            "checkpoint_seconds": began.elapsed().as_secs_f64()
        }),
    )?;
    fs::rename(tmp, dest)?;
    Ok(())
}
fn restore(out: &Path, n: &Network, step: usize, load_moments: bool) -> Result<Adam> {
    let dir = out.join(format!("step-{step}"));
    let meta: Value = read_json(&dir.join("meta.json"))?;
    ensure!(meta["step"] == step, "checkpoint step mismatch");
    ensure!(
        meta["run"] == file_hash(&out.join("identity.json"))?,
        "checkpoint belongs to another run"
    );
    let mut paths = vec![];
    for (name, hash) in meta["files"]
        .as_object()
        .context("invalid checkpoint manifest")?
    {
        ensure!(
            Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name),
            "invalid checkpoint shard"
        );
        let p = dir.join(name);
        ensure!(hash == &file_hash(&p)?, "checkpoint integrity mismatch");
        paths.push(p);
    }
    let mapped = unsafe { safetensors::MmapedSafetensors::multi(&paths)? };
    let mut moments = HashMap::new();
    for (k, v) in &n.vars {
        v.set(&mapped.load(&format!("param.{k}"), v.device())?)?;
        if load_moments && meta["updates"].as_u64().unwrap_or(0) > 0 {
            for prefix in ["m", "v"] {
                let name = format!("{prefix}.{k}");
                moments.insert(name.clone(), mapped.load(&name, v.device())?);
            }
        }
    }
    Ok(Adam {
        updates: meta["updates"]
            .as_u64()
            .context("missing optimizer count")? as usize,
        moments,
    })
}
fn schedule<'a>(rows: impl Iterator<Item = &'a Row>, seed: u64) -> Vec<Vec<&'a Row>> {
    let mut groups = BTreeMap::<&str, Vec<&Row>>::new();
    for r in rows {
        groups.entry(&r.domain).or_default().push(r);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    for group in groups.values_mut() {
        group.shuffle(&mut rng);
    }
    groups.into_values().collect()
}
fn scheduled<'a>(groups: &[Vec<&'a Row>], index: usize) -> &'a Row {
    let group = &groups[index % groups.len()];
    group[index / groups.len() % group.len()]
}
#[derive(Clone, Serialize, Deserialize)]
struct Measurement {
    id: String,
    source: String,
    domain: String,
    metric: String,
    value: f64,
    response: Option<String>,
}
fn metric(row: &Row) -> &'static str {
    if row.messages.is_empty() {
        "document_log_probability"
    } else if row.reference {
        "mean_log_probability"
    } else {
        match row.verifier {
            data::Verifier::Exact => "exact_match",
            data::Verifier::Integer => "integer_match",
            data::Verifier::FinalLine => "final_line_match",
        }
    }
}
fn measure(
    net: &Network,
    a: &Artifact,
    rows: &[Row],
    split: &str,
    max_tokens: usize,
) -> Result<Vec<Measurement>> {
    let mut results = vec![];
    for r in rows.iter().filter(|r| r.split == split) {
        let (value, response) = if r.reference || r.messages.is_empty() {
            let (p, t) = encode(a, r, &r.answer)?;
            let v = net.selected(&p, &t)?.1.mean_all()?.to_scalar::<f32>()?;
            (f64::from(v), None)
        } else {
            let prompt = a.prompt(&r.messages)?;
            let (_, _, text) = sample(
                net,
                a,
                &prompt,
                max_tokens,
                0.,
                &mut StdRng::seed_from_u64(0),
            )?;
            (f64::from(r.accepts(&text)), Some(text))
        };
        ensure!(value.is_finite(), "non-finite evaluation");
        results.push(Measurement {
            id: r.id.clone(),
            source: r.source.clone(),
            domain: r.domain.clone(),
            metric: metric(r).into(),
            value,
            response,
        });
    }
    ensure!(!results.is_empty(), "empty {split} split");
    Ok(results)
}
fn paired_bound(deltas: &[f64]) -> (f64, f64) {
    let n = deltas.len();
    let mean = deltas.iter().sum::<f64>() / n as f64;
    let mut rng = StdRng::seed_from_u64(42);
    let mut draws = (0..2000)
        .map(|_| (0..n).map(|_| deltas[rng.random_range(0..n)]).sum::<f64>() / n as f64)
        .collect::<Vec<_>>();
    draws.sort_by(f64::total_cmp);
    let lower = draws[99];
    (mean, lower)
}
fn compare(
    base: &[Measurement],
    candidate: &[Measurement],
    target: &str,
    margin: f64,
    min_sources: usize,
) -> Result<Value> {
    ensure!(base.len() == candidate.len(), "unpaired evaluation");
    let mut groups = BTreeMap::<(&str, &str), BTreeMap<&str, Vec<f64>>>::new();
    let mut informative = std::collections::BTreeSet::new();
    for (b, c) in base.iter().zip(candidate) {
        ensure!(
            b.id == c.id && b.metric == c.metric && b.source == c.source && b.domain == c.domain,
            "unpaired example"
        );
        let key = (b.domain.as_str(), b.metric.as_str());
        if b.response.is_none() || b.value > 0. || c.value > 0. {
            informative.insert(key);
        }
        groups
            .entry(key)
            .or_default()
            .entry(&b.source)
            .or_default()
            .push(c.value - b.value);
    }
    let mut report = vec![];
    let has_protected_domain = groups.keys().any(|(domain, _)| *domain != target);
    let mut eligible = has_protected_domain;
    let mut target_gain = None;
    for ((domain, metric), families) in groups {
        let deltas: Vec<_> = families
            .values()
            .map(|v| v.iter().sum::<f64>() / v.len() as f64)
            .collect();
        let n = deltas.len();
        let (mean, lower) = paired_bound(&deltas);
        let measured = informative.contains(&(domain, metric));
        let pass = measured
            && n >= min_sources
            && if domain == target {
                lower > 0.
            } else {
                lower >= -margin
            };
        if domain == target {
            ensure!(
                target_gain.is_none(),
                "target domain must use a single metric"
            );
            target_gain = Some(mean);
        }
        eligible &= pass;
        report.push(json!({
            "domain": domain, "metric": metric, "sources": n, "informative": measured,
            "mean_delta": mean, "lower_95": lower, "pass": pass
        }));
    }
    let gain = target_gain.context("target domain absent in evaluation")?;
    Ok(
        json!({"eligible":eligible,"has_protected_domain":has_protected_domain,"target_gain":gain,"domains":report}),
    )
}
fn nested_backbone(a: &Artifact) -> Result<bool> {
    Ok(a.cfg.model.is_dir()
        && read_json::<Value>(&a.cfg.model.join("config.json"))?["model_type"] == "qwen3_5")
}
fn adapter_name(name: &str, nested: bool) -> Result<String> {
    let (weight, side) = name
        .rsplit_once(".weight.")
        .context("unexpected adapter parameter")?;
    let weight = if nested {
        weight.replacen("model.", "model.language_model.", 1)
    } else {
        weight.to_owned()
    };
    Ok(format!("base_model.model.{weight}.lora_{side}.weight"))
}
fn write_adapter(n: &Network, a: &Artifact, path: &Path) -> Result<()> {
    fs::create_dir(path)?;
    let mut all = HashMap::new();
    let mut rank = 0;
    let nested = nested_backbone(a)?;
    for (k, v) in &n.vars {
        if k.ends_with(".A") {
            rank = v.dim(0)?;
        }
        all.insert(adapter_name(k, nested)?, v.detach());
    }
    let file = path.join("adapter_model.safetensors");
    safetensors::save(&all, &file)?;
    save_json(
        &path.join("adapter_config.json"),
        &json!({"peft_type":"LORA","task_type":"CAUSAL_LM","r":rank,"lora_alpha":rank,"lora_dropout":0.0,"bias":"none","target_modules":if n.architecture()=="qwen3_5_text"{vec!["q_proj","v_proj","in_proj_qkv"]}else{vec!["q_proj","v_proj"]},"base_model_name_or_path":a.cfg.model}),
    )?;
    save_json(
        &path.join("hearth.json"),
        &json!({"base":a.revision,"mode":if n.base.values().any(|t|matches!(t,crate::network::BaseWeight::Q4(_))){"qlora"}else{"lora"},"weights":file_hash(&file)?,"config_sha256":file_hash(&path.join("adapter_config.json"))?}),
    )
}
pub fn merge_adapter(base: &Path, adapter: &Path, dest: &Path) -> Result<()> {
    let a = Artifact::open(base)?;
    let meta: Value = read_json(&adapter.join("hearth.json"))?;
    let file = adapter.join("adapter_model.safetensors");
    ensure!(
        meta["base"] == a.revision && meta["weights"] == file_hash(&file)?,
        "base or adapter digest mismatch"
    );
    let config_path = adapter.join("adapter_config.json");
    if let Some(pinned) = meta["config_sha256"].as_str() {
        ensure!(
            file_hash(&config_path)? == pinned,
            "adapter configuration digest mismatch"
        );
    }
    let cfg: Value = read_json(&config_path)?;
    ensure!(
        cfg["peft_type"] == "LORA" && cfg["r"] == cfg["lora_alpha"] && cfg["bias"] == "none",
        "unsupported adapter configuration"
    );
    let rank = cfg["r"].as_u64().context("invalid rank")? as usize;
    let mode = meta["mode"].as_str().unwrap_or("lora");
    ensure!(matches!(mode, "lora" | "qlora"), "invalid adapter mode");
    let n = Network::load(&a, &Device::Cpu, mode, rank, 0)?;
    let mut weights = safetensors::load(file, &n.device)?;
    let nested = nested_backbone(&a)?;
    for (k, v) in &n.vars {
        v.set(
            &weights
                .remove(&adapter_name(k, nested)?)
                .context("missing adapter parameter")?,
        )?;
    }
    ensure!(weights.is_empty(), "unexpected adapter parameters");
    write_export(&n, &a, dest, None)
}
fn write_export(n: &Network, a: &Artifact, dest: &Path, checkpoint: Option<&str>) -> Result<()> {
    ensure!(!dest.exists(), "export destination exists");
    let tmp = dest.with_file_name(format!(
        ".export-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&tmp)?;
    let result = (|| -> Result<()> {
        fs::create_dir(tmp.join("weights"))?;
        let sizes = n.base.iter().map(|(k, t)| (k, t.numel() * 4));
        let (hashes, index) =
            write_shards(&tmp.join("weights"), "model", sizes, |k| n.merged_weight(k))?;
        if hashes.as_object().unwrap().len() > 1 {
            save_json(&tmp.join("weights/model.safetensors.index.json"), &index)?;
        }
        if !n.full && !n.vars.is_empty() {
            write_adapter(n, a, &tmp.join("adapter"))?;
        }
        let config_path = a.cfg.model.join("config.json");
        let mut config: Value = if a.cfg.model.is_file() {
            crate::gguf::Reader::open(&a.cfg.model)?.config
        } else {
            read_json(&config_path)?
        };
        if config["model_type"] == "qwen3_5" {
            config = crate::artifact::text_config(&config)?.clone();
            config["model_type"] = json!("qwen3_5_text");
            config["architectures"] = json!(["Qwen3_5ForCausalLM"]);
        }
        // Merged tensors are serialized in F32, including exports trained with BF16 projections.
        config["dtype"] = json!("float32");
        if config.get("torch_dtype").is_some() {
            config["torch_dtype"] = json!("float32");
        }
        save_json(&tmp.join("weights/config.json"), &config)?;
        fs::copy(&a.cfg.tokenizer, tmp.join("tokenizer.json"))?;
        let folder = a.cfg.tokenizer.parent().unwrap();
        for name in ["tokenizer_config.json", "chat_template.jinja"] {
            if folder.join(name).exists() {
                fs::copy(folder.join(name), tmp.join(name))?;
            }
        }
        let mut cfg = a.cfg.clone();
        cfg.expected_revision = None;
        cfg.model = "weights".into();
        cfg.tokenizer = "tokenizer.json".into();
        let manifest = tmp.join("model.json");
        save_json(&manifest, &cfg)?;
        cfg.expected_revision = Some(Artifact::open(&manifest)?.revision);
        save_json(&manifest, &cfg)?;
        if let Some(hash) = checkpoint {
            fs::write(tmp.join("checkpoint.sha256"), hash)?;
        }
        fs::rename(&tmp, dest)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(tmp);
    }
    result
}
fn implementation_id() -> String {
    digest(
        concat!(
            include_str!("network.rs"),
            include_str!("qwen35.rs"),
            include_str!("gguf.rs"),
            include_str!("distributed.rs"),
            include_str!("training.rs"),
            include_str!("artifact.rs"),
            include_str!("data.rs"),
            include_str!("../Cargo.lock")
        )
        .as_bytes(),
    )
}
fn identity(c: &Run, a: &Artifact) -> Result<Value> {
    let teacher = c
        .teacher
        .as_ref()
        .map(|p| Artifact::open(p))
        .transpose()?
        .map(|t| t.revision);
    Ok(
        json!({"run":c,"model":a.revision,"weights":a.hashes,"dataset":file_hash(&c.dataset)?,"teacher":teacher,"suite":c.suite.as_deref().map(file_hash).transpose()?,
 "implementation":implementation_id(),
 "precision":c.precision,"optimizer":"adamw","verifier":"per-row-v1"}),
    )
}
fn latest(out: &Path) -> Result<usize> {
    fs::read_dir(out)?
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().to_str()?.strip_prefix("step-")?.parse().ok())
        .max()
        .context("no committed checkpoint")
}
fn check_rows(rows: &[Row], c: &Run) -> Result<()> {
    let mut train_domains = std::collections::BTreeSet::new();
    for r in rows.iter().filter(|r| r.split == "train") {
        train_domains.insert(&r.domain);
        ensure!(
            (c.objective == Objective::Dapt) == r.messages.is_empty(),
            "wrong input type for {} on {:?}",
            r.id,
            c.objective
        );
        if c.objective == Objective::Dpo {
            ensure!(
                !r.rejected.trim().is_empty() && !r.accepts(&r.rejected),
                "invalid preference pair"
            );
        }
    }
    ensure!(!train_domains.is_empty(), "empty training split");
    ensure!(
        c.objective != Objective::Grpo || rows.iter().any(|r| r.split == "train" && !r.reference),
        "GRPO requires verified training prompts"
    );
    let strata = |split: &str| {
        rows.iter()
            .filter(|r| r.split == split)
            .map(|r| (&r.domain, metric(r)))
            .collect::<std::collections::BTreeSet<_>>()
    };
    let validation = strata("validation");
    ensure!(
        validation == strata("test"),
        "validation and test must cover identical domain and metric pairs"
    );
    let domains = validation
        .iter()
        .map(|(d, _)| *d)
        .collect::<std::collections::BTreeSet<_>>();
    ensure!(
        train_domains.is_subset(&domains),
        "missing training domain in held-out data"
    );
    for domain in &c.protected_domains {
        ensure!(
            domain != &c.target_domain && domains.contains(domain),
            "missing or invalid protected domain: {domain}"
        );
    }
    ensure!(
        validation
            .iter()
            .filter(|(d, _)| **d == c.target_domain)
            .count()
            == 1,
        "target domain must have one metric in both held-out splits"
    );
    Ok(())
}
fn save_json(p: &Path, v: &impl Serialize) -> Result<()> {
    atomic(p, &serde_json::to_vec_pretty(v)?)
}
pub fn run(path: &Path, resume: bool) -> Result<()> {
    let c = Run::open(path)?;
    let a = Arc::new(Artifact::open(&c.model)?);
    let rows = if let Some(suite) = &c.suite {
        data::read_with_suite(&c.dataset, suite)?
    } else {
        data::read(&c.dataset, false)?
    };
    check_rows(&rows, &c)?;
    let id = identity(&c, &a)?;
    if resume {
        ensure!(
            read_json::<Value>(&c.output.join("identity.json"))? == id,
            "run identity changed"
        );
    } else {
        if let Some(p) = c.output.parent() {
            fs::create_dir_all(p)?;
        }
        fs::create_dir(&c.output).context("use a new output directory or resume")?;
    }
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(c.output.join("lock"))?;
    fs2::FileExt::try_lock_exclusive(&lock).context("run already active")?;
    if !resume {
        save_json(&c.output.join("identity.json"), &id)?;
    }
    let cancel = c.output.join("cancel");
    if resume && cancel.exists() {
        fs::remove_file(&cancel)?;
    }
    let state = c.output.join("status.json");
    save_json(&state, &json!({"state":"running"}))?;
    let result = train_loop(&c, a, &rows, resume, path);
    match &result {
        Err(e) => save_json(&state, &json!({"state":"failed","error":format!("{e:#}")}))?,
        Ok("awaiting_review") if cancel.exists() => {
            save_json(&state, &json!({"state":"cancelled"}))?
        }
        Ok(state_name) => save_json(&state, &json!({"state":state_name}))?,
    }
    result.map(|_| ())
}
fn load_teacher(c: &Run, a: &Artifact, net: &Network) -> Result<Option<Network>> {
    Ok(if c.objective == Objective::Distill {
        let ta = Artifact::open(
            c.teacher
                .as_ref()
                .context("distill requires teacher manifest")?,
        )?;
        ensure!(
            ta.hashes["tokenizer"] == a.hashes["tokenizer"],
            "soft distillation requires matching tokenizers"
        );
        let t = c.network(&ta, "frozen")?;
        ensure!(
            t.cfg.vocab_size == net.cfg.vocab_size,
            "teacher vocabulary mismatch"
        );
        Some(t)
    } else {
        None
    })
}
fn train_loop(
    c: &Run,
    a: Arc<Artifact>,
    rows: &[Row],
    resume: bool,
    path: &Path,
) -> Result<&'static str> {
    let net = c.network(&a, &c.mode)?;
    let resumed = resume && c.output.join("step-0").exists();
    let start = if resumed { latest(&c.output)? } else { 0 };
    ensure!(start <= c.steps, "checkpoint exceeds configured steps");
    let trainable = net.vars.values().map(|v| v.elem_count()).sum::<usize>();
    // FP32 parameters and two Adam moments, with parameters alone at step zero.
    let saves = if c.checkpoint_every == 1 || c.eval_every == 1 {
        c.steps - start
    } else {
        (start..c.steps).filter(|s| c.checkpoints(s + 1)).count()
    };
    let bytes = (trainable as u64 * 4).saturating_mul(
        (saves as u64)
            .saturating_mul(3)
            .saturating_add(u64::from(!resumed)),
    );
    let available = fs2::available_space(&c.output)?;
    save_json(
        &c.output.join("placement.json"),
        &json!({
            "trainable_parameters": trainable,
            "estimated_checkpoint_bytes": bytes,
            "available_disk_bytes": available,
            "frozen_storage_bytes":net.base.values().map(|t|t.bytes()).sum::<usize>(),
            "base_parameters":net.base.values().map(|t|t.numel()).sum::<usize>(),
            "precision":c.precision, "devices": if c.devices.is_empty(){vec![c.device.clone()]}else{c.devices.clone()}
        }),
    )?;
    ensure!(
        bytes <= available,
        "checkpoints need approximately {bytes} bytes, only {available} available"
    );
    let reference = net.frozen_base();
    let teacher = load_teacher(c, &a, &net)?;
    if !resumed {
        checkpoint(&c.output, &net, &Adam::default(), 0, json!({}), None)?;
    }
    let mut opt = restore(&c.output, &net, start, start < c.steps)?;
    // Qualify a quantized adaptation against the original dense base. Keep the extra
    // full-precision reference on the host so it does not consume the trainer's VRAM.
    let original = if c.mode == "qlora" || c.precision != "f32" {
        Some(Network::load(&a, &Device::Cpu, "frozen", 0, 0)?)
    } else {
        None
    };
    let eval_base = original.as_ref().unwrap_or(&reference);
    let baseline = measure(eval_base, &a, rows, "validation", c.max_tokens)?;
    save_json(&c.output.join("base-validation.json"), &baseline)?;
    let cancel = c.output.join("cancel");

    let train = rows.iter().filter(|r| r.split == "train");
    let order = schedule(
        train
            .clone()
            .filter(|r| c.objective != Objective::Grpo || !r.reference),
        c.seed,
    );
    let replay = schedule(train.filter(|r| r.reference), c.seed);
    let mut pending: Option<Rollout> = if start < c.steps && start > 0 && c.asynchronous {
        let dir = c.output.join(format!("step-{start}"));
        let meta: Value = read_json(&dir.join("meta.json"))?;
        let path = dir.join("next.json");
        ensure!(
            meta["next_sha256"] == file_hash(&path)?,
            "pending rollout integrity mismatch"
        );
        Some(read_json(&path)?)
    } else {
        None
    };
    let launch = |actor: Network, step: usize, behavior: usize| {
        let a = a.clone();
        let settings = c.clone();
        let row = scheduled(&order, step).clone();
        std::thread::spawn(move || rollout(&actor, &a, &settings, &row, step, behavior))
    };
    let local = distributed::Replica {
        net: &net,
        reference: &reference,
        teacher: teacher.as_ref(),
        a: &a,
        c,
    };
    let mut peers = if start < c.steps {
        distributed::Pool::start(c, &a, path)?
    } else {
        distributed::Pool::default()
    };
    for step in start..c.steps {
        if cancel.exists() {
            return Ok("cancelled");
        }
        let began = Instant::now();
        let mut grads;
        let mut total = 0.;
        let tokens;
        let mut rl_info = Value::Null;
        let mut actor = None;
        if c.objective == Objective::Grpo {
            let row = scheduled(&order, step);
            let r = match pending.take() {
                Some(group) => group,
                None => rollout(&net, &a, c, row, step, step)?,
            };
            r.validate(step, &row.id)?;
            if c.asynchronous && step + 1 < c.steps {
                actor = Some(launch(net.snapshot()?, step + 1, step));
            }
            tokens = r.samples.iter().map(|s| s.tokens.len()).sum();
            let reward = r.samples.iter().map(|s| s.reward).sum::<f64>() / c.group as f64;
            let batch = distributed::Batch::Policy(r);
            let result = peers.step(&local, &batch, step)?;
            grads = result.gradients;
            let loss = if grads.is_empty() {
                None
            } else {
                Some(result.loss)
            };
            let distributed::Batch::Policy(r) = batch else {
                unreachable!()
            };
            rl_info = json!({"behavior":r.behavior,"mean_reward":reward,"uniform":loss.is_none()});
            if let Some(l) = loss {
                total = l;
                if !replay.is_empty() && c.rehearsal_weight > 0. {
                    let example = scheduled(&replay, step);
                    let (p, t) = encode(&a, example, &example.answer)?;
                    let loss = (net.selected(&p, &t)?.1.mean_all()?.neg()? * c.rehearsal_weight)?;
                    total += f64::from(loss.to_scalar::<f32>()?);
                    net.accumulate(&loss, &mut grads, None)?;
                    rl_info["rehearsal"] = json!(example.id);
                }
            }
            let mut record = json!(r);
            record["base_revision"] = json!(a.revision);
            if c.checkpoints(r.behavior) {
                record["policy_sha256"] = json!(c.checkpoint_hash(r.behavior)?);
            }
            record["sampling"] = json!({"temperature":c.temperature,"max_tokens":c.max_tokens,"seed":c.seed.wrapping_add(step as u64)});
            record["verifier"] = json!(row.verifier);
            save_json(&c.output.join(format!("rollout-{step}.json")), &record)?;
        } else {
            let batch = distributed::Batch::Examples(
                (0..c.accumulation)
                    .map(|i| scheduled(&order, step * c.accumulation + i).clone())
                    .collect(),
            );
            let result = peers.step(&local, &batch, step)?;
            grads = result.gradients;
            total = result.loss;
            tokens = result.tokens;
        }
        let (grad_norm, lr) = if grads.is_empty() {
            (0., 0.)
        } else {
            opt.step(&net, c, grads)?
        };
        if let Some(job) = actor {
            pending = Some(
                job.join()
                    .map_err(|_| anyhow::anyhow!("rollout worker panicked"))??,
            );
        }
        let sec = began.elapsed().as_secs_f64();
        let metrics = json!({
            "step": step + 1, "updates": opt.updates, "lr": lr,
            "loss": total, "grad_norm": grad_norm,
            "tokens": tokens, "seconds": sec, "tokens_per_second": tokens as f64 / sec,
            "rollout": rl_info
        });
        if c.checkpoints(step + 1) {
            checkpoint(
                &c.output,
                &net,
                &opt,
                step + 1,
                metrics.clone(),
                pending.as_ref(),
            )?;
        }
        save_json(
            &c.output.join("status.json"),
            &json!({"state":"running","step":step+1,"steps":c.steps}),
        )?;
        println!("{metrics}");
        if c.evaluates(step + 1) && !cancel.exists() {
            validation(c, &a, &net, rows, &baseline, step + 1)?;
        }
    }
    drop(peers);
    drop(teacher);
    if cancel.exists() {
        return Ok("cancelled");
    }
    ensure!(
        opt.updates > 0,
        "no optimizer updates: all GRPO groups had uniform rewards"
    );
    // Evaluation can be interrupted after checkpoint rename. Rebuild missing evaluations.
    let mut best = 0;
    let mut best_gain = 0.;
    for step in 1..=c.steps {
        if !c.evaluates(step) {
            continue;
        }
        let path = c.output.join(format!("validation-{step}.json"));
        if !path.exists() {
            restore(&c.output, &net, step, false)?;
            validation(c, &a, &net, rows, &baseline, step)?;
        }
        let v: Value = read_json(&path)?;
        ensure!(
            v["checkpoint"] == c.checkpoint_hash(step)?,
            "validation belongs to a different checkpoint at step {step}"
        );
        let gain = v["comparison"]["target_gain"]
            .as_f64()
            .context("invalid comparison")?;
        if v["comparison"]["eligible"] == true && gain > best_gain {
            best = step;
            best_gain = gain;
        }
    }
    restore(&c.output, &net, best, false)?;
    // Test the exact exported computation. Merging an adapter or changing compute precision
    // can alter a close greedy decision even when the training loss barely changes.
    let serving_export = |step| -> Result<Artifact> {
        let dest = c.output.join(format!("export-step-{step}"));
        let hash = c.checkpoint_hash(step)?;
        if !dest.exists() {
            let model = if step == 0 { eval_base } else { &net };
            write_export(model, &a, &dest, Some(&hash))?;
        }
        ensure!(
            fs::read_to_string(dest.join("checkpoint.sha256"))? == hash,
            "stale export at step {step}"
        );
        Artifact::open(&dest.join("model.json"))
    };
    let mut exported = serving_export(best)?;
    let serving_candidate = if best > 0 {
        Some(Network::load(&exported, &Device::Cpu, "frozen", 0, 0)?)
    } else {
        None
    };
    let candidate_model = serving_candidate.as_ref().unwrap_or(eval_base);
    match review_candidate(c, &a, rows, eval_base, candidate_model, best, "validation")? {
        None => return Ok("awaiting_review"),
        Some(false) => best = 0,
        Some(true) => {}
    }
    let base_test = measure(eval_base, &a, rows, "test", c.max_tokens)?;
    let candidate = if best == 0 {
        base_test.clone()
    } else {
        measure(candidate_model, &a, rows, "test", c.max_tokens)?
    };
    let comparison = compare(
        &base_test,
        &candidate,
        &c.target_domain,
        c.protected_margin,
        c.min_sources,
    )?;
    save_json(
        &c.output.join("test.json"),
        &json!({"step":best,"base":base_test,"candidate":candidate,"comparison":comparison}),
    )?;
    if best > 0 {
        let accepted = if comparison["eligible"] == true {
            match review_candidate(c, &a, rows, eval_base, candidate_model, best, "test")? {
                None => return Ok("awaiting_review"),
                Some(pass) => pass,
            }
        } else {
            false
        };
        if !accepted {
            best = 0;
        }
    }
    if best == 0 && serving_candidate.is_some() {
        exported = serving_export(0)?;
    }
    if cancel.exists() {
        return Ok("cancelled");
    }
    save_json(
        &c.output.join("selected.json"),
        &json!({"step":best,"base_revision":a.revision,"revision":exported.revision,"manifest":format!("export-step-{best}/model.json")}),
    )?;
    Ok("completed")
}
fn review_candidate(
    c: &Run,
    a: &Artifact,
    rows: &[Row],
    reference: &Network,
    net: &Network,
    best: usize,
    split: &str,
) -> Result<Option<bool>> {
    let prose: Vec<_> = rows
        .iter()
        .filter(|r| r.split == split && r.reference && !r.messages.is_empty())
        .collect();
    if best > 0 && !prose.is_empty() {
        let dir = c.output.join(if split == "validation" {
            format!("review-{best}")
        } else {
            format!("review-test-{best}")
        });
        let revisions = [a.revision.clone(), c.checkpoint_hash(best)?];
        let suite = c.suite.as_ref().unwrap_or(&c.dataset);
        if !dir.exists() {
            let mut outputs = vec![];
            for model in [reference, net] {
                let mut answers = vec![];
                for row in &prose {
                    let p = a.prompt(&row.messages)?;
                    answers.push(
                        sample(
                            model,
                            a,
                            &p,
                            c.max_tokens,
                            0.,
                            &mut StdRng::seed_from_u64(0),
                        )?
                        .2,
                    );
                }
                outputs.push(answers);
            }
            packet(
                &prose,
                &outputs,
                &revisions,
                suite,
                &dir,
                split,
                c.max_tokens,
            )?;
        }
        let key: Value = read_json(&dir.join("key.json"))?;
        let review: Value = read_json(&dir.join("review.json"))?;
        let id = digest(&serde_json::to_vec(&(
            &review["pairs"],
            &key["key"],
            &revisions,
        ))?);
        ensure!(
            key["review_id"] == id
                && review["review_id"] == id
                && key["model_revisions"] == json!(revisions)
                && key["split"] == split
                && key["suite"] == file_hash(suite)?
                && key["max_tokens"] == c.max_tokens,
            "stale {split} review at step {best}"
        );
        let ratings = dir.join("ratings.json");
        if !ratings.exists() {
            save_json(
                &c.output.join("pending-review.json"),
                &json!({"step":best,"split":split}),
            )?;
            println!(
                "{}",
                json!({"review":dir.join("review.json"),"save_ratings_as":ratings})
            );
            return Ok(None);
        }
        let grades = grade_values(&key, &read_json(&ratings)?)?;
        let mut groups = BTreeMap::<&str, BTreeMap<&str, Vec<f64>>>::new();
        for v in grades["samples"].as_array().unwrap() {
            groups
                .entry(v["domain"].as_str().unwrap())
                .or_default()
                .entry(v["source"].as_str().unwrap())
                .or_default()
                .push(v["candidate_minus_base"].as_f64().unwrap());
        }
        let pass = groups.into_iter().all(|(domain, group)| {
            let delta: Vec<_> = group
                .values()
                .map(|v| v.iter().sum::<f64>() / v.len() as f64)
                .collect();
            let lower = paired_bound(&delta).1;
            delta.len() >= c.min_sources
                && if domain == c.target_domain {
                    lower > 0.
                } else {
                    lower >= -c.protected_margin
                }
        });
        save_json(
            &dir.join("decision.json"),
            &json!({"pass":pass,"grades":grades}),
        )?;
        return Ok(Some(pass));
    }
    Ok(Some(true))
}
fn validation(
    c: &Run,
    a: &Artifact,
    n: &Network,
    rows: &[Row],
    base: &[Measurement],
    step: usize,
) -> Result<()> {
    let began = Instant::now();
    let samples = measure(n, a, rows, "validation", c.max_tokens)?;
    let comparison = compare(
        base,
        &samples,
        &c.target_domain,
        c.protected_margin,
        c.min_sources,
    )?;
    save_json(
        &c.output.join(format!("validation-{step}.json")),
        &json!({
            "step": step, "checkpoint": c.checkpoint_hash(step)?,
            "samples": samples, "comparison": comparison, "seconds": began.elapsed().as_secs_f64()
        }),
    )
}
pub fn export(path: &Path, step: usize, dest: &Path) -> Result<()> {
    let c = Run::open(path)?;
    let a = Artifact::open(&c.model)?;
    ensure!(
        read_json::<Value>(&c.output.join("identity.json"))? == identity(&c, &a)?,
        "run identity changed"
    );
    let n = c.network(&a, &c.mode)?;
    restore(&c.output, &n, step, false)?;
    write_export(&n, &a, dest, Some(&c.checkpoint_hash(step)?))
}
pub fn evaluate(
    base: &Path,
    candidate: &Path,
    suite: &Path,
    target: &str,
    margin: f64,
) -> Result<Value> {
    let d = data::read(suite, false)?;
    let mut results = vec![];
    let mut revisions = vec![];
    for path in [base, candidate] {
        let a = Artifact::open(path)?;
        let n = Network::load(&a, &Device::Cpu, "frozen", 0, 0)?;
        results.push(measure(&n, &a, &d, "test", 64)?);
        revisions.push(a.revision);
    }
    Ok(
        json!({"revisions":revisions,"dataset":file_hash(suite)?,"decoding":{"temperature":0,"max_tokens":64},"comparison":compare(&results[0],&results[1],target,margin,8)?,"samples":results}),
    )
}
pub fn sequence(teacher: &Path, input: &Path, out: &Path) -> Result<()> {
    let a = Artifact::open(teacher)?;
    let net = Network::load(&a, &Device::Cpu, "frozen", 0, 0)?;
    let rows = data::read(input, false)?;
    let mut lines = Vec::new();
    let mut accepted = 0;
    for mut row in rows {
        if row.split != "train" {
            writeln!(lines, "{}", serde_json::to_string(&row)?)?;
            continue;
        }
        ensure!(
            !row.reference && !row.messages.is_empty(),
            "sequence distillation needs verifiable prompts"
        );
        let p = a.prompt(&row.messages)?;
        let seed = u64::from_str_radix(&digest(row.id.as_bytes())[..16], 16)?;
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..4 {
            let (_, _, response) = sample(&net, &a, &p, 64, 1., &mut rng)?;
            if row.accepts(&response) {
                if response.trim() != row.answer.trim() {
                    row.alternate_answers
                        .retain(|a| a.trim() != response.trim());
                    row.alternate_answers.push(row.answer.clone());
                }
                row.answer = response;
                let mut v = json!(row);
                v["teacher"] =
                    json!({"revision":a.revision,"seed":seed,"temperature":1,"max_tokens":64});
                writeln!(lines, "{v}")?;
                accepted += 1;
                break;
            }
        }
    }
    ensure!(accepted > 0, "no accepted training examples");
    File::create_new(out)?.write_all(&lines)?;
    Ok(())
}

/// Build a packet for the reviewer and a separate answer key for the operator.
/// Generate only from held-out rows, using identical decoding for both policies.
pub fn blind(base: &Path, candidate: &Path, suite: &Path, out: &Path, split: &str) -> Result<()> {
    ensure!(
        matches!(split, "validation" | "test"),
        "review requires held-out data"
    );
    let rows = data::read(suite, false)?;
    let rows: Vec<_> = rows
        .iter()
        .filter(|r| r.split == split && r.reference && !r.messages.is_empty())
        .collect();
    ensure!(
        !rows.is_empty(),
        "no open-ended conversations on the requested split"
    );
    let mut outputs = vec![];
    let mut revisions = vec![];
    for path in [base, candidate] {
        let a = Artifact::open(path)?;
        let n = Network::load(&a, &Device::Cpu, "frozen", 0, 0)?;
        let mut answers = vec![];
        for r in &rows {
            let p = a.prompt(&r.messages)?;
            let (_, _, text) = sample(&n, &a, &p, 128, 0., &mut StdRng::seed_from_u64(0))?;
            answers.push(text);
        }
        outputs.push(answers);
        revisions.push(a.revision);
    }
    packet(&rows, &outputs, &revisions, suite, out, split, 128)
}
fn packet(
    rows: &[&Row],
    outputs: &[Vec<String>],
    revisions: &[String],
    suite: &Path,
    out: &Path,
    split: &str,
    max_tokens: usize,
) -> Result<()> {
    let mut rng = rand::rng();
    let mut pairs = vec![];
    let mut key = vec![];
    for (i, r) in rows.iter().enumerate() {
        let left = usize::from(rng.random::<bool>());
        let prompt = r
            .messages
            .iter()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n");
        pairs.push(json!({"id":r.id,"prompt":prompt,"a":outputs[left][i],"b":outputs[1-left][i]}));
        key.push(json!({"id":r.id,"source":r.source,"domain":r.domain,"candidate_side":if left==1{"A"}else{"B"}}));
    }
    let id = digest(&serde_json::to_vec(&(&pairs, &key, &revisions))?);
    let staging = out.with_file_name(format!(
        ".review-{}-{}",
        std::process::id(),
        rng.random::<u64>()
    ));
    fs::create_dir(&staging)?;
    save_json(
        &staging.join("review.json"),
        &json!({"review_id":id,"pairs":pairs}),
    )?;
    save_json(
        &staging.join("key.json"),
        &json!({"review_id":id,"key":key,"model_revisions":revisions,"suite":file_hash(suite)?,"split":split,"max_tokens":max_tokens,"temperature":0}),
    )?;
    fs::rename(staging, out)?;
    Ok(())
}
pub fn grade(key: &Path, ratings: &Path) -> Result<Value> {
    let key: Value = read_json(key)?;
    let votes: Value = read_json(ratings)?;
    grade_values(&key, &votes)
}
pub fn grade_values(key: &Value, votes: &Value) -> Result<Value> {
    ensure!(
        key["review_id"].is_string() && key["review_id"] == votes["review_id"],
        "review mismatch"
    );
    let mut voted = BTreeMap::new();
    for v in votes["ratings"].as_array().context("missing ratings")? {
        let side = v["winner"].as_str().context("missing vote")?;
        ensure!(
            matches!(side, "A" | "B" | "tie")
                && voted
                    .insert(v["id"].as_str().context("missing ID")?, side)
                    .is_none(),
            "invalid or duplicate vote"
        );
    }
    let mut totals = BTreeMap::<String, [usize; 3]>::new();
    let mut measurements = vec![];
    for row in key["key"].as_array().context("invalid answer key")? {
        let id = row["id"].as_str().context("missing ID")?;
        let v = voted.remove(id).context("incomplete review")?;
        let which = if v == "tie" {
            1
        } else if row["candidate_side"] == v {
            0
        } else {
            2
        };
        let domain = row["domain"].as_str().context("missing domain")?;
        totals.entry(domain.into()).or_default()[which] += 1;
        measurements.push(json!({"id":id,"domain":domain,"source":row["source"],"candidate_minus_base":([1,0,-1][which])}));
    }
    ensure!(voted.is_empty(), "extra vote IDs");
    Ok(
        json!({"review_id":key["review_id"],"revisions":key["model_revisions"],"split":key["split"],"columns":["wins","ties","losses"],"domains":totals,"samples":measurements}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn artifact() -> Artifact {
        Artifact::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/dense.json"
        )))
        .unwrap()
    }
    #[test]
    fn zero_reward_variance_skips_the_optimizer() {
        assert_eq!(advantage(&[1., 1.]), [0., 0.]);
        let a = artifact();
        let net = Network::load(&a, &Device::Cpu, "lora", 2, 2).unwrap();
        let group = Rollout {
            step: 0,
            behavior: 0,
            example: "same".into(),
            prompt: vec![4],
            samples: (0..2)
                .map(|_| Sample {
                    tokens: vec![2],
                    old: vec![-1.],
                    text: "ok".into(),
                    reward: 1.,
                })
                .collect(),
        };
        group.validate(0, "same").unwrap();
        assert!(group.validate(1, "same").is_err());
        assert!(group.validate(0, "different").is_err());
        let stale = Rollout {
            step: 3,
            behavior: 0,
            example: "same".into(),
            prompt: vec![4],
            samples: vec![],
        };
        assert!(stale.validate(3, "same").is_err());
        assert!(grpo_range(
            &net,
            &net.frozen_base(),
            &Run::default(),
            &group,
            &mut HashMap::new(),
            0..group.samples.len()
        )
        .unwrap()
        .is_none())
    }
    #[test]
    fn cached_sampling_matches_teacher_forcing() -> Result<()> {
        let a = artifact();
        let net = Network::load(&a, &Device::Cpu, "lora", 2, 42)?;
        let prompt = [4, 1, 6, 5, 1];
        let temp = 0.83;
        let (tokens, old, _) = sample(&net, &a, &prompt, 8, temp, &mut StdRng::seed_from_u64(34))?;
        let (logits, _) = net.selected(&prompt, &tokens)?;
        let logp = ops::log_softmax(&(logits / temp)?, 1)?
            .gather(
                &Tensor::new(tokens.as_slice(), &net.device)?.unsqueeze(1)?,
                1,
            )?
            .squeeze(1)?;
        assert!(
            logp.sub(&Tensor::new(old.as_slice(), &net.device)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?
                < 2e-5
        );
        Ok(())
    }
    #[test]
    fn target_gains_cannot_hide_a_regression_or_small_sample() -> Result<()> {
        fn scores(target: f64, writing: f64, n: usize) -> Vec<Measurement> {
            (0..n)
                .flat_map(|i| {
                    [("math", target), ("writing", writing)].into_iter().map(
                        move |(domain, value)| Measurement {
                            id: format!("{domain}-{i}"),
                            source: format!("source-{i}"),
                            domain: domain.into(),
                            metric: "score".into(),
                            value,
                            response: None,
                        },
                    )
                })
                .collect()
        }
        let base = scores(0., 1., 10);
        assert_eq!(
            compare(&base, &scores(1., 0.9, 10), "math", 0.02, 8)?["eligible"],
            false
        );
        assert_eq!(
            compare(&base, &scores(1., 1., 10), "math", 0.02, 8)?["eligible"],
            true
        );
        assert_eq!(
            compare(&base, &scores(1., 1., 10), "math", 0.02, 11)?["eligible"],
            false
        );
        let mut floor = scores(0., 0., 10);
        for row in &mut floor {
            row.response = Some(String::new());
        }
        assert_eq!(
            compare(&floor, &scores(1., 0., 10), "math", 0.02, 8)?["eligible"],
            false
        );
        Ok(())
    }
}
