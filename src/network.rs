//! Differentiable dense Llama and hybrid Qwen3.5 text backbones. Sequence is unpadded; only requested output
//! positions are projected to the vocabulary. Base tensors are immutable in LoRA mode.
use crate::artifact::{read_json, text_config, Artifact};
use anyhow::{ensure, Context, Result};
use candle_core::{safetensors, DType, Device, Tensor, Var, D};
use candle_nn::ops;
use candle_transformers::models::llama::{Config, Llama3RopeType, LlamaConfig};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

use crate::qwen35::Hybrid;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use std::sync::Arc;

#[derive(Clone)]
pub enum BaseWeight {
    Dense(Tensor),
    Q4(Arc<QTensor>),
}
impl BaseWeight {
    fn shape(&self) -> &candle_core::Shape {
        match self {
            Self::Dense(t) => t.shape(),
            Self::Q4(q) => q.shape(),
        }
    }
    fn device(&self) -> Device {
        match self {
            Self::Dense(t) => t.device().clone(),
            Self::Q4(q) => q.device(),
        }
    }
    fn tensor(&self) -> Result<Tensor> {
        match self {
            Self::Dense(t) => Ok(t.clone()),
            Self::Q4(q) => Ok(q.dequantize(&q.device())?),
        }
    }
    pub fn numel(&self) -> usize {
        self.shape().elem_count()
    }
    pub fn bytes(&self) -> usize {
        match self {
            Self::Dense(t) => t.elem_count() * t.dtype().size_in_bytes(),
            Self::Q4(q) => q.storage_size_in_bytes(),
        }
    }
}
pub struct Network {
    pub(crate) hybrid: Option<Hybrid>,
    head: usize,
    rotary: usize,
    pub cfg: Config,
    pub base: HashMap<String, BaseWeight>,
    pub vars: BTreeMap<String, Var>,
    pub full: bool,
    pub scale: f64,
    pub compute: DType,
    packed_inference: bool,
    cos: Tensor,
    sin: Tensor,
    pub device: Device,
}
impl Network {
    pub fn architecture(&self) -> &'static str {
        if self.hybrid.is_some() {
            "qwen3_5_text"
        } else {
            "llama"
        }
    }
    pub fn load(a: &Artifact, device: &Device, mode: &str, rank: usize, seed: u64) -> Result<Self> {
        Self::placed(
            a,
            std::slice::from_ref(device),
            DType::F32,
            mode,
            rank,
            seed,
        )
    }
    pub fn placed(
        a: &Artifact,
        devices: &[Device],
        compute: DType,
        mode: &str,
        rank: usize,
        seed: u64,
    ) -> Result<Self> {
        let device = devices.first().context("empty device placement")?;
        let mut gguf = if a.cfg.model.is_file() {
            Some(crate::gguf::Reader::open(&a.cfg.model)?)
        } else {
            None
        };
        let raw: Value = match &gguf {
            Some(r) => r.config.clone(),
            None => read_json(&a.cfg.model.join("config.json"))?,
        };
        let nested = raw["model_type"] == "qwen3_5";
        let qwen = nested || raw["model_type"] == "qwen3_5_text";
        let raw = text_config(&raw)?;
        let mut common = raw.clone();
        let rope = &raw["rope_parameters"];
        if !qwen && rope.is_object() {
            if let Some(theta) = rope["rope_theta"].as_f64() {
                common["rope_theta"] = serde_json::json!(theta);
            }
            match rope["rope_type"].as_str().unwrap_or("default") {
                "default" => {}
                "llama3" => common["rope_scaling"] = rope.clone(),
                other => anyhow::bail!("unsupported Llama RoPE scaling {other}"),
            }
        }
        let mut cfg = serde_json::from_value::<LlamaConfig>(common)?.into_config(false);
        let hybrid = if qwen {
            Some(Hybrid::parse(raw, cfg.num_hidden_layers)?)
        } else {
            None
        };
        ensure!(
            cfg.num_attention_heads > 0
                && cfg.num_key_value_heads > 0
                && (qwen || cfg.hidden_size % cfg.num_attention_heads == 0)
                && cfg.num_attention_heads % cfg.num_key_value_heads == 0,
            "invalid attention dimensions"
        );
        ensure!(
            a.tok
                .get_vocab(true)
                .values()
                .all(|id| (*id as usize) < cfg.vocab_size),
            "tokenizer exceeds model vocabulary"
        );
        ensure!(
            cfg.num_hidden_layers > 0 && devices.len() <= cfg.num_hidden_layers,
            "device placement exceeds available layers"
        );
        let default_head = cfg.hidden_size / cfg.num_attention_heads;
        let head = raw["head_dim"]
            .as_u64()
            .unwrap_or(if qwen { 256 } else { default_head as u64 }) as usize;
        ensure!(
            head > 0 && (qwen || head == default_head),
            "unsupported head dimension"
        );
        let h = if qwen {
            let rope = &raw["rope_parameters"];
            ensure!(
                rope["rope_type"].as_str().unwrap_or("default") == "default",
                "unsupported Qwen RoPE scaling"
            );
            cfg.rope_theta = rope["rope_theta"]
                .as_f64()
                .or(raw["rope_theta"].as_f64())
                .unwrap_or(10000.) as f32;
            (head as f64
                * rope["partial_rotary_factor"]
                    .as_f64()
                    .or(raw["partial_rotary_factor"].as_f64())
                    .unwrap_or(0.25)) as usize
        } else {
            head
        };
        ensure!(
            h > 0 && h <= head && h % 2 == 0 && cfg.rope_theta > 0.,
            "invalid rotary dimension"
        );
        cfg.max_position_embeddings = cfg.max_position_embeddings.min(a.cfg.context);
        let mut base = HashMap::new();
        let mut insert = |name: String, t: Tensor| -> Result<()> {
            let value = if mode == "qlora" && t.rank() == 2 && t.dim(1)? % 32 == 0 {
                BaseWeight::Q4(Arc::new(QTensor::quantize(&t, GgmlDType::Q4_0)?))
            } else {
                BaseWeight::Dense(t)
            };
            ensure!(
                base.insert(name, value).is_none(),
                "duplicate weight in shards"
            );
            Ok(())
        };
        let packed_inference = mode == "packed";
        ensure!(
            !packed_inference || (qwen && gguf.is_some() && devices.iter().all(Device::is_cpu)),
            "packed inference requires Qwen3.5 GGUF on CPU"
        );
        if let Some(reader) = &mut gguf {
            for (name, tensor) in reader.tensors(devices, packed_inference, &mut insert)? {
                base.insert(name, BaseWeight::Q4(Arc::new(tensor)));
            }
        } else {
            for p in &a.files {
                // The input checkpoint is immutable for the duration of the run.
                let mapped = unsafe { safetensors::MmapedSafetensors::new(p)? };
                for (name, _) in mapped.tensors() {
                    let source_name = name;
                    let name = if qwen && source_name.starts_with("model.language_model.") {
                        source_name.replacen("model.language_model.", "model.", 1)
                    } else if (nested && source_name.starts_with("model.visual."))
                        || (qwen
                            && (source_name.starts_with("mtp.")
                                || source_name.starts_with("model.mtp.")))
                        || source_name.ends_with(".rotary_emb.inv_freq")
                    {
                        continue;
                    } else {
                        source_name.clone()
                    };
                    let placement = if let Some(layer) = name.strip_prefix("model.layers.") {
                        let index: usize = layer.split('.').next().unwrap().parse()?;
                        ensure!(index < cfg.num_hidden_layers, "unexpected layer");
                        &devices[index * devices.len() / cfg.num_hidden_layers]
                    } else {
                        device
                    };
                    let t = mapped.load(&source_name, placement)?.to_dtype(DType::F32)?;
                    insert(name, t)?;
                }
            }
        }
        let mut expected = std::collections::HashSet::new();
        let mut check = |name: &str, shape: &[usize]| -> Result<()> {
            expected.insert(name.to_owned());
            let t = base.get(name).with_context(|| format!("missing {name}"))?;
            ensure!(
                t.shape().dims() == shape,
                "invalid shape for {name}: expected {shape:?}, got {:?}",
                t.shape().dims()
            );
            Ok(())
        };
        let hidden = cfg.hidden_size;
        check("model.embed_tokens.weight", &[cfg.vocab_size, hidden])?;
        check("model.norm.weight", &[hidden])?;
        if !cfg.tie_word_embeddings {
            check("lm_head.weight", &[cfg.vocab_size, hidden])?;
        }
        for layer in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            let mut tensor = |key: &str, dims: &[usize]| check(&format!("{prefix}.{key}"), dims);
            tensor("input_layernorm.weight", &[hidden])?;
            tensor("post_attention_layernorm.weight", &[hidden])?;
            tensor("mlp.gate_proj.weight", &[cfg.intermediate_size, hidden])?;
            tensor("mlp.up_proj.weight", &[cfg.intermediate_size, hidden])?;
            tensor("mlp.down_proj.weight", &[hidden, cfg.intermediate_size])?;
            if let Some(h) = hybrid.as_ref().filter(|h| h.linear[layer]) {
                h.check_layer(tensor, hidden)?;
            } else {
                let q = cfg.num_attention_heads * head;
                let kv = cfg.num_key_value_heads * head;
                tensor(
                    "self_attn.q_proj.weight",
                    &[if qwen { q * 2 } else { q }, hidden],
                )?;
                tensor("self_attn.k_proj.weight", &[kv, hidden])?;
                tensor("self_attn.v_proj.weight", &[kv, hidden])?;
                tensor("self_attn.o_proj.weight", &[hidden, q])?;
                if qwen {
                    tensor("self_attn.q_norm.weight", &[head])?;
                    tensor("self_attn.k_norm.weight", &[head])?;
                }
            }
        }
        if cfg.tie_word_embeddings {
            base.remove("lm_head.weight");
        }
        if let Some(extra) = base.keys().find(|name| !expected.contains(*name)) {
            anyhow::bail!("unrecognized text-model weight {extra}");
        }
        ensure!(
            packed_inference || matches!(mode, "frozen" | "lora" | "qlora" | "full"),
            "unknown update mode"
        );
        ensure!(
            mode != "qlora" || base.values().any(|v| matches!(v, BaseWeight::Q4(_))),
            "no block-aligned matrices for Q4_0"
        );
        let mut rng = StdRng::seed_from_u64(seed);
        let mut vars = BTreeMap::new();
        for name in base.keys().collect::<std::collections::BTreeSet<_>>() {
            let t = &base[name];
            if mode == "full" {
                vars.insert(name.clone(), Var::from_tensor(&t.tensor()?)?);
            }
            if matches!(mode, "lora" | "qlora")
                && (name.ends_with("q_proj.weight")
                    || name.ends_with("v_proj.weight")
                    || (qwen && name.ends_with("in_proj_qkv.weight")))
            {
                let (out, input) = t.shape().dims2()?;
                ensure!(rank > 0, "rank must be positive");
                let init = (0..rank * input)
                    .map(|_| (rng.random::<f32>() - 0.5) * 2. / (input as f32).sqrt())
                    .collect::<Vec<_>>();
                vars.insert(
                    format!("{name}.A"),
                    Var::from_vec(init, (rank, input), &t.device())?,
                );
                vars.insert(
                    format!("{name}.B"),
                    Var::zeros((out, rank), DType::F32, &t.device())?,
                );
            }
        }
        ensure!(
            packed_inference || mode == "frozen" || !vars.is_empty(),
            "no trainable parameters"
        );
        let frequencies = (0..h / 2)
            .map(|i| {
                let f = 1. / cfg.rope_theta.powf((2 * i) as f32 / h as f32);
                if let Some(r) = &cfg.rope_scaling {
                    if !matches!(r.rope_type, Llama3RopeType::Default) {
                        let smooth = ((r.original_max_position_embeddings as f32 * f
                            / std::f32::consts::TAU
                            - r.low_freq_factor)
                            / (r.high_freq_factor - r.low_freq_factor))
                            .clamp(0., 1.);
                        return f * ((1. - smooth) / r.factor + smooth);
                    }
                }
                f
            })
            .collect::<Vec<_>>();
        let theta = Tensor::arange(0u32, cfg.max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            .matmul(&Tensor::new(frequencies.as_slice(), device)?.unsqueeze(0)?)?;
        Ok(Self {
            hybrid,
            head,
            rotary: h,
            cfg,
            base,
            vars,
            full: mode == "full",
            packed_inference,
            scale: 1.,
            compute,
            cos: theta.cos()?,
            sin: theta.sin()?,
            device: device.clone(),
        })
    }
    pub fn snapshot(&self) -> Result<Self> {
        let mut vars = BTreeMap::new();
        for (k, v) in &self.vars {
            vars.insert(k.clone(), Var::from_tensor(&v.detach())?);
        }
        Ok(Self {
            hybrid: self.hybrid.clone(),
            head: self.head,
            rotary: self.rotary,
            cfg: self.cfg.clone(),
            base: self.base.clone(),
            vars,
            full: self.full,
            packed_inference: self.packed_inference,
            scale: self.scale,
            compute: self.compute,
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            device: self.device.clone(),
        })
    }
    pub fn frozen_base(&self) -> Self {
        Self {
            hybrid: self.hybrid.clone(),
            head: self.head,
            rotary: self.rotary,
            cfg: self.cfg.clone(),
            base: self.base.clone(),
            vars: BTreeMap::new(),
            full: false,
            packed_inference: self.packed_inference,
            scale: 1.,
            compute: self.compute,
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            device: self.device.clone(),
        }
    }
    pub(crate) fn weight(&self, name: &str) -> Result<Tensor> {
        if self.full {
            Ok(self
                .vars
                .get(name)
                .with_context(|| format!("missing {name}"))?
                .as_tensor()
                .clone())
        } else {
            self.base
                .get(name)
                .with_context(|| format!("missing {name}"))?
                .tensor()
        }
    }
    pub(crate) fn linear(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        if self.packed_inference {
            if let Some(BaseWeight::Q4(q)) = self.base.get(name) {
                return Ok(x.apply(&QMatMul::QTensor(q.clone()))?);
            }
        }
        let input = x.to_dtype(self.compute)?;
        let w = self.weight(name)?.to_dtype(self.compute)?;
        let y = if self.compute == DType::BF16 && x.device().is_cpu() {
            // Candle's CPU backend lacks BF16 GEMM. Round the operands, accumulate in
            // F32 and round the product to the requested output precision.
            input
                .to_dtype(DType::F32)?
                .matmul(&w.to_dtype(DType::F32)?.t()?)?
                .to_dtype(DType::BF16)?
        } else {
            input.matmul(&w.t()?)?
        }
        .to_dtype(DType::F32)?;
        if let Some(a) = self.vars.get(&format!("{name}.A")) {
            let b = &self.vars[&format!("{name}.B")];
            return Ok((y + (x.matmul(&a.t()?)?.matmul(&b.t()?)? * self.scale)?)?);
        }
        Ok(y)
    }
    fn norm(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.cfg.rms_norm_eps)?.sqrt()?;
        let weight = self.weight(name)?;
        let scale = if self.hybrid.is_some() {
            (weight + 1.)?
        } else {
            weight.clone()
        };
        Ok(x.broadcast_div(&rms)?.broadcast_mul(&scale)?)
    }
    pub fn logits(&self, ids: &[u32], start: usize) -> Result<Tensor> {
        self.forward(ids, start, 0, None)
    }
    pub fn forward(
        &self,
        ids: &[u32],
        start: usize,
        position: usize,
        mut kv: Option<&mut Vec<(Tensor, Tensor)>>,
    ) -> Result<Tensor> {
        let n = ids.len();
        ensure!(
            start < n && position + n <= self.cfg.max_position_embeddings,
            "sequence exceeds context or empty target"
        );
        if let Some(cache) = kv.as_deref_mut() {
            if position == 0 {
                cache.clear()
            } else {
                ensure!(
                    cache.len() == self.cfg.num_hidden_layers && n == 1,
                    "invalid decode cache or continuation length"
                );
            }
        } else {
            ensure!(position == 0, "continuation requires a cache");
        }
        let mut x = self.embed_ids(ids)?;
        for layer in 0..self.cfg.num_hidden_layers {
            x = self.block(x, layer, position, kv.as_deref_mut())?;
        }
        self.output(&x, start)
    }
    fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self
            .weight("model.embed_tokens.weight")?
            .index_select(&Tensor::new(ids, &self.device)?, 0)?)
    }
    fn block(
        &self,
        mut x: Tensor,
        layer: usize,
        position: usize,
        kv: Option<&mut Vec<(Tensor, Tensor)>>,
    ) -> Result<Tensor> {
        let prefix = format!("model.layers.{layer}");
        let device = self
            .base
            .get(&format!("{prefix}.input_layernorm.weight"))
            .context("missing layer norm")?
            .device();
        x = x.to_device(&device)?;
        let z = self.norm(&x, &format!("{prefix}.input_layernorm.weight"))?;
        let mixed = match &self.hybrid {
            Some(h) if h.linear[layer] => self.delta_attention(h, &z, layer, position, kv)?,
            _ => self.attention(&z, layer, position, kv)?,
        };
        x = x.add(&mixed)?;
        let z = self.norm(&x, &format!("{prefix}.post_attention_layernorm.weight"))?;
        let gate = ops::silu(&self.linear(&z, &format!("{prefix}.mlp.gate_proj.weight"))?)?;
        let hidden = (gate * self.linear(&z, &format!("{prefix}.mlp.up_proj.weight"))?)?;
        Ok((x + self.linear(&hidden, &format!("{prefix}.mlp.down_proj.weight"))?)?)
    }
    fn attention(
        &self,
        z: &Tensor,
        layer: usize,
        position: usize,
        kv: Option<&mut Vec<(Tensor, Tensor)>>,
    ) -> Result<Tensor> {
        let n = z.dim(0)?;
        let c = &self.cfg;
        let head = self.head;
        let cos = self.cos.narrow(0, position, n)?;
        let sin = self.sin.narrow(0, position, n)?;
        let rotate = |t: &Tensor| -> Result<Tensor> {
            let cos = cos.to_device(t.device())?;
            let sin = sin.to_device(t.device())?;
            let a = t.narrow(2, 0, self.rotary / 2)?;
            let b = t.narrow(2, self.rotary / 2, self.rotary / 2)?;
            let rotated = Tensor::cat(
                &[
                    a.broadcast_mul(&cos)?.sub(&b.broadcast_mul(&sin)?)?,
                    b.broadcast_mul(&cos)?.add(&a.broadcast_mul(&sin)?)?,
                ],
                2,
            )?;
            if head == self.rotary {
                Ok(rotated)
            } else {
                Ok(Tensor::cat(
                    &[rotated, t.narrow(2, self.rotary, head - self.rotary)?],
                    2,
                )?)
            }
        };
        let repeat = |t: Tensor| -> Result<Tensor> {
            let g = c.num_attention_heads / c.num_key_value_heads;
            let n = t.dim(1)?;
            Ok(t.unsqueeze(1)?
                .broadcast_as((c.num_key_value_heads, g, n, head))?
                .contiguous()?
                .reshape((c.num_attention_heads, n, head))?)
        };
        let prefix = format!("model.layers.{layer}");
        let project = |name: &str, heads: usize| -> Result<Tensor> {
            Ok(self
                .linear(z, &format!("{prefix}.self_attn.{name}_proj.weight"))?
                .reshape((n, heads, head))?
                .transpose(0, 1)?
                .contiguous()?)
        };
        let (q, k, gate) = if self.hybrid.is_some() {
            let raw = self
                .linear(z, &format!("{prefix}.self_attn.q_proj.weight"))?
                .reshape((n, c.num_attention_heads, 2 * head))?;
            let q = self
                .norm(
                    &raw.narrow(2, 0, head)?,
                    &format!("{prefix}.self_attn.q_norm.weight"),
                )?
                .transpose(0, 1)?;
            let k = self.norm(
                &project("k", c.num_key_value_heads)?,
                &format!("{prefix}.self_attn.k_norm.weight"),
            )?;
            (
                q,
                k,
                Some(
                    raw.narrow(2, head, head)?
                        .reshape((n, head * c.num_attention_heads))?,
                ),
            )
        } else {
            (
                project("q", c.num_attention_heads)?,
                project("k", c.num_key_value_heads)?,
                None,
            )
        };
        let q = rotate(&q)?;
        let mut k = rotate(&k)?;
        let mut v = project("v", c.num_key_value_heads)?;
        if let Some(cache) = kv {
            if position == 0 {
                cache.push((k.detach(), v.detach()));
            } else {
                ensure!(n == 1, "cached decoding expects a single next token");
                ensure!(
                    cache[layer].0.dim(1)? == position,
                    "inconsistent cached attention position"
                );
                k = Tensor::cat(&[&cache[layer].0, &k], 1)?;
                v = Tensor::cat(&[&cache[layer].1, &v], 1)?;
                cache[layer] = (k.detach(), v.detach());
            }
        }
        let k = repeat(k)?;
        let v = repeat(v)?;
        let mut att = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (head as f64).sqrt())?;
        if n > 1 {
            let pos = Tensor::arange(0u32, n as u32, q.device())?;
            let mask = (pos
                .unsqueeze(0)?
                .broadcast_gt(&pos.unsqueeze(1)?)?
                .to_dtype(DType::F32)?
                * -1e9)?;
            att = att.broadcast_add(&mask)?;
        }
        let context = ops::softmax(&att, 2)?
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, c.num_attention_heads * head))?;
        let context = if let Some(gate) = gate {
            context.mul(&ops::sigmoid(&gate)?)?
        } else {
            context
        };
        self.linear(&context, &format!("{prefix}.self_attn.o_proj.weight"))
    }
    fn output(&self, x: &Tensor, start: usize) -> Result<Tensor> {
        let c = &self.cfg;
        let n = x.dim(0)?;
        let x = self.norm(
            &x.narrow(0, start, n - start)?.to_device(&self.device)?,
            "model.norm.weight",
        )?;
        self.linear(
            &x,
            if c.tie_word_embeddings {
                "model.embed_tokens.weight"
            } else {
                "lm_head.weight"
            },
        )
    }
    pub fn accumulate(
        &self,
        loss: &Tensor,
        grads: &mut HashMap<String, Tensor>,
        boundary: Option<&Var>,
    ) -> Result<Option<Tensor>> {
        let back = loss.backward()?;
        for (name, v) in &self.vars {
            if let Some(g) = back.get(v) {
                let accumulated = if let Some(old) = grads.remove(name) {
                    old.add(g)?
                } else {
                    g.clone()
                };
                grads.insert(name.clone(), accumulated.detach());
            }
        }
        Ok(boundary.and_then(|b| back.get(b)).map(Tensor::detach))
    }
    /// Retain block inputs only and recompute one block graph at a time during backward.
    pub fn checkpointed_nll(
        &self,
        prompt: &[u32],
        target: &[u32],
        divisor: usize,
        grads: &mut HashMap<String, Tensor>,
    ) -> Result<f32> {
        ensure!(
            !prompt.is_empty() && !target.is_empty(),
            "empty training sequence"
        );
        let mut ids = prompt.to_vec();
        ids.extend_from_slice(&target[..target.len() - 1]);
        ensure!(
            ids.len() <= self.cfg.max_position_embeddings,
            "sequence exceeds context"
        );
        let mut x = self.embed_ids(&ids)?.detach();
        let mut boundaries = Vec::with_capacity(self.cfg.num_hidden_layers);
        for layer in 0..self.cfg.num_hidden_layers {
            boundaries.push(x.clone());
            x = self.block(x, layer, 0, None)?.detach();
        }
        let last = Var::from_tensor(&x)?;
        let logits = self.output(&last, prompt.len() - 1)?;
        let labels = Tensor::new(target, &self.device)?.unsqueeze(1)?;
        let loss = (ops::log_softmax(&logits, 1)?
            .gather(&labels, 1)?
            .mean_all()?
            .neg()?
            / divisor as f64)?;
        let value = loss.to_scalar::<f32>()?;
        ensure!(value.is_finite(), "non-finite loss");
        let mut upstream = self
            .accumulate(&loss, grads, Some(&last))?
            .context("no output gradient")?;
        for (layer, input) in boundaries.into_iter().enumerate().rev() {
            let input = Var::from_tensor(&input)?;
            let y = self.block(input.as_tensor().clone(), layer, 0, None)?;
            let vjp = y.mul(&upstream)?.sum_all()?;
            upstream = self
                .accumulate(&vjp, grads, Some(&input))?
                .context("no layer gradient")?;
        }
        if self.full {
            self.accumulate(
                &self.embed_ids(&ids)?.mul(&upstream)?.sum_all()?,
                grads,
                None,
            )?;
        }
        Ok(value)
    }
    pub fn selected(&self, prompt: &[u32], answer: &[u32]) -> Result<(Tensor, Tensor)> {
        ensure!(
            !prompt.is_empty() && !answer.is_empty(),
            "empty prompt or answer"
        );
        let mut input = prompt.to_vec();
        input.extend_from_slice(&answer[..answer.len() - 1]);
        let logits = self.logits(&input, prompt.len() - 1)?;
        let labels = Tensor::new(answer, &self.device)?.unsqueeze(1)?;
        let scores = ops::log_softmax(&logits, 1)?
            .gather(&labels, 1)?
            .squeeze(1)?;
        Ok((logits, scores))
    }
    pub(crate) fn merged_weight(&self, name: &str) -> Result<Tensor> {
        let base = self.weight(name)?.detach();
        if let Some(a) = self.vars.get(&format!("{name}.A")) {
            let b = self.vars[&format!("{name}.B")].detach();
            return Ok((base + (b.matmul(&a.detach())? * self.scale)?)?);
        }
        Ok(base)
    }
    pub fn merged(&self) -> Result<HashMap<String, Tensor>> {
        self.base
            .keys()
            .map(|name| Ok((name.clone(), self.merged_weight(name)?)))
            .collect()
    }
}
