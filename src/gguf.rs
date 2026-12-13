//! Translate dense GGUF text backbones into the parameter layout used for autodiff.
use anyhow::{ensure, Context, Result};
use candle_core::{
    quantized::{gguf_file::Content, GgmlDType, QTensor},
    Device, Tensor,
};
use serde_json::{json, Value};
use std::{fs::File, path::Path};

pub(crate) struct Reader {
    file: File,
    content: Content,
    pub config: Value,
}
impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let ct = Content::read(&mut file)?;
        let arch = ct
            .metadata
            .get("general.architecture")
            .context("missing GGUF architecture")?
            .to_string()?;
        ensure!(
            matches!(arch.as_str(), "llama" | "qwen35"),
            "unsupported GGUF text backbone"
        );
        let val = |key: &str| ct.metadata.get(&format!("{arch}.{key}"));
        let int = |k: &str| -> Result<usize> {
            Ok(val(k)
                .with_context(|| format!("missing {arch}.{k}"))?
                .to_u32()? as usize)
        };
        let default_int = |k: &str, default: usize| -> Result<usize> {
            Ok(val(k)
                .map(|v| v.to_u32())
                .transpose()?
                .map(|x| x as usize)
                .unwrap_or(default))
        };
        ensure!(
            default_int("expert_count", 0)? == 0,
            "GGUF expert layers unsupported"
        );
        ensure!(
            val("rope.scaling.type")
                .map(|v| v.to_string())
                .transpose()?
                .is_none_or(|s| s == "none" || s == "default")
                && !ct.tensor_infos.contains_key("rope_freqs.weight"),
            "unsupported GGUF frequency scaling"
        );
        let (vocab, hidden) = ct
            .tensor_infos
            .get("token_embd.weight")
            .context("missing embeddings")?
            .shape
            .dims2()?;
        let heads = int("attention.head_count")?;
        ensure!(
            heads > 0 && hidden == int("embedding_length")?,
            "inconsistent GGUF head or hidden dimensions"
        );
        let head = default_int("attention.key_length", hidden / heads)?;
        let draft = default_int("nextn_predict_layers", 0)?;
        ensure!(
            draft == 0 || arch == "qwen35",
            "unsupported GGUF prediction layers"
        );
        let layers = int("block_count")?
            .checked_sub(draft)
            .filter(|n| *n > 0)
            .context("invalid GGUF backbone count")?;
        let rotary = default_int("rope.dimension_count", head)?;
        let theta = val("rope.freq_base")
            .map(|x| x.to_f32())
            .transpose()?
            .unwrap_or(10000.);
        let mut config = json!({"model_type":if arch=="llama"{"llama"}else{"qwen3_5_text"},
            "vocab_size":vocab,"hidden_size":hidden,"num_hidden_layers":layers,"head_dim":head,
            "num_attention_heads":heads,"num_key_value_heads":default_int("attention.head_count_kv",heads)?,
            "intermediate_size":int("feed_forward_length")?,"max_position_embeddings":int("context_length")?,
            "rms_norm_eps":val("attention.layer_norm_rms_epsilon").context("missing GGUF RMS epsilon")?.to_f32()?,
            "tie_word_embeddings":!ct.tensor_infos.contains_key("output.weight"),"rope_theta":theta,"hidden_act":"silu"});
        ensure!(
            head > 0
                && rotary > 0
                && rotary <= head
                && default_int("attention.value_length", head)? == head,
            "invalid GGUF attention width"
        );
        if arch == "llama" {
            ensure!(head == rotary, "unsupported partial Llama GGUF rotary");
        } else {
            let vh = int("ssm.time_step_rank")?;
            let inner = int("ssm.inner_size")?;
            ensure!(vh > 0 && inner % vh == 0, "invalid GGUF value dimensions");
            for (name, value) in [
                ("linear_conv_kernel_dim", int("ssm.conv_kernel")?),
                ("linear_key_head_dim", int("ssm.state_size")?),
                ("linear_num_key_heads", int("ssm.group_count")?),
                ("linear_num_value_heads", vh),
                ("linear_value_head_dim", inner / vh),
            ] {
                config[name] = json!(value);
            }
            config["rope_parameters"] = json!({"rope_theta":theta,"rope_type":"default","partial_rotary_factor":rotary as f64/head as f64});
            config["layer_types"] = json!((0..layers)
                .map(|i| {
                    if ct
                        .tensor_infos
                        .contains_key(&format!("blk.{i}.ssm_conv1d.weight"))
                    {
                        "linear_attention"
                    } else {
                        "full_attention"
                    }
                })
                .collect::<Vec<_>>());
            config["architectures"] = json!(["Qwen3_5ForCausalLM"]);
        }
        Ok(Self {
            file,
            content: ct,
            config,
        })
    }
    pub fn tensors(
        &mut self,
        devices: &[Device],
        keep_q4: bool,
        mut sink: impl FnMut(String, Tensor) -> Result<()>,
    ) -> Result<Vec<(String, QTensor)>> {
        let mut packed = Vec::new();
        let c = self.config.clone();
        let dim = |key: &str| c[key].as_u64().unwrap_or(0) as usize;
        let qwen = c["model_type"] == "qwen3_5_text";
        let get = |this: &mut Self, name: &str, device: &Device| -> Result<Tensor> {
            Ok(this
                .content
                .tensor(&mut this.file, name, device)?
                .dequantize(device)?)
        };
        for (gg, hf) in [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output_norm.weight", "model.norm.weight"),
            ("output.weight", "lm_head.weight"),
        ] {
            if gg == "output.weight" && c["tie_word_embeddings"] == true {
                continue;
            }
            let t = get(self, gg, &devices[0])?;
            sink(
                hf.into(),
                if qwen && gg == "output_norm.weight" {
                    (t - 1.)?
                } else {
                    t
                },
            )?;
        }
        let layers = dim("num_hidden_layers");
        for i in 0..layers {
            let dev = &devices[i * devices.len() / layers];
            let name = |s: &str| format!("blk.{i}.{s}");
            let hf = |s: &str| format!("model.layers.{i}.{s}");
            for (gg, key) in [
                ("attn_norm", "input_layernorm"),
                (
                    if qwen {
                        "post_attention_norm"
                    } else {
                        "ffn_norm"
                    },
                    "post_attention_layernorm",
                ),
                ("ffn_gate", "mlp.gate_proj"),
                ("ffn_up", "mlp.up_proj"),
                ("ffn_down", "mlp.down_proj"),
            ] {
                let raw =
                    self.content
                        .tensor(&mut self.file, &name(&format!("{gg}.weight")), dev)?;
                let target = hf(&format!("{key}.weight"));
                if keep_q4 && gg.starts_with("ffn_") && raw.dtype() == GgmlDType::Q4_0 {
                    ensure!(
                        raw.shape().dims2()?.1.is_multiple_of(32),
                        "unaligned Q4_0 matrix"
                    );
                    packed.push((target, raw));
                    continue;
                }
                let t = raw.dequantize(dev)?;
                sink(
                    target,
                    if qwen && gg.ends_with("norm") {
                        (t - 1.)?
                    } else {
                        t
                    },
                )?;
            }
            if !qwen || c["layer_types"][i] == "full_attention" {
                for (gg, key) in [
                    ("attn_q", "q_proj"),
                    ("attn_k", "k_proj"),
                    ("attn_v", "v_proj"),
                    ("attn_output", "o_proj"),
                    ("attn_q_norm", "q_norm"),
                    ("attn_k_norm", "k_norm"),
                ] {
                    if !qwen && gg.ends_with("norm") {
                        continue;
                    }
                    let mut t = get(self, &name(&format!("{gg}.weight")), dev)?;
                    if qwen && gg.ends_with("norm") {
                        t = (t - 1.)?;
                    }
                    if !qwen && matches!(key, "q_proj" | "k_proj") {
                        let (out, input) = t.dims2()?;
                        let heads = if key == "q_proj" {
                            dim("num_attention_heads")
                        } else {
                            dim("num_key_value_heads")
                        };
                        ensure!(
                            heads > 0 && out % (heads * 2) == 0,
                            "invalid GGUF rotary projection"
                        );
                        t = t
                            .reshape((heads, out / (heads * 2), 2, input))?
                            .transpose(1, 2)?
                            .contiguous()?
                            .reshape((out, input))?;
                    }
                    sink(hf(&format!("self_attn.{key}.weight")), t)?;
                }
                continue;
            }
            let kh = dim("linear_num_key_heads");
            let vh = dim("linear_num_value_heads");
            let kd = dim("linear_key_head_dim");
            let vd = dim("linear_value_head_dim");
            ensure!(kh > 0 && vh > 0 && vh % kh == 0, "invalid GGUF delta heads");
            // llama.cpp stores value heads tiled by key group, HF stores each group's heads together.
            let rows = |t: Tensor, width: usize| -> Result<Tensor> {
                let dims = t.dims().to_vec();
                ensure!(dims[0] == vh * width, "invalid GGUF tiled channels");
                Ok(t.reshape((vh / kh, kh, width, t.elem_count() / dims[0]))?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape(dims)?)
            };
            let mixed = |t: Tensor| -> Result<Tensor> {
                let qk = 2 * kh * kd;
                Ok(Tensor::cat(
                    &[t.narrow(0, 0, qk)?, rows(t.narrow(0, qk, vh * vd)?, vd)?],
                    0,
                )?)
            };
            let read = |this: &mut Self, key: &str| get(this, &name(key), dev);
            let (qkv, z) = if self
                .content
                .tensor_infos
                .contains_key(&name("attn_qkv_gate.weight"))
            {
                let t = read(self, "attn_qkv_gate.weight")?;
                let width = 2 * kh * kd + vh * vd;
                (t.narrow(0, 0, width)?, t.narrow(0, width, vh * vd)?)
            } else {
                (
                    read(self, "attn_qkv.weight")?,
                    read(self, "attn_gate.weight")?,
                )
            };
            let (b, a) = if self
                .content
                .tensor_infos
                .contains_key(&name("ssm_beta_alpha.weight"))
            {
                let t = read(self, "ssm_beta_alpha.weight")?;
                (t.narrow(0, 0, vh)?, t.narrow(0, vh, vh)?)
            } else {
                (
                    read(self, "ssm_beta.weight")?,
                    read(self, "ssm_alpha.weight")?,
                )
            };
            for (key, t) in [
                ("in_proj_qkv.weight", mixed(qkv)?),
                ("in_proj_z.weight", rows(z, vd)?),
                ("in_proj_b.weight", rows(b, 1)?),
                ("in_proj_a.weight", rows(a, 1)?),
            ] {
                sink(hf(&format!("linear_attn.{key}")), t)?;
            }
            let aname = if self.content.tensor_infos.contains_key(&name("ssm_a")) {
                "ssm_a"
            } else {
                "ssm_a.weight"
            };
            for (key, t) in [
                ("A_log", rows(read(self, aname)?, 1)?.neg()?.log()?),
                ("dt_bias", rows(read(self, "ssm_dt.bias")?, 1)?),
                ("norm.weight", read(self, "ssm_norm.weight")?),
                (
                    "conv1d.weight",
                    mixed(read(self, "ssm_conv1d.weight")?)?.unsqueeze(1)?,
                ),
                (
                    "out_proj.weight",
                    rows(read(self, "ssm_out.weight")?.t()?.contiguous()?, vd)?
                        .t()?
                        .contiguous()?,
                ),
            ] {
                sink(hf(&format!("linear_attn.{key}")), t)?;
            }
        }
        Ok(packed)
    }
}
