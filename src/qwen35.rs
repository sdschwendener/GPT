//! Causal Gated DeltaNet for the dense Qwen3.5 text backbone.
use crate::network::Network;
use anyhow::{ensure, Context, Result};
use candle_core::{Tensor, D};
use candle_nn::ops;
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Deserialize)]
pub(crate) struct Hybrid {
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    #[serde(skip)]
    pub linear: Vec<bool>,
}
impl Hybrid {
    pub fn check_layer(
        &self,
        mut check: impl FnMut(&str, &[usize]) -> Result<()>,
        hidden: usize,
    ) -> Result<()> {
        let v = self.linear_num_value_heads * self.linear_value_head_dim;
        let total = 2 * self.linear_num_key_heads * self.linear_key_head_dim + v;
        for (key, out) in [
            ("in_proj_qkv", total),
            ("in_proj_z", v),
            ("in_proj_a", self.linear_num_value_heads),
            ("in_proj_b", self.linear_num_value_heads),
        ] {
            check(&format!("linear_attn.{key}.weight"), &[out, hidden])?;
        }
        check(
            "linear_attn.conv1d.weight",
            &[total, 1, self.linear_conv_kernel_dim],
        )?;
        check("linear_attn.dt_bias", &[self.linear_num_value_heads])?;
        check("linear_attn.A_log", &[self.linear_num_value_heads])?;
        check("linear_attn.norm.weight", &[self.linear_value_head_dim])?;
        check("linear_attn.out_proj.weight", &[hidden, v])
    }
    pub fn parse(raw: &Value, layers: usize) -> Result<Self> {
        let mut h: Self = serde_json::from_value(raw.clone())?;
        let heads = h.linear_num_key_heads;
        ensure!(
            heads > 0
                && h.linear_num_value_heads > 0
                && h.linear_num_value_heads.is_multiple_of(heads)
                && h.linear_key_head_dim > 0
                && h.linear_value_head_dim > 0
                && h.linear_conv_kernel_dim > 0,
            "invalid Gated DeltaNet dimensions"
        );
        h.linear = if let Some(values) = raw["layer_types"].as_array() {
            values
                .iter()
                .map(|v| match v.as_str() {
                    Some("linear_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    _ => anyhow::bail!("unsupported Qwen layer type"),
                })
                .collect::<Result<_>>()?
        } else {
            let interval = raw["full_attention_interval"].as_u64().unwrap_or(4) as usize;
            ensure!(interval > 0, "invalid attention interval");
            (1..=layers).map(|i| i % interval != 0).collect()
        };
        ensure!(
            h.linear.len() == layers,
            "layer_types length differs from layer count"
        );
        Ok(h)
    }
}
impl Network {
    pub(crate) fn delta_attention(
        &self,
        h: &Hybrid,
        x: &Tensor,
        layer: usize,
        position: usize,
        cache: Option<&mut Vec<(Tensor, Tensor)>>,
    ) -> Result<Tensor> {
        let p = format!("model.layers.{layer}.linear_attn");
        let project = |name: &str| self.linear(x, &format!("{p}.{name}.weight"));
        let n = x.dim(0)?;
        let (kh, vh, kd, vd) = (
            h.linear_num_key_heads,
            h.linear_num_value_heads,
            h.linear_key_head_dim,
            h.linear_value_head_dim,
        );
        let mixed = project("in_proj_qkv")?;
        let channels = mixed.dim(1)?;
        let history_len = h.linear_conv_kernel_dim - 1;
        let previous = cache.as_ref().and_then(|v| v.get(layer));
        let (history, mut state) = if position == 0 {
            (
                Tensor::zeros((history_len, channels), x.dtype(), x.device())?,
                Tensor::zeros((vh, kd, vd), x.dtype(), x.device())?,
            )
        } else {
            let (history, state) = previous.context("missing DeltaNet cache")?;
            (history.clone(), state.clone())
        };
        let joined = Tensor::cat(&[&history, &mixed], 0)?;
        let weights = self.weight(&format!("{p}.conv1d.weight"))?.squeeze(1)?;
        // Depthwise causal convolution. Per-tap products retain autograd support on CPU and CUDA.
        let mut conv = joined
            .narrow(0, 0, n)?
            .broadcast_mul(&weights.narrow(1, 0, 1)?.t()?)?;
        for tap in 1..=history_len {
            conv = conv.add(
                &joined
                    .narrow(0, tap, n)?
                    .broadcast_mul(&weights.narrow(1, tap, 1)?.t()?)?,
            )?;
        }
        let conv = ops::silu(&conv)?;
        let normalized = |offset| -> Result<Tensor> {
            let t = conv.narrow(1, offset, kh * kd)?.reshape((n, kh, kd))?;
            let norm = (t.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
            Ok(t.broadcast_div(&norm)?
                .unsqueeze(2)?
                .broadcast_as((n, kh, vh / kh, kd))?
                .contiguous()?
                .reshape((n, vh, kd))?)
        };
        let q = (normalized(0)? / (kd as f64).sqrt())?;
        let k = normalized(kh * kd)?;
        let v = conv.narrow(1, 2 * kh * kd, vh * vd)?.reshape((n, vh, vd))?;
        let beta = ops::sigmoid(&project("in_proj_b")?)?;
        let a = project("in_proj_a")?.broadcast_add(&self.weight(&format!("{p}.dt_bias"))?)?;
        let softplus = Tensor::stack(&[a.zeros_like()?, a], 0)?.log_sum_exp(0)?;
        let decay = softplus
            .broadcast_mul(&self.weight(&format!("{p}.A_log"))?.exp()?.neg()?)?
            .exp()?;
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let key = k.get(i)?.unsqueeze(2)?;
            state = state.broadcast_mul(&decay.get(i)?.reshape((vh, 1, 1))?)?;
            let memory = state.broadcast_mul(&key)?.sum(1)?;
            let delta = v
                .get(i)?
                .sub(&memory)?
                .broadcast_mul(&beta.get(i)?.unsqueeze(1)?)?;
            state = state.add(&key.broadcast_mul(&delta.unsqueeze(1)?)?)?;
            y.push(state.broadcast_mul(&q.get(i)?.unsqueeze(2)?)?.sum(1)?);
        }
        if let Some(cache) = cache {
            let entry = (
                joined.narrow(0, n, history_len)?.contiguous()?.detach(),
                state.detach(),
            );
            if position == 0 {
                cache.push(entry)
            } else {
                cache[layer] = entry
            }
        }
        let y = Tensor::stack(&y, 0)?;
        let rms = (y.sqr()?.mean_keepdim(D::Minus1)? + self.cfg.rms_norm_eps)?.sqrt()?;
        let y = y
            .broadcast_div(&rms)?
            .broadcast_mul(&self.weight(&format!("{p}.norm.weight"))?)?
            .reshape((n, vh * vd))?;
        self.linear(
            &y.mul(&ops::silu(&project("in_proj_z")?)?)?,
            &format!("{p}.out_proj.weight"),
        )
    }
}
