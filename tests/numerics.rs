use anyhow::Result;
use candle_core::{Device, Tensor};
use hearth::{
    artifact::{read_json, Artifact},
    network::Network,
};
use serde_json::Value;
use std::{collections::HashMap, path::Path};

fn pair() -> Result<(Artifact, Network)> {
    let a = Artifact::open(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dense.json"
    )))?;
    let n = Network::load(&a, &Device::Cpu, "full", 2, 42)?;
    Ok((a, n))
}
#[test]
fn independent_reference_and_incremental_decoding() -> Result<()> {
    let (_, n) = pair()?;
    let golden: Value = read_json(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/reference.json"
    )))?;
    let ids: Vec<u32> = serde_json::from_value(golden["input"].clone())?;
    let expected: Vec<Vec<f32>> = serde_json::from_value(golden["logits"].clone())?;
    let logits = n.logits(&ids, 0)?.to_vec2::<f32>()?;
    let mut kv = vec![];
    for (i, id) in ids.iter().enumerate() {
        let cached = n.forward(&[*id], 0, i, Some(&mut kv))?.to_vec2::<f32>()?;
        for j in 0..expected[i].len() {
            assert!((expected[i][j] - logits[i][j]).abs() < 3e-5);
            assert!((logits[i][j] - cached[0][j]).abs() < 3e-5);
        }
    }
    Ok(())
}
#[test]
fn recomputed_gradients_match_full_graph() -> Result<()> {
    let (_, net) = pair()?;
    let p = [4, 1, 7, 5, 1];
    let answer = [2, 3];
    let loss = net.selected(&p, &answer)?.1.mean_all()?.neg()?;
    let mut ordinary = HashMap::new();
    net.accumulate(&loss, &mut ordinary, None)?;
    let mut check = HashMap::new();
    let value = net.checkpointed_nll(&p, &answer, 1, &mut check)?;
    assert!((value - loss.to_scalar::<f32>()?).abs() < 1e-6);
    assert_eq!(ordinary.len(), net.vars.len());
    for (k, g) in ordinary {
        let diff = g.sub(&check[&k])?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 5e-5, "{k} gradient error {diff}");
    }
    Ok(())
}
#[test]
fn masked_targets_use_only_completion_positions() -> Result<()> {
    let (_, net) = pair()?;
    let ids = [4u32, 1, 5, 1, 2, 6, 7];
    let all = net.logits(&ids, 0)?;
    let (_, scores) = net.selected(&ids[..4], &[2, 6, 7, 3])?;
    let labels = Tensor::new(&[2u32, 6, 7, 3], &Device::Cpu)?.unsqueeze(1)?;
    let gold = candle_nn::ops::log_softmax(&all.narrow(0, 3, 4)?, 1)?
        .gather(&labels, 1)?
        .squeeze(1)?;
    assert!(scores.sub(&gold)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-6);
    Ok(())
}

#[test]
fn qwen_hybrid_reference_gradients_and_cache() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let a = Artifact::open(&root.join("qwen35.json"))?;
    let n = Network::load(&a, &Device::Cpu, "full", 2, 42)?;
    let reference =
        candle_core::safetensors::load(root.join("qwen35-reference.safetensors"), &Device::Cpu)?;
    let input = [4, 1, 6, 5, 1, 2];
    let maxerr = |a: &Tensor, b: &Tensor| a.sub(b)?.abs()?.max_all()?.to_scalar::<f32>();
    let logits = n.logits(&input, 0)?;
    let gg = Artifact::open(&root.join("qwen35-gguf.json"))?;
    let gg_net = Network::load(&gg, &Device::Cpu, "frozen", 0, 0)?;
    let gg_diff = maxerr(&gg_net.logits(&input, 0)?, &reference["logits"])?;
    assert!(
        gg_diff < 4e-5,
        "GGUF converted with llama.cpp differs by {gg_diff}"
    );
    let quant = Artifact::open(&root.join("qwen35-q4.json"))?;
    assert!(quant.storage_types.contains("Q4_0"));
    let packed = Network::load(&quant, &Device::Cpu, "packed", 0, 0)?;
    let quant = Network::load(&quant, &Device::Cpu, "frozen", 0, 0)?;
    let bytes = |n: &Network| n.base.values().map(|t| t.bytes()).sum::<usize>();
    assert!(bytes(&packed) < bytes(&quant));
    let expected =
        candle_core::safetensors::load(root.join("qwen35-q4-reference.safetensors"), &Device::Cpu)?;
    let quant_err = maxerr(&quant.logits(&input, 0)?, &expected["logits"])?;
    let packed_err = maxerr(&packed.logits(&input, 0)?, &expected["logits"])?;
    println!(
        "Packed CPU Q4_0 max error {packed_err:e}, bytes {} vs {}",
        bytes(&packed),
        bytes(&quant)
    );
    assert!(packed_err < 0.01);
    assert!(quant_err < 4e-5, "Q4_0 GGUF logit error {quant_err}");
    println!("Qwen GGUF reference errors: F32 {gg_diff:e}, mixed Q4_0 {quant_err:e}");
    let err = maxerr(&logits, &reference["logits"])?;
    assert!(err < 3e-5, "Qwen logits {err}");
    let mut cache = vec![];
    let first = n.forward(&input[..3], 0, 0, Some(&mut cache))?;
    assert!(maxerr(&first, &logits.narrow(0, 0, 3)?)? < 3e-5);
    for (i, &id) in input.iter().enumerate().skip(3) {
        let next = n.forward(&[id], 0, i, Some(&mut cache))?;
        assert!(maxerr(&next, &logits.narrow(0, i, 1)?)? < 3e-5);
    }
    let (_, scores) = n.selected(&input[..5], &[2, 3])?;
    let loss = scores.mean_all()?.neg()?;
    let mut grads = HashMap::new();
    n.accumulate(&loss, &mut grads, None)?;
    let mut recomputed = HashMap::new();
    n.checkpointed_nll(&input[..5], &[2, 3], 1, &mut recomputed)?;
    assert_eq!(grads.len(), n.vars.len());
    let mut worst = 0f32;
    for (k, g) in grads {
        let e = maxerr(&g, &reference[&format!("grad.{k}")])?;
        assert!(e < 2e-4, "{k}: error {e}");
        assert!(
            maxerr(&g, &recomputed[&k])? < 2e-4,
            "{k}: rematerialization discrepancy"
        );
        worst = worst.max(e);
    }
    println!("Qwen3.5 max logit error {err:e}, max gradient error {worst:e}");
    Ok(())
}
