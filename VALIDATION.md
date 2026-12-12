# Validation results

Hearth completed a CPU training run, resumed from a partially written checkpoint, exported an adapter and served the selected model. The results below apply to the checked-in fixtures. Model-quality and hardware qualification remain open for a production checkpoint.

## Qwen3.5 text and distributed training

The checkpoint for this qualification was trained locally for 12 AdamW updates with Transformers 5.3.0. It has **36,466 parameters** across three Gated DeltaNet layers and one gated full-attention layer. Its attention head width is 24, hidden width is 32, recurrent key/value head counts are 2/4, and rotary embeddings cover half of each full-attention head. These dimensions exercise the cases where a Llama-only implementation can produce plausible, incorrect outputs. Given the fixture prompt “one,” the independent reference and the Rust HTTP server both emitted “ok” followed by EOS.

| Experiment | Result on CPU |
|---|---|
| Independent dense forward and backward | Maximum absolute logit error was 5.96e-8. All 55 trainable tensors received gradients. Maximum absolute gradient error was 1.87e-7. Block recomputation and cached prefill-plus-decode passed their comparisons. |
| GGUF layout conversion | The upstream llama.cpp converter emitted packed QKV/gate and beta/alpha tensors. Hearth's F32 GGUF logits matched Transformers within 5.96e-8. Mixed Q4_0 GGUF logits matched an independently dequantized Transformers model within 1.20e-7. |
| Objectives and export | SFT, DAPT, DPO, soft-target distillation and async GRPO all produced nonzero updates on Qwen. Full-weight recomputation, LoRA, QLoRA, and CPU BF16 operand emulation completed. Actual Hugging Face PEFT and merged standalone outputs agreed within 6.71e-8 in the F32/BF16 export tests. A conditional-generation wrapper with vision tensors produced a text-only export and a compatible adapter, agreeing within 5.97e-8. |
| Distributed updates | Two processes over an authenticated OpenSSH loopback connection produced byte-identical SFT parameters and AdamW moments to one process for the same global batch. The integration suite killed a local replica after the first committed step. The coordinator failed the incomplete update and resume matched the uninterrupted eight-step run. Async GRPO also reproduced its distributed final checkpoint after resume. |
| QLoRA memory and recovery | The four-step, two-process example stored 57,864 bytes of base tensors per replica, compared with 145,864 bytes in F32. It trained 896 adapter parameters. Example loss went from 1.70638 to 1.69567. A release run restored step 2 and published step 3 in 22 ms with identical final hashes. Memory figures describe stored base weights only. |

### Architecture findings and fixes

- Transformers can serialize standalone Qwen text weights using conditional-wrapper names. The importer normalizes both conventions, validates every expected shape, and exports adapters using the namespace of the original model.
- Qwen's full-attention head width can differ from hidden size divided by head count. The decoder now honors the configured width, splits each query head from its gate, applies Q/K normalization and rotates only the configured channels. Each recurrent layer maintains separate convolution history and delta state.
- GGUF and Hugging Face store recurrent value channels in different orders. The importer reverses the GGUF value-head permutation, decodes the stored negative decay parameter, and accounts for Qwen's offset normalization weights. The GGUF comparison uses multiple key heads and multiple values per key to detect incorrect ordering.
- A quantized training base and a BF16 learner can differ from the original base and from the merged serving policy. Final evaluation and blind review now compare the materialized serving export with the base. Changing an adapter's scaling metadata causes the offline merger to reject it.
- Candle CPU GEMM rejected BF16 operands. CPU mode now rounds the operands and product to BF16 around an F32 multiply. CUDA uses the native BF16 path. The CPU result validates the emulation.
- A worker failure can yield a partial gradient set. The coordinator commits only after all rank responses for the same step have arrived. The worker handshake checks build, model, teacher and training settings before the first update.

The locked release build, formatting check and Clippy with warnings denied passed. All eight Rust tests passed, including the executable workflow suite. The workflow suite also passed separately against the release binary. Chromium exercised a live Q4_0 Qwen server, streaming, chat branches, history, the jobs dialog and blind review.

Run the offline tests or reproduce the two-process qualification from the project root.

```sh
cargo test --locked
cargo build --release --locked
RAYON_NUM_THREADS=2 python3 tools/qualify.py target/release/hearth \
  tests/fixtures/qwen35-q4.json --run examples/qwen35-run.json --tokens 4 --recovery
```

The optional Linux command `python3 tests/ssh_workflow.py target/release/hearth` starts a temporary loopback OpenSSH server and verifies the distributed result against serial training. It requires the local OpenSSH client, server and key generator.

The checked-in reference tensors run offline. Regeneration uses [the Transformers fixture generator](tests/fixtures/generate_qwen35.py) and [the GGUF conversion script](tests/fixtures/generate_qwen35_gguf.py). The GGUF fixture uses [llama.cpp at 279ba5e](https://github.com/ggml-org/llama.cpp/tree/279ba5e94eafd82b0ef120dcfae8ba09af4ddc12).

Downloads of the publisher's 0.8B config returned HTTP 403 from both Hugging Face and ModelScope. Tests used the learned miniature checkpoint. Physical multi-node bandwidth, CUDA/BF16 kernel parity, peak VRAM at 192 GB or 4 TB, and general-purpose language quality remain unmeasured.

## Earlier Llama baseline

| Check | Observed result |
|---|---|
| Rust build and test | Locked release build, formatting check and Clippy with warnings denied passed. Seven Rust tests passed. One of these invokes the executable workflow suite with real worker and HTTP processes. |
| Numerical parity | The native dense forward and cached token-by-token forward matched independently generated Transformers reference logits within 0.00003. Recomputed block gradients matched the ordinary backward pass for all registered full-weight parameters within 0.00005. |
| Independent serving comparison | A separately generated two-layer, five-shard GQA Llama matched Transformers on both six-token greedy continuations. Real Q4_0 GGUF and dense safetensors also passed streaming and EOS checks. |
| Adapter export | Hugging Face PEFT loaded the Rust-generated adapter. On two prompts the maximum absolute logit difference between PEFT and the Rust-merged export loaded by Transformers was 0.00000039. The largest logit change from the base was 0.114. |
| Recovery | SFT and one-step-lag async GRPO reproduced final checkpoint hashes after resume. A separate full-weight worker was stopped inside a staging directory and killed. Resume recovered byte-identical parameters and Adam moments. Appending one byte to a published state shard caused recovery to fail integrity validation. |
| Serving and browser | Oversize prompts returned 400, unloaded service returned 503 and concurrent requests produced 429. Disconnect released capacity. A three-byte UTF-8 character reassembled exactly, including the decoder's replacement behavior at a truncated byte sequence. Chromium exercised streaming chat, branching, history reload, training job listing and blind review. |
| Selection | Regression tests blocked a math gain paired with a writing regression and rejected too few sources. A controlled positive candidate paused for both validation and test review, passed using synthetic votes, exported and answered a live chat request. |
| Dataset | The 96-prompt starter suite passed the validator. With the randomly initialized eight-token fixture, all four exact-match domain scores were 0 on the held-out test, as expected. Writing and conversation use reference likelihood and require human judgements for promotion. |

## Controlled objective comparison

Release build on an AMD EPYC 9V74 host, four-CPU cgroup quota, two Rayon threads. The one-layer GQA Llama has 6,752 base parameters and 224 trainable LoRA parameters. Each run used seed 42, 12 steps, rank 2 and one common held-out suite. The paired dataset intentionally makes “ok” the correct one-token answer in both domains. DAPT receives raw documents for its training split. The soft teacher is the exported SFT candidate. Wall time and sampled peak process RSS are medians over five complete fresh runs per objective.

| Method | First → last objective value | Counted tokens | Wall ms | Host RSS MiB | Target exact-match gain on validation |
|---|---:|---:|---:|---:|---:|
| SFT | 1.8394 → 1.0711 | 96 | 23.9 | 11.5 | +1.00 |
| DAPT | 2.1272 → 1.4565 | 60 | 25.8 | 11.6 | 0.00 |
| DPO | 0.6931 → 0.5348 | 96 | 30.2 | 11.6 | 0.00 |
| Soft distillation | 0.2481 → 0.0303 | 96 | 25.8 | 11.5 | 0.00 |
| Synchronous GRPO | 0.0000 → 0.0131 | 192 | 81.0 | 11.6 | +1.00 |
| Asynchronous GRPO | 0.0000 → −0.0273 | 192 | 80.1 | 12.2 | +1.00 |

SFT and both GRPO variants learned this controlled output. DPO improved the chosen/rejected margin and soft distillation lowered teacher/student KL. Neither changed the greedy exact-match result here. The GRPO scalar changes with each sampled group. Its evaluation score and reward distribution are the interpretable quality measurements. Supervised token counts cover the primary input sequence once, and GRPO counts sampled completion tokens. Extra reference, rejected-completion, teacher and backward passes add compute beyond these counts.

The async actor matched synchronous held-out quality. Its 0.9 ms wall-time difference on this pilot is too small to establish a reliable speedup, and its sampled host memory was higher. Synchronous GRPO remains the default. These small runs include initialization, hashing, validation, checkpointing and export, so they cannot predict the training time for a billion-parameter model.

## Performance and qualification

- On a 48-token response, delta streaming transmitted 147 UTF-8 bytes of answer text. The legacy cumulative mode transmitted 3,688 answer-text bytes for the same response. These counts exclude JSON framing.
- One warm-up followed by five local 16-token requests gave median server time to first token of 0.161 ms and median decode rate of 13,466 tokens/s on the tiny model. A separate four-step example resumed from step 2, published step 3 after 7.6 ms and reproduced the final state hash.
- The implementation caches decoding state, projects the vocabulary only for supervised positions, accumulates GRPO gradients one completion at a time, and can recompute block activations. Supervised jobs can space checkpoints apart. Read-only restores skip materializing optimizer moments.
- This host exposed no CUDA device. GPU memory, BF16 parity, multi-device recovery and throughput require measurement on each intended topology. A public instruction-checkpoint download returned HTTP 403 in this environment. The independent reference comparisons therefore used generated weights. Benchmark parity with larger models and broad improvements in chat quality remain unmeasured.

Reproduce the CPU checks from the project root.

```sh
cargo test --locked
cargo build --release --locked
RAYON_NUM_THREADS=2 python3 tools/compare_objectives.py target/release/hearth
RAYON_NUM_THREADS=2 python3 tools/qualify.py target/release/hearth \
  tests/fixtures/dense-stream.json --run examples/run.json --tokens 16 --recovery
target/release/hearth data validate examples/general-suite.jsonl
```

The fixture generator records the independent Transformers reference. The production code and offline regression tests run without Python ML dependencies. See the [training guide](TRAINING.md) for the operating procedure.
