# Hearth

Hearth is a local Rust application for chatting with, fine-tuning, and evaluating dense **Llama** and **Qwen3.5** text models. One executable runs the browser interface, HTTP API, and training engine. It uses [Candle](https://github.com/huggingface/candle) to load compatible GGUF or safetensors weights and run the model on your hardware.

## Quick start

Install stable Rust and a C/C++ toolchain. From the repository root, build and serve the included miniature Qwen3.5 model on CPU.

```sh
cargo build --release --locked
target/release/hearth serve tests/fixtures/qwen35-q4.json
```

Open [http://127.0.0.1:3000](http://127.0.0.1:3000). The server listens only on this computer. The demo model was trained on a few short responses. To check that it works, run this in a second terminal and look for `ok` in the assistant's reply.

```sh
curl -sS http://127.0.0.1:3000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-qwen35","messages":[{"role":"user","content":"one"}],"temperature":0,"max_tokens":4}'
```

## Use your own model

Copy [model.example.json](model.example.json) to `model.json`. Set `model` to a GGUF file or a Hugging Face safetensors directory. Specify the matching `tokenizer.json`, chat template, stop token IDs, and context limit. Paths resolve relative to the manifest.

Stop the demo with Ctrl+C, then run `target/release/hearth serve model.json`. Hearth formats the conversation, tokenizes it, and streams generated text back to the browser. Chat history stays in browser storage. You can branch conversations and export reviewed replies as training examples.

## Fine-tune and evaluate

QLoRA trains small adapters while keeping the quantized base weights fixed. The included [run configuration](examples/qwen35-run.json) uses the [sample dataset](examples/examples.jsonl) for four supervised updates.

```sh
target/release/hearth data validate examples/examples.jsonl
target/release/hearth train examples/qwen35-run.json
cat runs/qwen35-sft/selected.json
```

Hearth saves checkpoints and compares them with the base model on held-out examples. A candidate must improve the target skill while keeping regressions in protected skills within the configured limits. Open-ended tasks also require blind human review.

The demo has too few independent examples to qualify a candidate, so **step 0** (the base model) is expected. The `manifest` in `selected.json` points to the selected export relative to the run directory.

To manage runs from the browser, start the server with `HEARTH_JOBS=examples target/release/hearth serve`. The Training panel lets you start, cancel, resume, and review runs.

## Further reading

- [Training guide](TRAINING.md) covers LoRA, QLoRA, full-weight training, domain adaptation, preference tuning, distillation, GRPO, and distributed workers.
- [CLI reference](usage.txt) lists commands for datasets, training, recovery, evaluation, and export.
- [Hardware setup](TRAINING.md#hardware-qualification) covers performance checks. NVIDIA GPU builds require a CUDA toolchain and the Cargo feature `cuda`.
- [Validation report](VALIDATION.md) describes the CPU tests and hardware limitations. Run `cargo test --locked` with Python 3 installed to repeat the test suite.
