# Hearth

Hearth runs a local chat service and trains text models in Rust with Candle. It serves and trains dense Llama and Qwen3.5 text backbones from safetensors or compatible GGUF files. Training supports LoRA, Q4_0 QLoRA, full-weight updates and synchronous data-parallel workers over SSH. The embedded browser client connects to the Rust service over loopback.

## Run locally

Install stable Rust and a C/C++ toolchain. The following commands exercise the checked-in tiny fixture without downloading model weights. The fixture was built for numerical tests and produces synthetic text.

```sh
cargo build --release --locked
target/release/hearth inspect tests/fixtures/dense-stream.json
target/release/hearth serve tests/fixtures/dense-stream.json
```

Open http://127.0.0.1:3000. For a real checkpoint, copy `model.example.json` and set the model path, matching Hugging Face tokenizer, prompt template, stop token IDs and context limit. All paths resolve relative to their manifest. Use a single Llama or Qwen3.5 GGUF, or a Hugging Face directory with a single safetensors file or an indexed set of shards. Keep the loaded files immutable. The optimized Llama GGUF serving backend caps context at 4,096 tokens or the checkpoint limit, whichever is smaller. Qwen3.5 uses the smaller of the manifest and checkpoint limits.

The `auto` template reads `chat_template.jinja` or the string template in `tokenizer_config.json` beside the tokenizer. It supports text messages, generation prompts and BOS/EOS/pad variables. For each checkpoint, supply `prompt_checks` with reference single- and multi-turn token IDs. The loader also supports explicit `llama3`, `chatml` and `plain` layouts. Set `expected_revision` to the digest printed by `inspect` to pin an artifact.

## Train and review

```sh
target/release/hearth data validate examples/examples.jsonl
target/release/hearth train examples/run.json
cat runs/first-sft/selected.json
```

The example performs four LoRA SFT updates. Its small held-out set keeps the base selected. To load the selected export for this example, serve `runs/first-sft/export-step-0/model.json`. Training runs create separate directories. To resume an existing run, use `hearth resume` with the original JSON file.

Start the local dashboard with `HEARTH_JOBS=examples target/release/hearth serve`. The Jobs dialog can start, cancel, resume and review runs from that directory. The chat UI keeps conversations in browser storage for its origin, supports edit and regenerate as branches, labels responses with model revisions, and exports a demonstration or preference when the user explicitly reviews it.

See the [training guide](TRAINING.md) for all objectives and the promotion rule. The [validation report](VALIDATION.md) gives numerical parity, recovery results and measured performance. The [development specification](DEVELOPMENT-SPEC.md) records the original design and baseline.

## Try the small Qwen3.5 checkpoint

For opt-in CPU inference with packed Q4_0 feed-forward matrices, run `HEARTH_QWEN_Q4=1 target/release/hearth serve tests/fixtures/qwen35-q4.json`. The remaining Qwen weights use F32. Quantized arithmetic can change the output.

```sh
target/release/hearth serve tests/fixtures/qwen35-q4.json
```

The checked-in model has three recurrent layers and one full-attention layer. It was trained locally on a controlled continuation. To train it with QLoRA and a second local worker, run `target/release/hearth train examples/qwen35-run.json`. To distribute updates across hosts, configure a worker SSH alias and its run manifest. [Distributed training instructions](TRAINING.md#distributed-training)

## Serving API

| Endpoint | Behavior |
|---|---|
| `GET /health` | HTTP 200 when the model is ready, 503 when the service has no model. |
| `GET /api/model` | Model name, revision, effective context, storage types, device and file hashes. |
| `POST /api/chat` | NDJSON streaming. Send `delta:true` for text increments. Legacy clients receive cumulative `text` records. The final record contains the finish reason, generated token count and timing. |
| `GET /v1/models` | Local model IDs for compatible text-chat clients. |
| `POST /v1/chat/completions` | Text messages, model ID, temperature, seed and maximum generated tokens. Set `stream:true` for SSE, or read a single JSON completion with usage. |

```sh
curl -N http://127.0.0.1:3000/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"temperature":0,"seed":42,"max_tokens":32,"delta":true}'
```

One generation has exclusive use of the loaded model. Busy requests receive 429. An overlong prompt receives 400 before streaming begins. The server caps generation to the remaining context. A disconnect releases the generation slot. Use `HEARTH_PORT` to choose the port. To change the model, restart with another manifest.

## Build and verify

```sh
cargo test --locked
cargo clippy --all-targets --locked -- -D warnings
```

The workflow tests use Python 3 with its standard library. Model inference, backpropagation, optimization, sampling and export execute in Rust. For CUDA, build with `cargo build --release --locked --features cuda` on a compatible CUDA development machine. Select the serving device with `HEARTH_DEVICE=cuda:0` and the training placement in the run manifest.
