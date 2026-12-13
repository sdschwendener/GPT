# Training in Hearth

The Rust worker accepts dense Llama and Qwen3.5 text backbones from Hugging Face safetensors and supported GGUF files. Use an immutable base, its matching tokenizer, and a new output directory per experiment. A Qwen3.5 conditional-generation checkpoint can supply the language backbone. Merged exports from that layout are standalone text models. Vision, MoE and auxiliary draft heads are outside the supported text workload.

Qwen3.5 reads its per-layer attention types, explicit attention head width, rotary fraction, GQA grouping, convolution width and recurrent state dimensions. It supports ordinary text positions and default-frequency partial RoPE. GGUF import recognizes separate and packed DeltaNet input projections. Qwen GGUF serving expands weights to F32 by default. For CPU serving, `HEARTH_QWEN_Q4=1` keeps Q4_0 feed-forward matrices packed and uses Candle's quantized multiplication. Other matrices still expand. This option can change logits. The direct GGUF training reader supports dense Llama with full default rotary and dense Qwen3.5 with default rotary. Unsupported scaling raises an import error.

## Prepare a dataset

Use JSON Lines with one record per example. Give each record an `id`, capability `domain`, `source` family and `split`. Group variants of the same task, conversation or document under the same source. Additional metadata, including the teacher or chat revision, survives splitting. Use `hearth data split INPUT.jsonl NEW.jsonl` to assign whole families deterministically to the 80/10/10 train/validation/test buckets. Actual proportions depend on the number of families. Use `hearth data validate FILE.jsonl` to check duplicate IDs, duplicate normalized prompts or documents, split leakage and payload structure.

| Objective | Required training payload | Loss or reward |
|---|---|---|
| `sft` | Prompt `messages` ending in a user turn and reviewed assistant `answer` | Next-token cross entropy on the answer and terminal token. Chat templates must preserve the prompt token prefix when rendering a complete turn. The first configured stop ID is the fallback when the template supplies none. |
| `dapt` | A nonempty `document` per record | Causal language modeling within the document. Each example has its own attention boundary. |
| `dpo` | Prompt, preferred `answer` and distinct `rejected` completion | Pairwise preference loss against the frozen base. |
| `distill` | Prompt and completion providing the scoring positions, plus `teacher` in the run file | Temperature-scaled KL over the full vocabulary. Teacher and student must share tokenizer contents and vocabulary size. |
| `grpo` | Prompt and independently trusted `answer` | Group-relative clipped policy loss with a frozen reference KL. The verifier defaults to trimmed exact match. |

For multiple correct responses, add `"alternate_answers": ["four", "4.0"]` alongside `"answer": "4"`. GRPO, exact-match evaluation and sequence distillation accept any listed answer after trimming whitespace. Distillation keeps the teacher's accepted wording as the SFT target. Include only independently verified alternatives.

Set `"verifier": "integer"` for signed 128-bit integer equality, or `"verifier": "final_line"` with a label like `"answer": "Final: 4"` to permit an explanation followed by one marked final line. Only the answer after `Final:` is checked. Review explanations before training on them. Use the same verifier for each held-out group in both splits.

For sequence distillation, run `hearth distill-data TEACHER.json INPUT.jsonl NEW.jsonl`. The dense teacher samples up to four continuations for each verified training prompt. Accepted outputs carry the teacher digest and sampling settings. Held-out rows pass through. The command fails when no training examples pass. Train the resulting file with SFT. Sequence distillation and soft-target distillation have different contracts.

A [96-prompt starter suite](examples/general-suite.jsonl) covers arithmetic, reading, instruction following, strict output formats, writing and conversational help. It contains eight validation and eight test scenarios per domain. For an arithmetic experiment, set `"target_domain": "arithmetic"` and `"suite": "general-suite.jsonl"` in a run manifest next to the suite. With a separate suite, the dataset file contains only training rows and the suite contains only held-out rows. The loader checks duplicates and source leakage across both files. Keep these prompts out of teacher generation and training. For specialized work, add independently sourced cases for the actual target and keep applicable general domains protected.

The trainer cycles evenly across training domains. Small domains repeat when a larger domain has more examples. Include general-domain rehearsal examples alongside the target skill. In GRPO, set `reference:true` on demonstration rows to use them as supervised rehearsal alongside mixed-reward updates. For evaluation, the same flag marks open-ended conversations for reference likelihood and blind comparison. A raw document uses reference likelihood directly. Other held-out prompts use greedy exact match.

## Configure and launch a run

Start from [the runnable example](examples/run.json). Paths in the JSON resolve relative to that file. `hearth train RUN.json` creates a fresh directory, and `hearth resume RUN.json` uses the latest published checkpoint. The worker checks hashes for the base, teacher, dataset, implementation and dependencies, and requires the same resolved run configuration on resume.

| Run fields | Defaults and behavior |
|---|---|
| `model`, `dataset`, `output` | Model manifest, JSONL and run directory. Optional `suite` identifies a separate held-out JSONL. |
| `objective`, `mode`, `rank` | SFT, LoRA, rank 8. LoRA trains Q and V projections, plus the combined QKV projection in recurrent Qwen layers, with alpha equal to rank. Use `full` for all text parameters or `qlora` for a packed Q4_0 base with trainable F32 adapters. |
| `steps`, `seed`, `lr`, `warmup_steps` | 10 optimizer opportunities, seed 42, learning rate 0.0001. Optional linear warmup reaches `lr` at the specified optimizer update, then holds steady. Defaults to zero warmup. Uniform GRPO groups skip updates and warmup progress. Zero updates fail the run before selection. |
| `accumulation`, `clip_norm`, `weight_decay` | 1 example per update, global norm limit 1, AdamW decay 0.01. GRPO consumes one group per opportunity. |
| `temperature`, `teacher` | Temperature 1. A dense teacher manifest is required for soft-target distillation. |
| `group`, `beta`, `ratio_clip`, `rehearsal_weight` | GRPO group size 4, reference penalty 0.1, ratio clip 0.2 and rehearsal coefficient 0.1. DPO also uses beta. |
| `asynchronous` | False. When enabled for GRPO, one actor samples from a frozen snapshot concurrently with the learner. The queue holds one group and accepts at most one update of policy lag. |
| `max_tokens`, `eval_every`, `checkpoint_every` | Generate up to 32 tokens, validate every 10 steps and checkpoint every step. Increasing `checkpoint_every` reduces disk use for all objectives. Validation and final steps always save. Async GRPO stores the pending rollout and its checksum at each intermediate checkpoint. Recovery repeats work since the last checkpoint. |
| `target_domain`, `protected_margin` | Default target `target` and tolerated protected regression 0.02 in each metric's native units. Predeclare these before comparing models. |
| `protected_domains` | Optional list, such as `["writing", "conversation"]`. Each must appear in both held-out splits and differ from the target. All supplied non-target domains remain protected. Documents and open-ended conversations count separately. |
| `min_sources` | Minimum independent sources per numerical metric or blind review domain. Defaults to 8 and can be raised. A verified group where both models miss every answer cannot qualify a candidate. |
| `device`, `devices`, `precision` | CPU and F32 by default. A nonempty list such as `["cuda:0","cuda:1"]` places contiguous blocks on those devices. Embeddings and head use the first device. BF16 applies to base projection multiplies. Master parameters, gradients and AdamW moments use F32. |
| `activation_checkpointing` | False. SFT and DAPT can recompute each transformer block during backward to trade compute for activation memory. |

The server and training worker are separate processes. The dashboard runs one training job at a time and requires disjoint CUDA placement if chat has a GPU model loaded. A CLI worker can be cancelled by creating the file `cancel` in its run directory. It stops at an update boundary.

## Quantized adapters

`mode: "qlora"` stores block-aligned matrix weights in Q4_0. Norms, convolution kernels and matrices with unaligned input widths use F32. Forward projection dequantizes the necessary operand so gradients can flow through the inputs to earlier adapters. SFT and DAPT can also use block recomputation. The byte count in `placement.json` measures stored base tensors. Activations, transient dequantized matrices, optimizer state and the exported checkpoint require additional memory.

Use `merge-adapter` for a QLoRA adapter to reproduce the quantized base before merging. The export itself is portable F32 safetensors. Promotion compares against the original base, and final tests run against the materialized serving export. For QLoRA and BF16 runs the coordinator evaluates the original F32 reference on the host CPU. Provision host RAM for that reference and for final evaluation.

## Distributed training

The coordinator trains one replica and owns AdamW, checkpoint publication, evaluation and promotion. Each worker loads its local copy of the base once. The coordinator sends current trainable parameters, splits the global accumulation batch across ranks, receives gradients, and performs one global clip and optimizer update. For GRPO it computes advantages across the entire group before reducing per-completion gradients. Actor sampling and supervised rehearsal stay on the coordinator. Every rank needs to fit its replica across its own devices.

The [two-process example](examples/qwen35-run.json) runs entirely on CPU. An empty worker object starts a local subprocess using the coordinator specification. To run the second replica on another machine, set this field in the coordinator run JSON.

```json
"workers": [
  {
    "host": "training-node-b",
    "binary": "/opt/hearth/hearth",
    "run": "/srv/hearth/node-b.json",
    "timeout_seconds": 1800
  }
]
```

Use a configured SSH host alias with working noninteractive authentication and a known host key. Install the same Hearth version on every host. The worker manifest supplies its own model and optional teacher paths, `device` or `devices`, and matching objective, mode, rank, seed, precision and batch settings. The worker receives its assigned examples over the channel. It needs no shared filesystem or local copy of the dataset. The coordinator checks the model and teacher digests and training settings on connection. Each supervised accumulation batch or GRPO group must contain at least one item per participating rank.

Run `hearth train RUN.json` on the coordinator. It launches the SSH workers, transfers one F32 tensor at a time and reduces results in rank order. If a worker exits, times out or returns an incompatible handshake, the coordinator fails the pending operation. `hearth resume RUN.json` starts new workers and continues from the latest committed optimizer state. Network traffic scales with the number of trainable parameters, which makes LoRA substantially cheaper to exchange than full weights. Cross-host replication increases batch capacity. Single-model parameter placement spans devices within one host.

## Select, review and export

Before training, `placement.json` reports available disk space and estimated remaining checkpoint bytes. The worker stops if the estimated FP32 weights and Adam moments exceed free space. Allow extra space for exports, headers and logs. Resume checks saved validation results, exports and reviews against checkpoint metadata. Run identity includes the trainer source, so use the original build for earlier runs.

1. Define one target and the protected capabilities that matter to the deployment. For a general chat assistant, include independent source families for reading, instruction following, structured output, writing and conversation. Supply the same domain and metric pairs in validation and test. The target uses one metric.
2. The worker compares each candidate checkpoint against the original base on the validation split. It computes paired differences within each source family, then bootstraps 2,000 resamples of those families. Automatic selection requires a positive lower 95% one-sided bound on target gain and a lower bound of at least minus the declared margin on each protected metric. At least eight independent sources are required for each measurement, plus at least one protected domain. Eight is an implementation floor. Dataset size still needs calibration to the deployment's acceptable regressions.
3. The worker chooses the eligible checkpoint with the greatest mean validation target gain. For open-ended conversations it pauses at `awaiting_review`. Use Jobs to compare the randomly ordered answers. The CLI alternative is to open the indicated `review.json`, write `ratings.json` in the same directory and resume. Ratings take the form `{"review_id":"…","ratings":[{"id":"example-id","winner":"A"}]}` with exactly one A, B or tie per pair. Keep the operator's `key.json` separate from the reviewer.
4. The worker tests that one candidate on the held-out source families and applies the same numerical and blinded prose gates. A failed gate or insufficient evidence keeps the base selected. Supplying a narrow suite limits which regressions the system can detect. Real human votes and representative data are necessary for a model-quality claim.
5. Read `selected.json` for the selected step, revision and relative serving manifest. Start Hearth with that manifest. Keep the previous serving manifest for rollback. `hearth export RUN.json STEP NEW_DIR` separately exports any committed checkpoint for investigation.

Each run stores `identity.json`, status, per-checkpoint weights, optimizer state, hashes, timings, validation reports, test comparisons and sample-level records. GRPO additionally saves completion token IDs, per-token behavior log probabilities, prompt IDs, rewards, verifier, sampling seed and behavior step. The record includes `policy_sha256` when that step was checkpointed. Keep `checkpoint_every` at 1 to retain every behavior policy. Staging directories are ignored during resume.

Exports contain a loadable merged safetensors model with its tokenizer, model configuration and pinned manifest. Trained LoRA and QLoRA checkpoint exports also contain `adapter/adapter_model.safetensors`, `adapter_config.json` and a base digest. Use `hearth merge-adapter BASE.json ADAPTER_DIR NEW_DIR` to reapply the adapter. Standalone `eval`, `blind` and `grade` commands are listed by `hearth --help`.

## Hardware qualification

```sh
RAYON_NUM_THREADS=2 python3 tools/qualify.py target/release/hearth \
  tests/fixtures/dense-stream.json --run examples/run.json --tokens 16
```

The tool warms up the service, times repeated generations, runs training in a disposable directory and reports checkpoint, validation and end-to-end timings. Add `--recovery` to stage a committed prefix, time restoration to the next published step and compare the final state hashes with uninterrupted training. On NVIDIA hosts it records the topology and samples per-device memory totals. Run on otherwise idle GPUs and capture the JSON together with the exact split and run manifest. Device totals include other processes, and sampling can miss brief peaks.

CPU F32, CPU BF16 operand emulation, a two-process recovery test and two-rank SSH transport on loopback have measured results. Native GPU BF16, multi-GPU bandwidth, and physical 192 GB and 4 TB configurations still need hardware qualification. See the [validation report](VALIDATION.md).
