"""Run with llama.cpp 279ba5e94eaf and its gguf-py on PYTHONPATH, after generate_qwen35.py."""
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from conversion.qwen import Qwen3_5TextModel
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM

root = Path(__file__).parent
source = root / "qwen35"
floating = root / "qwen35.gguf"
Qwen3_5TextModel.no_mtp = True  # The fixture has four decoder blocks and no draft head.
conversion = Qwen3_5TextModel(source, gguf.LlamaFileType.ALL_F32, floating, eager=True)
conversion.set_vocab = lambda: None  # Hearth loads the fixture's external tokenizer.
conversion.write()

# Quantize only block-aligned MLP matrices. Keep the converter's original tensor layouts
# and metadata, including the merged DeltaNet input projections and reordered value heads.
quant = gguf.GGMLQuantizationType.Q4_0
reader = gguf.GGUFReader(floating)
writer = gguf.GGUFWriter(root/"qwen35-q4.gguf", "qwen35")
for name, field in reader.fields.items():
    if name.startswith("GGUF.") or name in {"general.architecture", "general.file_type"}:
        continue
    writer.add_key_value(name, field.contents(), field.types[0], field.types[-1] if len(field.types)>1 else None)
model = Qwen3_5ForCausalLM.from_pretrained(source).eval()
for tensor in reader.tensors:
    array = np.array(tensor.data, copy=True)
    fields = tensor.name.split(".")
    if len(fields)==4 and fields[2] in {"ffn_gate","ffn_up"}:
        payload = gguf.quantize(array, quant)
        writer.add_tensor(tensor.name,payload,raw_dtype=quant)
        name = "gate_proj" if fields[2]=="ffn_gate" else "up_proj"
        with torch.no_grad():
            getattr(model.model.layers[int(fields[1])].mlp,name).weight.copy_(torch.from_numpy(gguf.dequantize(payload,quant)))
    else:
        writer.add_tensor(tensor.name,array)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
torch.set_num_threads(1)
with torch.no_grad():
    logits = model(torch.tensor([[4,1,6,5,1,2]]),use_cache=False).logits[0]
save_file({"logits":logits.contiguous()},root/"qwen35-q4-reference.safetensors")
manifest = json.loads((root/"qwen35.json").read_text())
for label,weights in [("qwen35-gguf","qwen35.gguf"),("qwen35-q4","qwen35-q4.gguf")]:
    (root/(label+".json")).write_text(json.dumps(dict(manifest,model=weights),indent=2)+"\n")
