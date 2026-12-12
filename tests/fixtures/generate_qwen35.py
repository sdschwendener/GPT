"""Build a small learned Qwen3.5 text checkpoint and independent reference tensors (Transformers 5.3)."""
import json
from pathlib import Path
import torch
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
from safetensors.torch import save_file

root = Path(__file__).parent
folder = root / "qwen35"
torch.manual_seed(29)
torch.set_num_threads(1)
cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
    num_attention_heads=2, num_key_value_heads=1, head_dim=24, linear_conv_kernel_dim=3,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=6,
    max_position_embeddings=64, tie_word_embeddings=True, pad_token_id=0, eos_token_id=3,
    rope_parameters={"rope_type":"default","rope_theta":1000000,"partial_rotary_factor":0.5},
    layer_types=["linear_attention"]*3+["full_attention"])
cfg._attn_implementation = "eager"
model = Qwen3_5ForCausalLM(cfg).float()
# Train a short controlled continuation before saving. Both mixer types receive gradients.
ids = torch.tensor([[4,1,6,5,1,2,3],[4,1,7,5,1,2,3]])
opt = torch.optim.AdamW(model.parameters(), lr=.001)
for _ in range(12):
    opt.zero_grad()
    model(ids,use_cache=False).logits[:,4:-1].flatten(0,1).log_softmax(-1).gather(1,ids[:,5:].reshape(-1,1)).neg().mean().backward()
    opt.step()
model.eval()
model.save_pretrained(folder)
model.zero_grad()
logits = model(ids[:1,:-1],use_cache=False).logits[0]
loss = -logits[4:].log_softmax(-1).gather(1,ids[0,5:,None]).mean()
loss.backward()
values = {"logits":logits.detach(), "loss":loss.detach()}
values.update({"grad."+name:p.grad.contiguous() for name,p in model.named_parameters() if p.grad is not None})
save_file(values,root/"qwen35-reference.safetensors")
(root/"qwen35.json").write_text(json.dumps(dict(name="tiny-qwen35",model="qwen35",tokenizer="tokenizer.json",template="plain",stop_ids=[3],context=64),indent=2)+"\n")
with torch.no_grad():
    prompt=ids[:1,:5]
    print("reference continuation",model.generate(prompt,max_new_tokens=2,do_sample=False,pad_token_id=0)[0,5:].tolist())
print(sum(p.numel() for p in model.parameters()),len(values)-2,loss.item())
