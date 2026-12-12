"""Regenerate the tiny offline test fixtures with numpy, gguf, tokenizers, safetensors."""
import json
from pathlib import Path
import numpy as np
import gguf
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

root = Path(__file__).parent
rng = np.random.default_rng(410)
tokens = ["UNK",":","ok","end","user","assistant","one","two"]
tok = Tokenizer(models.WordLevel(dict(zip(tokens, range(8))), unk_token="UNK"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.save(str(root/"tokenizer.json"))
folder = root/"dense"
folder.mkdir(exist_ok=True)
config = dict(model_type="llama", hidden_size=32, intermediate_size=32, vocab_size=8,
              num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
              rms_norm_eps=1e-5, max_position_embeddings=64)
(folder/"config.json").write_text(json.dumps(config))
w = gguf.GGUFWriter(root/"tiny.gguf","llama")
for f,v in dict(context_length=64,embedding_length=32,block_count=1,head_count=2,
                head_count_kv=1,rope_dimension_count=16,layer_norm_rms_eps=1e-5,feed_forward_length=32).items():
    getattr(w,"add_"+f)(v)
weights = {}
def add(name, ggname, shape):
    matrix = len(shape)==2
    a = rng.normal(0,.12,shape).astype("f") if matrix else np.ones(shape,"f")
    weights[name+".weight"]=a
    if matrix:
        # GGUF uses adjacent rotary pairs. HF stores the two rotary halves contiguously.
        if ggname.endswith(("attn_q","attn_k")):
            a=a.reshape(-1,2,8,32).swapaxes(1,2).reshape(shape)
        dtype=gguf.GGMLQuantizationType.Q4_0
        w.add_tensor(ggname+".weight",gguf.quantize(a,dtype),raw_dtype=dtype)
    else:
        w.add_tensor(ggname+".weight",a)
add("model.embed_tokens","token_embd",(8,32))
add("lm_head","output",(8,32))
add("model.norm","output_norm",(32,))
for name,g,shape in [
    ("input_layernorm","attn_norm",(32,)),("post_attention_layernorm","ffn_norm",(32,)),
    ("self_attn.q_proj","attn_q",(32,32)),("self_attn.k_proj","attn_k",(16,32)),
    ("self_attn.v_proj","attn_v",(16,32)),("self_attn.o_proj","attn_output",(32,32)),
    ("mlp.gate_proj","ffn_gate",(32,32)),("mlp.down_proj","ffn_down",(32,32)),("mlp.up_proj","ffn_up",(32,32))]:
    add("model.layers.0."+name,"blk.0."+g,shape)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
index={}
for i,keys in enumerate([list(weights)[::2],list(weights)[1::2]]):
    name=f"shard-{i}.safetensors"
    save_file({k:weights[k] for k in keys},str(folder/name))
    index.update({k:name for k in keys})
(folder/"model.safetensors.index.json").write_text(json.dumps({"weight_map":index,"metadata":{}}))
for name,model in [("dense","dense"),("quant","tiny.gguf")]:
    (root/(name+".json")).write_text(json.dumps(dict(name=name,model=model,tokenizer="tokenizer.json",
                                                       template="plain",stop_ids=[3],context=64)))
from transformers import LlamaForCausalLM
import torch
model=LlamaForCausalLM.from_pretrained(folder).eval()
with torch.no_grad():
    ids=torch.tensor([[4,1,6,5,1]])
    logits=model(ids).logits[0]
(root/"reference.json").write_text(json.dumps({"input":ids[0].tolist(),"logits":logits.tolist(),"source":"Transformers 5.3.0 LlamaForCausalLM CPU F32"}))
