"""Offline integration checks. Fixtures in this directory are small generated weights."""
import concurrent.futures
import threading
import contextlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

binary = pathlib.Path(sys.argv[1]).resolve()
fixtures = pathlib.Path(__file__).resolve().parent/"fixtures"

def put(path, value):
    path.write_text(json.dumps(value))

def get(path):
    return json.loads(path.read_text())

def cli(*args, ok=True):
    r=subprocess.run([binary,*map(str,args)],capture_output=True,text=True)
    assert (r.returncode==0)==ok,(args,r.stderr,r.stdout)
    return r.stdout

@contextlib.contextmanager
def serving(manifest=None):
    args=[binary] + ([manifest] if manifest else [])
    proc=subprocess.Popen(args,stdout=subprocess.PIPE,text=True,env={**os.environ,"HEARTH_PORT":"0"})
    try:
        yield proc.stdout.readline().strip().split()[-1]
    finally:
        proc.terminate()
        proc.wait(timeout=10)

def http(url, path, data=None):
    req=urllib.request.Request(url+path,None if data is None else json.dumps(data).encode(),{"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=15) as r:return r.status,r.read().decode()
    except urllib.error.HTTPError as e:return e.code,e.read().decode()

def serving_checks():
    with serving() as url: assert http(url,"/health")[0]==503
    with serving(fixtures/"dense.json") as url:
        code,raw=http(url,"/api/chat",dict(messages=[dict(role="user",content="one")],temperature=0,max_tokens=4))
        assert code==200 and json.loads(raw)["finish_reason"]=="stop" and json.loads(raw)["tokens"]==0
    for family in ["dense","quant"]:
        with serving(fixtures/(family+"-stream.json")) as url:
            code,info=http(url,"/api/model");assert code==200 and len(json.loads(info)["revision"])==64
            req=dict(messages=[dict(role="user",content="one")],max_tokens=5,temperature=0,seed=2,model=family)
            code,reply=http(url,"/v1/chat/completions",req);assert code==200,reply
            value=json.loads(reply);text=value["choices"][0]["message"]["content"];assert text and value["usage"]["completion_tokens"]>1
            lines=http(url,"/api/chat",{**req,"delta":True})[1].splitlines()
            assert "".join(json.loads(line).get("delta","") for line in lines)==text
            sse=http(url,"/v1/chat/completions",{**req,"stream":True})[1]
            assert sse.endswith("data: [DONE]\n\n")
            assert http(url,"/api/chat",{**req,"messages":[{"role":"user","content":"one "*65}]})[0]==400
            assert http(url,"/v1/chat/completions",{**req,"model":"missing"})[0]==404

    with serving(fixtures/"dense-stream.json") as url:
        barrier = threading.Barrier(12)
        request = dict(messages=[dict(role="user",content="one")],max_tokens=58,temperature=0,delta=True)
        def compete(_):
            barrier.wait(timeout=5)
            return http(url,"/api/chat",request)[0]
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            codes = set(pool.map(compete,range(12)))
        assert codes == {200,429}, codes
        with urllib.request.urlopen(urllib.request.Request(url+"/api/chat",json.dumps(request).encode(),{"Content-Type":"application/json"})) as response:
            response.readline()
        import time
        for _ in range(100):
            if http(url,"/api/chat",{**request,"max_tokens":1})[0]==200:
                break
            time.sleep(.01)
        else:
            raise AssertionError("capacity not released after disconnect")

def multibyte_stream(root):
    import struct
    folder=root/"unicode"
    folder.mkdir()
    shutil.copy(fixtures/"dense/config.json",folder/"config.json")
    header={}
    payload=bytearray()
    for shard in sorted((fixtures/"dense").glob("*.safetensors")):
        data=shard.read_bytes()
        length=struct.unpack_from("<Q",data)[0]
        entries=json.loads(data[8:8+length])
        for name,entry in entries.items():
            if name=="__metadata__":
                continue
            lo,hi=entry["data_offsets"]
            buf=bytearray(data[8+length+lo:8+length+hi])
            if name in ("model.embed_tokens.weight","lm_head.weight"):
                buf=bytearray(len(buf))
                # Build a deterministic path from the final colon through the three UTF-8 bytes to EOS.
                pairs=enumerate(range(8)) if name.startswith("model.embed") else [(2,1),(3,2),(4,3),(7,4)]
                for out,source in pairs:
                    struct.pack_into("<f",buf,(out*32+source)*4,1.)
            if "o_proj" in name or "down_proj" in name:
                buf=bytearray(len(buf))
            header[name]={**entry,"data_offsets":[len(payload),len(payload)+len(buf)]}
            payload.extend(buf)
    buf=json.dumps(header).encode()
    buf+=b" "*(-len(buf)%8)
    (folder/"model.safetensors").write_bytes(struct.pack("<Q",len(buf))+buf+payload)
    tokenizer=get(fixtures/"tokenizer.json")
    tokenizer["model"]["vocab"]={t:i for i,t in enumerate(["UNK",":","<0xE2>","<0x82>","<0xAC>","user","assistant","end"])}
    tokenizer["decoder"]={"type":"ByteFallback"}
    put(folder/"tokenizer.json",tokenizer)
    put(folder/"manifest.json",dict(name="utf8",model=".",tokenizer="tokenizer.json",template="plain",stop_ids=[7],context=64))
    with serving(folder/"manifest.json") as url:
        for budget,expected in [(5,"€"),(1,"�")]:
            req=dict(messages=[dict(role="user",content="one")],temperature=0,max_tokens=budget,delta=True)
            status,frames=http(url,"/api/chat",req)
            assert status==200 and "".join(json.loads(line).get("delta","") for line in frames.splitlines())==expected,frames

    examples = [dict(id=k,source=k,domain="encoding",split=k,messages=[dict(role="user",content=k)],answer="€")
                for k in ("train","validation","test")]
    raw=folder/"verified.jsonl"
    examples[0].update(answer="euro", alternate_answers=["€"])
    raw.write_text("\n".join(map(json.dumps,examples)))
    distilled=folder/"teacher-output.jsonl"
    cli("distill-data",folder/"manifest.json",raw,distilled)
    cli("data","validate",distilled)
    output=[json.loads(line) for line in distilled.read_text().splitlines()]
    assert output[0]["answer"]=="€" and len(output[0]["teacher"]["revision"])==64
    assert output[0]["alternate_answers"] == ["euro"]
    assert all("teacher" not in r for r in output[1:])

    # A verified final answer may have an original explanation.
    solution = "Two pairs make four.\nFinal: 4"
    replace = dict(type="Replace", pattern={"String": "€"}, content=solution)
    tokenizer["decoder"] = dict(type="Sequence", decoders=[tokenizer["decoder"], replace])
    put(folder/"tokenizer.json", tokenizer)
    examples[0].update(answer="Final: 4", verifier="final_line", alternate_answers=[])
    raw.write_text("\n".join(map(json.dumps, examples)))
    cli("distill-data", folder/"manifest.json", raw, folder/"solutions.jsonl")
    assert json.loads((folder/"solutions.jsonl").read_text().splitlines()[0])["answer"] == solution
    examples[0]["answer"] = "Final: 5"
    raw.write_text("\n".join(map(json.dumps, examples)))
    cli("distill-data", folder/"manifest.json", raw, folder/"wrong.jsonl", ok=False)

def train(root):
    rows=[dict(id=s,domain="target",source=s,split=s,messages=[dict(role="user",content=s+" one")],
               answer="ok",rejected="two",reference=s!="train") for s in ["train","validation","test"]]
    data=root/"dataset.jsonl"
    data.write_text("\n".join(map(json.dumps,rows)))
    bad=root/"bad.jsonl";bad.write_text(data.read_text().replace('"source": "validation"','"source": "train"'))
    cli("data","validate",bad,ok=False)
    base=fixtures/"dense.json"
    for method in ["sft","dapt","dpo","full","distill","grpo"]:
        runfile=root/(method+".json");out=root/method
        cfg=dict(model=str(base),dataset=str(data),output=str(out),steps=3,eval_every=2,max_tokens=1,
                 group=16,rank=2,lr=.009,objective="sft" if method=="full" else method,
                 mode="full" if method=="full" else "lora",asynchronous=method=="grpo")
        if method == "sft":
            cfg["warmup_steps"] = 2
        if method=="distill":cfg["teacher"]=str(root/"sft-candidate/model.json")
        if method=="dapt":
            raw=root/"documents.jsonl"
            raw.write_text("\n".join(json.dumps({k:r[k] for k in ("id","domain","source","split")}|{"document":"one two "+r["split"]}) for r in rows))
            cfg["dataset"]=str(raw)
        if method=="full":cfg["activation_checkpointing"]=True
        put(runfile,cfg);metrics=list(map(json.loads,cli("train",runfile).splitlines()))
        assert get(out/"status.json")["state"]=="completed"
        assert get(out/"selected.json")["step"]==0  # one held-out source cannot establish a gain
        assert any(m["grad_norm"]>0 for m in metrics),method
        assert metrics[-1]["updates"] == get(out/"step-3/meta.json")["updates"]
        if method!="grpo":assert metrics[-1]["loss"]<metrics[0]["loss"],(method,metrics)
        else:
            assert metrics[1]["rollout"]["behavior"] == 0
            sparse = root/"sparse"
            spec = root/"sparse.json"
            put(spec, dict(cfg, output=str(sparse), checkpoint_every=3))
            cli("train", spec)
            assert not (sparse/"step-1").exists()
            expected = get(out/"step-3/meta.json")["files"]
            assert get(sparse/"step-3/meta.json")["files"] == expected
            shutil.rmtree(sparse/"step-3")
            pending = sparse/"step-2/next.json"
            valid = pending.read_bytes()
            pending.write_bytes(valid + b" ")
            cli("resume", spec, ok=False)
            pending.write_bytes(valid)
            cli("resume", spec)
            assert get(sparse/"step-3/meta.json")["files"] == expected
        if method=="sft":
            assert [m["lr"] for m in metrics] == [.0045, .009, .009]
            dest=root/"sft-candidate";cli("export",runfile,3,dest)
            remerged=root/"remerged";cli("merge-adapter",base,dest/"adapter",remerged)
            def tensors(folder):
                # Compare tensor payloads independently of optional safetensors padding.
                return (folder/"weights/model.safetensors").read_bytes()
            assert tensors(dest)==tensors(remerged)
            comp=json.loads(cli("eval",base,dest/"model.json",data,"target",.02));assert len(comp["samples"])==2
            review=root/"blind";cli("blind",base,dest/"model.json",data,review,"test")
            packet=get(review/"review.json");assert "candidate_side" not in str(packet)
            put(root/"votes.json",dict(review_id=packet["review_id"],ratings=[dict(id="test",winner="tie")]))
            grades=json.loads(cli("grade",review/"key.json",root/"votes.json"));assert grades["domains"]["target"]==[0,1,0]
        if method in ("sft","grpo"):
            original=get(out/"step-3/meta.json")["files"]
            # Recreate an interruption after a committed update using only this temporary run.
            for step in (2,3):shutil.rmtree(out/f"step-{step}")
            cli("resume",runfile)
            assert original==get(out/"step-3/meta.json")["files"],method
            path=out/"step-3/state.safetensors"
            with path.open("ab") as f:f.write(b"x")
            cli("resume",runfile,ok=False)

    rows[0]["answer"] = "impossible in one token"
    bad.write_text("\n".join(map(json.dumps, rows)))
    idle = root/"uniform"
    spec = root/"uniform.json"
    put(spec, dict(model=str(base), dataset=str(bad), output=str(idle),
                   objective="grpo", steps=1, max_tokens=1))
    cli("train", spec, ok=False)
    assert "no optimizer updates" in get(idle/"status.json")["error"]
    assert not (idle/"selected.json").exists()

def manifest_and_data_checks(root):
    cfg = get(fixtures/"dense.json")
    cfg.update(model=str(fixtures/"dense"), tokenizer=str(root/"tokenizer.json"), template="auto")
    tokenizer = get(fixtures/"tokenizer.json")
    tokenizer["truncation"] = dict(direction="Right", max_length=2, strategy="LongestFirst", stride=0)
    put(root/"tokenizer.json", tokenizer)
    put(root/"tokenizer_config.json",dict(chat_template="{% for m in messages %}{{m.role}}: {{m.content}} {% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"))
    prompt = [dict(role="user",content="one")]
    cfg["prompt_checks"] = [dict(messages=prompt,tokens=[4,1,6,5,1]),
        dict(messages=prompt+[dict(role="assistant",content="ok"),dict(role="user",content="two")],tokens=[4,1,6,5,1,2,4,1,7,5,1])]
    manifest = root/"golden.json"
    put(manifest,cfg)
    rev = json.loads(cli("inspect",manifest))["revision"]
    put(manifest,{**cfg,"expected_revision":rev})
    cli("inspect",manifest)
    template = get(root/"tokenizer_config.json")["chat_template"]
    put(root/"tokenizer_config.json", dict(chat_template=template+"{% if not add_generation_prompt %} one end{% endif %}"))
    put(manifest, dict(cfg, stop_ids=[7, 3]))
    spec = root/"templated.json"
    put(spec, dict(model=str(manifest), dataset=str(root/"dataset.jsonl"), output="templated", steps=1))
    # Six prompt tokens and two completion tokens before the template's own stop.
    assert json.loads(cli("train", spec))["tokens"] == 8
    put(root/"tokenizer_config.json", dict(chat_template=template))
    for changes in [dict(stop_ids=[99]),dict(expected_revision="bad"),dict(prompt_checks=[dict(messages=prompt,tokens=[1])])]:
        put(manifest,{**cfg,**changes})
        cli("inspect",manifest,ok=False)
    raw = root/"groups.jsonl"
    pairs = [dict(id=str(i),domain="general",source="shared",messages=[dict(role="user",content=f"question {i}")],answer="ok",teacher=dict(revision="abc")) for i in range(2)]
    raw.write_text("\n".join(map(json.dumps,pairs)))
    dest = root/"groups-split.jsonl"
    cli("data","split",raw,dest)
    split_rows = [json.loads(line) for line in dest.read_text().splitlines()]
    assert split_rows[0]["split"] == split_rows[1]["split"] and split_rows[0]["teacher"] == pairs[0]["teacher"]
    cli("data","validate",dest)

def promotion(root):
    rows = []
    for split in ["train","validation","test"]:
        for domain in ["target","prose"]:
            for i in range(1 if split=="train" else 8):
                rid = f"{split}-{domain}-{i}"
                rows.append(dict(id=rid,source=rid,domain=domain,split=split,messages=[dict(role="user",content=rid)],
                                 answer="ok",reference=domain=="prose"))
    data = root/"promotion.jsonl"
    data.write_text("\n".join(map(json.dumps,rows)))
    held_out=root/"promotion-suite.jsonl"
    held_out.write_text("\n".join(json.dumps(r) for r in rows if r["split"]!="train"))
    data.write_text("\n".join(json.dumps(r) for r in rows if r["split"]=="train"))
    out = root/"promotion"
    spec = root/"promotion.json"
    put(spec,dict(model=str(fixtures/"dense.json"),dataset=str(data),output=str(out),suite=str(held_out),steps=6,lr=.02,eval_every=2,
                  checkpoint_every=3,mode="full",target_domain="target",max_tokens=1,protected_margin=0))
    cfg = get(spec)
    put(spec, dict(cfg, protected_domains=["missing"]))
    cli("train", spec, ok=False)
    put(spec, dict(cfg, protected_domains=["prose"]))
    original = held_out.read_text()
    for row in rows:
        if row["split"] == "test" and row["reference"]:
            del row["messages"]
            row["document"] = row["id"]
    held_out.write_text("\n".join(json.dumps(r) for r in rows if r["split"] != "train"))
    cli("train", spec, ok=False)
    held_out.write_text(original)
    cli("train",spec)
    placement = get(out/"placement.json")
    assert placement["estimated_checkpoint_bytes"] == placement["trainable_parameters"] * 4 * (1 + 3 * 4)
    assert get(out/"status.json")["state"]=="awaiting_review"
    for split in ["validation","test"]:
        pending = get(out/"pending-review.json")
        assert pending["split"] == split
        prefix = "review-" if split=="validation" else "review-test-"
        review = out/f"{prefix}{pending['step']}"
        key = get(review/"key.json")
        put(review/"ratings.json",dict(review_id=key["review_id"],ratings=[dict(id=v["id"],winner=v["candidate_side"]) for v in key["key"]]))
        if split == "validation":
            step = pending["step"]
            for path in (out/f"validation-{step}.json", review/"key.json", review/"review.json", out/f"export-step-{step}/checkpoint.sha256"):
                original = path.read_text()
                token = key["review_id"] if path.name == "review.json" else key["model_revisions"][1]
                path.write_text(original.replace(token, "stale"))
                cli("resume", spec, ok=False)
                path.write_text(original)
        cli("resume",spec)
    selected = get(out/"selected.json")
    assert selected["step"]>0
    assert json.loads(cli("inspect",out/selected["manifest"]))["revision"] == selected["revision"]
    with serving(out/selected["manifest"]) as url:
        code,body = http(url,"/v1/chat/completions",dict(messages=[dict(role="user",content="prompt")],temperature=0,max_tokens=1,model="dense"))
        assert code==200 and json.loads(body)["choices"][0]["message"]["content"]=="ok"

def kill_and_resume(root):
    # SIGSTOP lets us confirm the process is actually inside a checkpoint before killing it.
    import signal
    import time
    if not hasattr(signal,"SIGSTOP"):
        return
    spec = root/"interruption.json"
    out = root/"interrupted"
    cfg = dict(model=str(fixtures/"dense.json"),dataset=str(root/"dataset.jsonl"),output=str(out),
               mode="full",steps=64,eval_every=64,max_tokens=1,lr=.003)
    put(spec,cfg)
    proc = subprocess.Popen([binary,"train",spec],stdout=subprocess.DEVNULL)
    hit = False
    try:
        deadline = time.monotonic()+15
        while proc.poll() is None and time.monotonic()<deadline:
            if out.exists() and (out/"step-1").is_dir() and list(out.glob(".step-*")):
                proc.send_signal(signal.SIGSTOP)
                waited,status=os.waitpid(proc.pid,os.WUNTRACED)
                if os.WIFSTOPPED(status) and list(out.glob(".step-*")):
                    hit = True
                    break
                if os.WIFSTOPPED(status):
                    proc.send_signal(signal.SIGCONT)
                else:
                    break
            time.sleep(.0001)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    assert hit, "failed to interrupt checkpoint staging"
    cli("resume",spec)
    control = root/"control"
    put(spec,{**cfg,"output":str(control)})
    cli("train",spec)
    assert get(out/"step-64/meta.json")["files"] == get(control/"step-64/meta.json")["files"]

def hybrid_workflows(root):
    base=fixtures/"qwen35.json"
    data=fixtures.parents[1]/"examples/examples.jsonl"
    manifest=get(base)
    with serving(base) as url:
        metadata=json.loads(http(url,"/api/model")[1])
        assert metadata["architecture"]=="qwen3_5_text" and metadata["format"]=="safetensors"
        code,reply=http(url,"/v1/chat/completions",dict(model=manifest["name"],messages=[dict(role="user",content="one")],temperature=0,max_tokens=2))
        assert code==200 and json.loads(reply)["choices"][0]["message"]["content"]=="ok",reply
    for flavor in ("qwen35-gguf","qwen35-q4"):
        with serving(fixtures/(flavor+".json")) as url:
            details=json.loads(http(url,"/api/model")[1])
            assert details["architecture"]=="qwen3_5_text" and details["format"]=="gguf"
            code,reply=http(url,"/v1/chat/completions",dict(model=manifest["name"],messages=[dict(role="user",content="one")],temperature=0,max_tokens=2))
            assert code==200 and json.loads(reply)["choices"][0]["message"]["content"]=="ok"
    cfg=dict(model=str(base),dataset=str(data),target_domain="instruction",steps=2,eval_every=2,
             rank=2,accumulation=2,lr=.003,max_tokens=2)
    step_hash={}
    for label,changes in [("serial",{}),("parallel",{"workers":[{}]}),("quant",{"mode":"qlora"}),
                          ("bf16",{"precision":"bf16"}),("full",{"mode":"full","activation_checkpointing":True})]:
        out=root/("qwen-"+label)
        spec=root/(label+"-qwen.json")
        put(spec,cfg|changes|dict(output=str(out)))
        metrics=[json.loads(line) for line in cli("train",spec).splitlines()]
        assert all(m["grad_norm"]>0 for m in metrics)
        step_hash[label]=get(out/"step-2/meta.json")["files"]
        if label=="parallel":
            shutil.rmtree(out/"step-2")
            cli("resume",spec)
            assert step_hash[label]==get(out/"step-2/meta.json")["files"]
        if label in ("serial","quant"):
            dest=root/("qwen-export-"+label)
            cli("export",spec,2,dest)
            rebuilt=root/("qwen-merged-"+label)
            cli("merge-adapter",base,dest/"adapter",rebuilt)
            assert (dest/"weights/model.safetensors").read_bytes()==(rebuilt/"weights/model.safetensors").read_bytes()
            with serving(dest/"model.json") as url:
                assert json.loads(http(url,"/api/model")[1])["architecture"]=="qwen3_5_text"
    assert step_hash["serial"]==step_hash["parallel"]
    assert get(root/"qwen-quant/placement.json")["frozen_storage_bytes"] < get(root/"qwen-serial/placement.json")["frozen_storage_bytes"]
    # Wrapper checkpoints store vision and text data together, with an independent text export.
    wrapper=root/"wrapper"
    shutil.copytree(fixtures/"qwen35",wrapper)
    put(wrapper/"config.json",dict(model_type="qwen3_5",text_config=get(wrapper/"config.json"),vision_config={}))
    wrapped=root/"wrapped.json"
    put(wrapped,manifest|dict(model=str(wrapper),tokenizer=str(fixtures/"tokenizer.json")))
    spec=root/"wrapper-run.json"
    put(spec,cfg|dict(model=str(wrapped),output=str(root/"wrapper-run")))
    cli("train",spec)
    dest=root/"wrapper-export"
    cli("export",spec,2,dest)
    assert get(dest/"weights/config.json")["model_type"]=="qwen3_5_text"
    # Check worker failure can never commit a partial update.
    other=root/"incompatible-worker.json"
    put(other,cfg|dict(model=str(fixtures/"dense.json")))
    fail=root/"bad-worker.json"
    out=root/"worker-failure"
    put(fail,cfg|dict(output=str(out),workers=[dict(run=str(other),timeout_seconds=10)]))
    cli("train",fail,ok=False)
    assert get(out/"status.json")["state"]=="failed" and not (out/"step-1").exists()
    # Altering PEFT scaling used to be silently ignored by the offline merger.
    adapter_copy=root/"tampered-adapter"
    shutil.copytree(root/"qwen-export-serial/adapter",adapter_copy)
    meta=get(adapter_copy/"adapter_config.json");meta["lora_alpha"]*=2
    put(adapter_copy/"adapter_config.json",meta)
    cli("merge-adapter",base,adapter_copy,root/"bad-merge",ok=False)
    # Exercise every objective on Qwen, including split GRPO with a one-step-lag actor.
    training=[dict(id=label,source=label,domain="target",split=label,answer="ok",rejected="two",
                   messages=[dict(role="user",content=label+" one")]) for label in ("train","validation","test")]
    for obj in ["dapt","dpo","distill","grpo"]:
        rows=[r.copy() for r in training]
        if obj=="dapt":
            rows[0].pop("messages");rows[0]["document"]="one two ok"
        dataset=root/(obj+"-qwen.jsonl")
        dataset.write_text("\n".join(map(json.dumps,rows)))
        setting=cfg|dict(dataset=str(dataset),target_domain="target",objective=obj,workers=[{}],lr=.001)
        if obj=="distill":setting["teacher"]=str(root/"qwen-export-serial/model.json")
        if obj=="grpo":setting.update(group=24,asynchronous=True,accumulation=1,max_tokens=1)
        out=root/(obj+"-qwen-r")
        spec=root/(obj+"-qwen-spec.json")
        put(spec,setting|dict(output=str(out)))
        log=[json.loads(line) for line in cli("train",spec).splitlines()]
        assert any(m["grad_norm"]>0 for m in log),obj
        if obj=="grpo":
            original=get(out/"step-2/meta.json")["files"]
            shutil.rmtree(out/"step-2")
            cli("resume",spec)
            assert get(out/"step-2/meta.json")["files"]==original
    if sys.platform.startswith("linux"):
        # Kill a replica after a coordinated update while leaving the coordinator alive.
        import signal
        out=root/"replica-break";spec=root/"replica-break.json"
        pidfile=root/"test-worker.pid"
        launcher=root/"test-worker"
        launcher.write_text(f"#!{sys.executable}\nimport os,sys\nfrom pathlib import Path\nPath({str(pidfile)!r}).write_text(str(os.getpid()))\nos.execv({str(binary)!r},[{str(binary)!r},*sys.argv[1:]])\n")
        launcher.chmod(0o700)
        settings=cfg|dict(output=str(out),steps=8,eval_every=8,workers=[dict(binary=str(launcher))])
        put(spec,settings)
        with subprocess.Popen([binary,"train",spec],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as coordinator:
            metric=json.loads(coordinator.stdout.readline())
            assert metric["step"]==1
            os.kill(int(pidfile.read_text()),signal.SIGKILL)
            coordinator.communicate(timeout=30)
            assert coordinator.returncode!=0
        assert get(out/"status.json")["state"]=="failed" and not (out/"step-8").exists()
        cli("resume",spec)
        control=root/"replica-control"
        put(spec,settings|dict(output=str(control),workers=[]))
        cli("train",spec)
        assert get(out/"step-8/meta.json")["files"]==get(control/"step-8/meta.json")["files"]
    # Quantized Llama GGUF can be adapted and exported directly from its external manifest.
    spec=root/"gguf-adapt.json"
    put(spec,cfg|dict(model=str(fixtures/"quant.json"),mode="qlora",output=str(root/"gguf-run")))
    cli("train",spec)
    dest=root/"gguf-export";cli("export",spec,2,dest)
    with serving(dest/"model.json") as url:
        assert json.loads(http(url,"/api/model")[1])["format"]=="safetensors"

serving_checks()
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    multibyte_stream(root)
    hybrid_workflows(root)
    train(root)
    manifest_and_data_checks(root)
    promotion(root)
    kill_and_resume(root)
