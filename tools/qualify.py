"""Record reproducible local generation timings and optional isolated training measurements."""
import argparse
import contextlib
import json
import os
import platform
import sys
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

def read_json(path):
    return json.loads(path.read_text())

def gpu_query(*args):
    if not shutil.which("nvidia-smi"):
        return None
    proc=subprocess.run(["nvidia-smi",*args],capture_output=True,text=True,timeout=10)
    return proc.stdout.strip() if proc.returncode==0 else None

@contextlib.contextmanager
def server(binary,model):
    proc=subprocess.Popen([binary,model],env={**os.environ,"HEARTH_PORT":"0"},stdout=subprocess.PIPE,text=True)
    try:
        line=proc.stdout.readline()
        if not line.startswith("Hearth listening at "):
            raise RuntimeError("model did not start")
        yield line.strip().split()[-1]
    finally:
        proc.terminate()
        proc.wait(timeout=30)

def train_profile(binary,path,recover=False):
    cfg=read_json(path)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for key in ["model","dataset","teacher","suite"]:
            if cfg.get(key):
                cfg[key]=str((path.parent/cfg[key]).resolve())
        for worker in cfg.get("workers",[]):
            if not worker.get("host"):
                for key in ("run","binary"):
                    if worker.get(key):worker[key]=str((path.parent/worker[key]).resolve())
        out=work/"run";cfg["output"]=str(out)
        spec=work/"run.json";spec.write_text(json.dumps(cfg))
        begin=time.monotonic()
        with tempfile.TemporaryFile("w+") as log:
            proc=subprocess.Popen([binary,"train",spec],stdout=log)
            peak_rss_kib=None
            while proc.poll() is None:
                if sys.platform.startswith("linux"):
                    try:
                        for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                            if line.startswith("VmHWM:"):
                                peak_rss_kib=max(peak_rss_kib or 0,int(line.split()[1]))
                    except (FileNotFoundError,ProcessLookupError):
                        pass
                time.sleep(.002)
            if proc.returncode:
                raise RuntimeError(f"trainer exited with status {proc.returncode}")
            elapsed=time.monotonic()-begin
            log.seek(0)
            stdout=log.read()
        steps=[json.loads(s) for s in stdout.splitlines() if s.startswith("{") and "tokens_per_second" in s]
        metas=[read_json(p) for p in sorted(out.glob("step-*/meta.json"), key=lambda p:int(p.parent.name.split("-")[-1]))]
        report = dict(sampled_host_peak_rss_kib=peak_rss_kib,placement=read_json(out/"placement.json"),
                    validation_seconds=[read_json(p)["seconds"] for p in sorted(out.glob("validation-*.json"))],
                    comparison=read_json(out/"test.json")["comparison"] if (out/"test.json").is_file() else None,
                    final_validation=read_json(out/f"validation-{cfg.get('steps',10)}.json")["comparison"], wall_seconds=elapsed,status=read_json(out/"status.json"),steps=steps,
                    checkpoint_seconds=[m["checkpoint_seconds"] for m in metas],
                    tokens_per_wall_second=sum(m["tokens"] for m in steps)/elapsed,
                    run=read_json(out/"identity.json"))
        if recover:
            # Preserve the reference run and recreate its published prefix at the identical path.
            # Hard links avoid duplicating large checkpoint shards on the same filesystem.
            final_step=cfg.get("steps",10)
            intermediate=sorted(m["step"] for m in metas if 0<m["step"]<final_step)
            if not intermediate:
                raise ValueError("recovery profiling needs an intermediate checkpoint")
            committed=intermediate[len(intermediate)//2]
            reference=work/"uninterrupted"
            out.rename(reference)
            out.mkdir()
            os.link(reference/"identity.json",out/"identity.json")
            for meta in metas:
                if meta["step"]<=committed:
                    folder=f"step-{meta['step']}"
                    shutil.copytree(reference/folder,out/folder,copy_function=os.link)
            for path in reference.glob("validation-*.json"):
                if int(path.stem.split("-")[1])<=committed:
                    os.link(path,out/path.name)
            began=time.monotonic()
            with subprocess.Popen([binary,"resume",spec],stdout=subprocess.PIPE,text=True) as worker:
                first=next((json.loads(line) for line in worker.stdout if '"tokens_per_second"' in line),None)
                first_seconds=time.monotonic()-began
                worker.communicate()
                if worker.returncode or first is None:
                    raise RuntimeError("resume failed to publish the next step")
            final_name=f"step-{cfg.get('steps',10)}/meta.json"
            report["recovery"]=dict(committed_step=committed,next_step=first["step"],
                resume_to_next_checkpoint_s=first_seconds,
                identical_final_state=read_json(out/final_name)["files"]==read_json(reference/final_name)["files"])
        return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary",type=Path);parser.add_argument("model",type=Path)
    parser.add_argument("--prompt",default="one");parser.add_argument("--tokens",type=int,default=16)
    parser.add_argument("--repeats",type=int,default=5);parser.add_argument("--run",type=Path)
    parser.add_argument("--recovery",action="store_true",help="time recovery from a published intermediate checkpoint")
    args=parser.parse_args()
    if args.recovery and not args.run:parser.error("--recovery requires --run")
    if args.repeats<1:parser.error("repeats must be positive")
    binary=args.binary.resolve()
    inventory=gpu_query("--query-gpu=uuid,name,memory.total,driver_version","--format=csv,noheader")
    peaks={};stop=threading.Event()
    def monitor():
        while not stop.is_set():
            data=gpu_query("--query-gpu=uuid,memory.used","--format=csv,noheader,nounits")
            for line in (data or "").splitlines():
                uuid,used=line.split(",");peaks[uuid]=max(peaks.get(uuid,0),int(used))
            stop.wait(.2)
    sampler=threading.Thread(target=monitor)
    if inventory:sampler.start()
    try:
        result={"host":platform.platform(),"cpu_count":os.cpu_count(),"gpu_inventory":inventory,
                "gpu_topology":gpu_query("topo","-m"),"request":{"prompt":args.prompt,"max_tokens":args.tokens,"temperature":0}}
        with server(binary,args.model) as url:
            result["artifact"]=json.load(urllib.request.urlopen(url+"/api/model"))
            samples=[]
            for _ in range(args.repeats+1):
                data=dict(messages=[dict(role="user",content=args.prompt)],max_tokens=args.tokens,delta=True,temperature=0)
                req=urllib.request.Request(url+"/api/chat",json.dumps(data).encode(),{"Content-Type":"application/json"})
                begin=time.monotonic()
                with urllib.request.urlopen(req) as response:
                    for line in response:
                        final=json.loads(line)
                        if "error" in final:raise RuntimeError(final)
                assert final["done"]
                samples.append(dict(wall_seconds=time.monotonic()-begin,**final))
            result["warmup"]=samples[0];result["serving"]=samples[1:]
            result["median_server_ttft_s"]=statistics.median(s["ttft_s"] for s in samples[1:])
            decode=[(s["tokens"]-1)/(s["elapsed_s"]-s["ttft_s"]) for s in samples[1:] if s["tokens"]>1 and s["finish_reason"]=="length"]
            result["median_decode_tokens_s"]=statistics.median(decode) if decode else None
        if args.run:result["training"]=train_profile(binary,args.run.resolve(),args.recovery)
    finally:
        stop.set()
        if inventory:sampler.join()
    result["sampled_device_total_peak_mib"]=peaks or None
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
