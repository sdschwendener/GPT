"""Compare the supported objectives on the same tiny CPU fixture and fixed held-out prompts."""
import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

from qualify import train_profile


def dataset(directory):
    rows = []
    for split, count in [("train", 4), ("validation", 8), ("test", 8)]:
        for domain in ("target", "general"):
            for i in range(count):
                name = f"{split} {domain} {i}"
                rows.append(dict(id=name, source=name, domain=domain, split=split,
                                 messages=[dict(role="user", content=name)], answer="ok", rejected="two"))
    paired = directory / "pairs.jsonl"
    paired.write_text("\n".join(map(json.dumps, rows)))
    documents = directory / "documents.jsonl"
    with documents.open("w") as file:
        for row in rows:
            if row["split"] == "train":
                row = {key:row[key] for key in ("source", "id", "domain", "split")} | {"document":row["id"]+" one ok"}
            print(json.dumps(row), file=file)
    return paired, documents


def compare(binary, repeats):
    base = Path(__file__).resolve().parents[1] / "tests/fixtures/dense.json"
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        paired, documents = dataset(work)
        spec = work / "run.json"
        common = dict(model=str(base), dataset=str(paired), steps=12, eval_every=12, max_tokens=1,
                      mode="lora", rank=2, group=16, lr=.009, target_domain="target")
        spec.write_text(json.dumps(dict(common, output=str(work/"teacher-run"))))
        subprocess.run([binary, "train", spec], check=True, stdout=subprocess.DEVNULL)
        teacher = work / "teacher"
        subprocess.run([binary, "export", spec, "12", teacher], check=True)
        variants = [
            ("sft", {}), ("dapt", dict(objective="dapt", dataset=str(documents))),
            ("dpo", dict(objective="dpo")), ("distill", dict(objective="distill", teacher=str(teacher/"model.json"))),
            ("grpo", dict(objective="grpo")), ("async_grpo", dict(objective="grpo", asynchronous=True)),
        ]
        for name, overrides in variants:
            spec.write_text(json.dumps(common | overrides))
            runs = [train_profile(binary, spec) for _ in range(repeats)]
            steps = runs[0]["steps"]
            rss = [r["sampled_host_peak_rss_kib"] for r in runs if r["sampled_host_peak_rss_kib"] is not None]
            results[name] = dict(
                first_loss=steps[0]["loss"], last_loss=steps[-1]["loss"], tokens=sum(s["tokens"] for s in steps),
                median_wall_s=statistics.median(r["wall_seconds"] for r in runs),
                median_sampled_peak_rss_mib=statistics.median(rss)/1024 if rss else None,
                last_checkpoint_validation=runs[0]["final_validation"], selected_test=runs[0]["comparison"],
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(compare(args.binary.resolve(), args.repeats), indent=2))
