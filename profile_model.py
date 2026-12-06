"""Milestone item 1: DistilBERT latency/throughput vs batch size on CPU, plus the capacity numbers
run_experiments.py needs (--sst2-capacity-rps / --mixed-capacity-rps).

usage: python profile_model.py [--threads 2] [--model NAME_OR_PATH]
"""
import argparse
import os
import random
import statistics
import time

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english")
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--cpus", default=None,
                   help="Pin to these cores (uses the first --threads of them), e.g. '12-19'. "
                        "Use the same pool you pass to run_experiments.py --worker-cpus")
    args = p.parse_args()

    pinned = None
    if args.cpus and hasattr(os, "sched_setaffinity"):
        from config import parse_cpu_list
        pinned = parse_cpu_list(args.cpus)[: args.threads]
        os.sched_setaffinity(0, set(pinned))
        print(f"Pinned to cores {pinned}")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from load_generator import load_texts

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    rng = random.Random(0)

    def run(texts):
        t = time.perf_counter()
        with torch.inference_mode():
            model(**tok(texts, padding=True, truncation=True, max_length=args.max_seq_length,
                        return_tensors="pt"))
        return (time.perf_counter() - t) * 1000.0

    run(["warmup"])
    rows = []
    pools = {name: load_texts(name, max_samples=1000, seed=0) for name in ["sst2", "imdb", "mixed"]}
    for name in ["sst2", "imdb"]:
        for bs in [1, 2, 4, 8, 16, 32]:
            # random batches (not the same texts every time): padding depends on the longest one
            ms = statistics.median(run(rng.sample(pools[name], bs)) for _ in range(args.reps))
            rows.append({"dataset": name, "threads": args.threads, "batch_size": bs,
                         "batch_ms": round(ms, 1), "per_request_ms": round(ms / bs, 2),
                         "throughput_rps": round(1000.0 * bs / ms, 1)})
            print(f"{name:5s} bs={bs:2d}  batch={ms:8.1f} ms  per-req={ms / bs:7.2f} ms  "
                  f"-> {1000.0 * bs / ms:6.1f} req/s")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/profile.csv", index=False)

    # Batch-1 capacity = 1 / mean per-request service time over a random sample of requests
    caps = {}
    for name in ["sst2", "mixed"]:
        sample = rng.sample(pools[name], min(150, len(pools[name])))
        caps[name] = 1000.0 / statistics.mean(run([t]) for t in sample)
    import json
    with open("results/capacity.json", "w") as f:
        json.dump({"sst2_capacity_rps": round(caps["sst2"], 1),
                   "mixed_capacity_rps": round(caps["mixed"], 1),
                   "threads": args.threads, "cpus": pinned, "model": args.model}, f, indent=2)
    print("Wrote results/capacity.json (run_experiments.py reads it automatically)")
    print(f"\nBatch-1 capacity of one {args.threads}-thread worker:")
    print(f"  --sst2-capacity-rps {caps['sst2']:.1f} --mixed-capacity-rps {caps['mixed']:.1f}")
    print("(The gateway adds some IPC overhead, so the real saturation point is a bit lower.)")


if __name__ == "__main__":
    main()
