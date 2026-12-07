import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd

from config import parse_cpu_list
from gateway import resolve_reserved_cpus
from load_generator import run_load_test

RESULTS_DIR = "results"
RAW_DIR = os.path.join(RESULTS_DIR, "raw")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")


def build_experiment_suite(
    sst2_cap: float,
    mixed_cap: float,
    azure_csv: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Defines all 4 experiments from the project proposal.

    CHANGED: request rates are expressed as multiples of MEASURED capacity instead of fixed
    numbers. Run `python profile_model.py` first; it prints --sst2-capacity-rps and
    --mixed-capacity-rps for your machine (batch-1 throughput of ONE 2-thread worker).
    Why: at a single low rate (the old 14 rps was ~30% of batch-1 capacity here) batching can
    only ADD latency, so exp1 would "show" that batching is useless. Batching wins only near and
    beyond batch-1 capacity, so exp1/exp2 now sweep load and you plot latency vs offered load.
    """
    suite: List[Dict[str, Any]] = []

    # 1. Batching strategies (1 worker, 2 threads, SST-2), load sweep.
    #    NEW: "fixed_bs4" = fixed batching with a small cap. On CPUs where throughput peaks at a
    #    small batch (check results/profile.csv), a cap of 16 overshoots under load; this series
    #    shows what a hand-tuned static cap achieves vs. adaptive (AIMD) finding it by itself.
    for label, strat, max_bs in [("none", "none", 16), ("fixed", "fixed", 16),
                                 ("fixed_bs4", "fixed", 4), ("adaptive", "adaptive", 16),
                                 ("length_aware", "length_aware", 16)]:
        for frac in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
            suite.append({
                "exp_group": "exp1_batching",
                "label": label,
                "gateway_cfg": {
                    "worker_threads": [2],
                    "batching_strategy": strat,
                    "max_batch_size": max_bs,
                    "max_wait_ms": 20.0,
                    "slo_latency_ms": 250.0,
                },
                "load_cfg": {
                    "dataset": "sst2",
                    "pattern": "random",
                    "duration_s": 30.0,
                    "base_rps": round(frac * sst2_cap, 1),
                    "slo_latency_ms": 250.0,
                },
            })

    # 2. Length-aware vs Fixed on mixed short (SST-2) + long (IMDb) texts, load sweep.
    #    "none" is included as the reference: padding waste is zero without batching.
    for strat in ["none", "fixed", "length_aware"]:
        for frac in [0.5, 0.8, 1.1, 1.4]:
            suite.append({
                "exp_group": "exp2_length_aware",
                "label": strat,
                "gateway_cfg": {
                    "worker_threads": [2],
                    "batching_strategy": strat,
                    "max_batch_size": 8,
                    "max_wait_ms": 25.0,
                    # CHANGED 400 -> 1000 ms: one truncated 512-token IMDb review alone takes ~550 ms
                    # on a laptop E-core, so a 400 ms SLO is unreachable even with no queueing.
                    # Rule of thumb: SLO ~ 2x the worst single-request service time.
                    "slo_latency_ms": 1000.0,
                },
                "load_cfg": {
                    "dataset": "mixed",
                    "pattern": "random",
                    "duration_s": 30.0,
                    "base_rps": round(frac * mixed_cap, 1),
                    "slo_latency_ms": 1000.0,
                },
            })

    # 3. Load balancing with heterogeneous workers (4, 2, and 1 CPU threads).
    #    pin_cpus gives each worker its own cores (needs 4+2+1 = 7 cores + 1 reserved for the
    #    gateway/load generator; on smaller machines use e.g. [2, 1, 1]). Aggregate batch-1
    #    capacity is roughly 3x one 2-thread worker, so these rates go from moderate to heavy.
    for lb in ["round_robin", "jsq", "power_of_two"]:
        for frac in [1.5, 2.25, 3.0]:
            suite.append({
                "exp_group": "exp3_load_balancing",
                "label": lb,
                "gateway_cfg": {
                    "worker_threads": [4, 2, 1],
                    "load_balancer": lb,
                    "batching_strategy": "fixed",
                    # CHANGED 8 -> 4: keep batches near the CPU throughput sweet spot so latency
                    # differences come from ROUTING, not from the slow worker running huge batches
                    "max_batch_size": 4,
                    "max_wait_ms": 15.0,
                    "slo_latency_ms": 250.0,
                    "pin_cpus": True,
                    "reserved_cpus": [0],
                },
                "load_cfg": {
                    "dataset": "sst2",
                    "pattern": "random",
                    "duration_s": 30.0,
                    "base_rps": round(frac * sst2_cap, 1),
                    "slo_latency_ms": 250.0,
                },
            })

    # 4. Autoscaling under bursty traffic.
    #    NEW: static_4w (always max size) is the other end of the cost/latency trade-off; the
    #    autoscaler's job is to get close to static_4w latency at closer to static_1w cost.
    # With --azure-csv the trace replay gets its OWN group, so it doesn't overwrite the bursty run
    pattern = "azure" if azure_csv else "bursty"
    exp4_group = "exp4_autoscaling_azure" if azure_csv else "exp4_autoscaling"
    for enabled, workers, label in [(False, [2], "static_1w"),
                                    (True, [2], "autoscaled_1to4w"),
                                    (False, [2, 2, 2, 2], "static_4w")]:
        suite.append({
            "exp_group": exp4_group,
            "label": label,
            "gateway_cfg": {
                "worker_threads": workers,
                "default_worker_threads": 2,
                "load_balancer": "jsq",
                "batching_strategy": "adaptive",
                "max_batch_size": 16,
                "max_wait_ms": 20.0,
                "slo_latency_ms": 250.0,
                "autoscaler_enabled": enabled,
                "min_workers": 1,
                "max_workers": 4,
                "scale_up_queue_threshold": 10,
                "scale_down_queue_threshold": 2,
                "scale_up_latency_ms": 200.0,
                "cooldown_s": 8.0,
            },
            "load_cfg": {
                "dataset": "sst2",
                "pattern": pattern,
                "duration_s": 90.0,  # long enough to see scale-down after the burst
                "base_rps": round(0.3 * sst2_cap, 1),
                "burst_rps": round(1.6 * sst2_cap, 1),
                "slo_latency_ms": 250.0,
                "azure_csv": azure_csv,
            },
        })

    return suite


def start_gateway(gateway_cfg: Dict[str, Any], port: int = 8000,
                  log_path: Optional[str] = None) -> subprocess.Popen:
    env = os.environ.copy()
    env["SERVING_CONFIG_JSON"] = json.dumps(gateway_cfg)
    # FIX: stderr used to go to a PIPE that nobody read until exit. Worker processes inherit that
    # pipe, so enough progress bars / warnings / tracebacks (64 KB) would block the gateway
    # mid-experiment. Write to a log file instead -- you also keep the error messages.
    log_f = open(log_path or os.devnull, "ab")
    proc = subprocess.Popen(
        [sys.executable, "gateway.py", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    log_f.close()  # the child keeps its own handle

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path and os.path.exists(log_path):
                with open(log_path, errors="ignore") as f:
                    tail = f.read()[-3000:]
            raise RuntimeError(f"Gateway exited early (log: {log_path}):\n{tail}")
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return proc
        except Exception:
            pass
        time.sleep(0.5)

    proc.terminate()
    raise TimeoutError("Timed out waiting for gateway /health")


def stop_gateway(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _worker_cores(res: Dict[str, Any]) -> str:
    """Cores each worker really ran on, as reported by the worker process itself."""
    cs = res.get("gateway_metrics", {}).get("cold_starts", [])
    def fmt(c):
        a = c.get("affinity") or []
        return f"{a[0]}-{a[-1]}" if len(a) > 2 and a == list(range(a[0], a[-1] + 1)) else ",".join(map(str, a))
    return " ".join(sorted({fmt(c) for c in cs})) or "?"


def _save_summary(rows: List[Dict[str, Any]], replace_groups: set) -> None:
    path = os.path.join(RESULTS_DIR, "summary.csv")
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old["exp_group"].isin(replace_groups)], df], ignore_index=True)
    df.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all model serving experiments")
    parser.add_argument("--runs", type=int, default=3, help="Repeats per configuration")
    parser.add_argument("--only", default=None, help="Run only one exp_group (e.g. exp1_batching)")
    parser.add_argument("--azure-csv", default=None, help="Path to Azure 2021 trace CSV")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sst2-capacity-rps", type=float, default=None,
                        help="Batch-1 SST-2 throughput of one 2-thread worker. Default: read "
                             "results/capacity.json written by profile_model.py")
    parser.add_argument("--mixed-capacity-rps", type=float, default=None,
                        help="Batch-1 mixed SST-2+IMDb throughput of one 2-thread worker")
    parser.add_argument("--worker-cpus", default=None,
                        help="Pin ALL workers in ALL experiments to this core pool, e.g. '12-19' "
                             "(the E-cores on a hybrid Intel CPU). Use the same cores for profile_model.py --cpus")
    parser.add_argument("--gateway-cpus", default=None,
                        help="Cores for gateway + load generator, e.g. '0-11' (default: cores not in --worker-cpus)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted suite: keep results/summary.csv and skip every "
                             "run that already has results/raw/<tag>.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the configs, core warnings and a time estimate, then exit")
    parser.add_argument("--model", default=None, help="Override model name/path for all experiments")
    parser.add_argument("--quick", action="store_true",
                        help="Pipeline check: 1 run, 10 s per config")
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    cap_path = os.path.join(RESULTS_DIR, "capacity.json")
    caps = {}
    if os.path.exists(cap_path):
        with open(cap_path) as f:
            caps = json.load(f)
    sst2_cap = args.sst2_capacity_rps or caps.get("sst2_capacity_rps")
    mixed_cap = args.mixed_capacity_rps or caps.get("mixed_capacity_rps")
    if sst2_cap is None or mixed_cap is None:
        raise SystemExit("No capacity numbers: run `python profile_model.py` first on THIS machine "
                         "(writes results/capacity.json) or pass --sst2-capacity-rps/--mixed-capacity-rps")
    n_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    worker_pool = parse_cpu_list(args.worker_cpus) if args.worker_cpus else None
    gateway_cpus = parse_cpu_list(args.gateway_cpus) if args.gateway_cpus else None
    if worker_pool and gateway_cpus is None and hasattr(os, "sched_getaffinity"):
        gateway_cpus = sorted(set(os.sched_getaffinity(0)) - set(worker_pool))
    print(f"Capacity: sst2={sst2_cap} rps, mixed={mixed_cap} rps (1 worker x 2 threads) | cores={n_cores}")
    if worker_pool:
        print(f"Workers pinned to cores {worker_pool}; gateway + load generator on {gateway_cpus}")
        if caps.get("cpus") is None or not set(caps["cpus"]) <= set(worker_pool):
            print("  WARNING: capacity.json was not measured on these worker cores. Re-run "
                  "`python profile_model.py --cpus <same pool>` so the load sweeps match.")
    suite = build_experiment_suite(sst2_cap, mixed_cap, args.azure_csv)
    if args.only:
        suite = [e for e in suite if e["exp_group"] == args.only]
    runs = 1 if args.quick else args.runs
    est_s = sum(((10.0 if args.quick else e["load_cfg"]["duration_s"]) + 15.0) * runs for e in suite)
    print(f"{len(suite)} configs x {runs} run(s) -> roughly {est_s / 60:.0f} min "
          "(+ longer drains for overloaded configs)")

    all_rows: List[Dict[str, Any]] = []
    gateway_url = f"http://127.0.0.1:{args.port}"
    default_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None

    def prepare(exp: Dict[str, Any]):
        gw_cfg = dict(exp["gateway_cfg"])
        if args.model:
            gw_cfg["model_name"] = args.model
        if worker_pool:
            gw_cfg.update({"pin_cpus": True, "worker_cpus": worker_pool,
                           "reserved_cpus": gateway_cpus or [0]})
        load_cfg = dict(exp["load_cfg"])
        if args.quick:
            load_cfg["duration_s"] = 10.0
        return gw_cfg, load_cfg

    # Core-count check once per config
    for exp in suite:
        gw_cfg, _ = prepare(exp)
        max_workers = gw_cfg.get("max_workers", 1) if gw_cfg.get("autoscaler_enabled") else 1
        peak_threads = max(sum(gw_cfg["worker_threads"]),
                           max_workers * gw_cfg.get("default_worker_threads", 2))
        if gw_cfg.get("worker_cpus"):
            cores_needed, cores_have = peak_threads, len(gw_cfg["worker_cpus"])
        else:
            cores_needed = peak_threads + len(gw_cfg.get("reserved_cpus", [0]))
            cores_have = n_cores
        if cores_have < cores_needed:
            print(f"  WARNING: {exp['exp_group']} | {exp['label']} wants {cores_needed} worker cores, "
                  f"you have {cores_have}. Workers will share cores, so results measure CPU "
                  "contention, not the policy.")
    if args.dry_run:
        return

    # CHANGED: run order. Repeats are the OUTER loop within each experiment group, and the
    # configs are shuffled (fixed seed) inside every round. Running a config's 3 repeats back to
    # back, strategy after strategy, lets slow drift (a laptop heating up, background activity)
    # land on whichever strategy happens to run last. Interleaving spreads drift over all
    # strategies, and the error bars then include it.
    groups = list(dict.fromkeys(e["exp_group"] for e in suite))
    total = len(suite) * runs
    done = 0
    failed: List[str] = []
    summary_path = os.path.join(RESULTS_DIR, "summary.csv")
    if args.resume and os.path.exists(summary_path):
        # NEW: keep finished runs of these groups (only those whose raw file exists)
        old_df = pd.read_csv(summary_path)
        keep = old_df[old_df["exp_group"].isin(groups)]
        keep = keep[[os.path.exists(os.path.join(
            RAW_DIR, f"{g}__{l}__{t}rps__run{int(k)}.json"))
            for g, l, t, k in zip(keep["exp_group"], keep["label"], keep["target_rps"], keep["run"])]]
        all_rows = keep.to_dict("records")
        print(f"Resuming: {len(all_rows)} finished runs kept, they will be skipped")
    for group in groups:
        group_exps = [e for e in suite if e["exp_group"] == group]
        for run_idx in range(1, runs + 1):
            order = list(group_exps)
            random.Random(1000 * run_idx + len(group)).shuffle(order)
            for exp in order:
                done += 1
                label = exp["label"]
                gw_cfg, load_cfg = prepare(exp)
                rate = load_cfg["base_rps"]
                print(f"[{done}/{total}] {group} | {label} | {rate} rps | run {run_idx}/{runs} ...",
                      end=" ", flush=True)

                # Keep the load generator off the worker cores when workers are pinned
                if default_affinity is not None:
                    reserved = resolve_reserved_cpus(gw_cfg.get("reserved_cpus", [0]),
                                                     sorted(default_affinity))
                    os.sched_setaffinity(0, set(reserved) if gw_cfg.get("pin_cpus") else default_affinity)

                tag = f"{group}__{label}__{rate}rps__run{run_idx}"
                if args.resume and os.path.exists(os.path.join(RAW_DIR, tag + ".json")):
                    print("already done, skipped")
                    continue
                # Fresh gateway for EVERY run, so no state (autoscaled workers, AIMD batch size,
                # latency window) leaks between repeats.
                # NEW: a run that crashes is retried once with a new gateway; if it fails again it
                # is logged and skipped, instead of aborting the whole suite.
                res = None
                for attempt in (1, 2):
                    proc = None
                    try:
                        proc = start_gateway(gw_cfg, port=args.port,
                                             log_path=os.path.join(LOG_DIR, tag + ".log"))
                        res = asyncio.run(
                            run_load_test(gateway_url=gateway_url, seed=42 + run_idx, **load_cfg)
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        print(f"\n    attempt {attempt} failed: {type(exc).__name__}: {exc}"
                              + (" -> retrying" if attempt == 1 else " -> skipped"), flush=True)
                    finally:
                        if proc is not None:
                            stop_gateway(proc)
                        time.sleep(1.0)  # Allow OS ports/memory to settle
                if res is None:
                    failed.append(tag)
                    continue

                summary = res["summary"]
                summary.update({"exp_group": group, "label": label, "target_rps": rate,
                                "run": run_idx, "slo_ms": load_cfg["slo_latency_ms"]})
                all_rows.append(summary)
                with open(os.path.join(RAW_DIR, tag + ".json"), "w") as f:
                    json.dump(res, f)

                print(
                    f"thr={summary['throughput_rps']} goodput={summary['goodput_rps']} | "
                    f"p50={summary['p50_ms']}ms p99={summary['p99_ms']}ms | "
                    f"SLO={summary['slo_attainment_pct']}% | bs={summary['avg_batch_size']} | "
                    f"err={summary['errors']} lag={summary['max_send_lag_ms']}ms | "
                    f"worker cores={_worker_cores(res)}"
                )
                # Save after every run so a crash late in the suite loses nothing.
                # With --only, rows from other experiment groups already in summary.csv are kept.
                _save_summary(all_rows, replace_groups={e["exp_group"] for e in suite})

    print(f"\nSaved aggregated results to {os.path.join(RESULTS_DIR, 'summary.csv')}")
    if failed:
        print(f"{len(failed)} run(s) failed twice and were skipped (re-run with --resume to retry them):")
        for t in failed:
            print("   ", t)


if __name__ == "__main__":
    main()
