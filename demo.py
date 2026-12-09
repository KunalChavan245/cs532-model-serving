"""Live demo of the CPU DistilBERT serving system (CS 532).

Each scenario starts a fresh gateway, sends traffic, and shows a live dashboard of what the
system is doing (per-worker queues, batch sizes, latency, autoscaling events), then prints the
measured result. A/B scenarios end with a side-by-side comparison.

Scenarios
  hello      classify a few sentences, then send 16 at once and watch them get batched   (~0.5 min)
  batching   fixed vs length-aware batching on mixed short + long reviews                (~2 min)
  balancing  round robin vs join-shortest-queue with unequal workers (4 / 2 / 1 threads) (~1.5 min)
  autoscale  a traffic spike: watch workers being added, the queue draining, then scale-down (~1.5 min)
  all        all four in order, pausing for Enter between steps                          (~6 min)

Usage (from the repo root, after profile_model.py has written results/capacity.json)
  python demo.py hello
  WORKER_CPUS=12-19 GATEWAY_CPUS=0-11 python demo.py all
  python demo.py balancing --balancing-threads 2,1,1      # smaller machines

Options
  --no-pause        don't wait for Enter between steps (for recordings)
  --plain           one log line per second instead of a redrawn dashboard
  --duration-scale  e.g. 0.5 to halve every traffic phase (rehearsals)
"""
import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Model and datasets are cached locally (RUNNING.md step 2); never depend on the network mid-demo
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import httpx  # noqa: E402

from config import parse_cpu_list  # noqa: E402
from gateway import resolve_reserved_cpus  # noqa: E402
from load_generator import run_load_test  # noqa: E402
from run_experiments import start_gateway, stop_gateway  # noqa: E402

PORT = 8100
URL = f"http://127.0.0.1:{PORT}"
LOG_DIR = os.path.join("results", "demo_logs")


# ----------------------------------------------------------------------------- terminal output
class Term:
    def __init__(self, plain: bool) -> None:
        self.plain = plain
        self.color = sys.stdout.isatty() and not plain

    def c(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def bold(self, t: str) -> str:
        return self.c(t, "1")

    def dim(self, t: str) -> str:
        return self.c(t, "2")

    def green(self, t: str) -> str:
        return self.c(t, "32")

    def red(self, t: str) -> str:
        return self.c(t, "31")

    def yellow(self, t: str) -> str:
        return self.c(t, "33")

    def clear(self) -> None:
        if not self.plain:
            sys.stdout.write("\033[2J\033[H")


def fmt_ms(ms: Optional[float]) -> str:
    if ms is None:
        return "-"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def fmt_cores(cores: Optional[List[int]]) -> str:
    if not cores:
        return "-"
    if len(cores) > 2 and cores == list(range(cores[0], cores[-1] + 1)):
        return f"{cores[0]}-{cores[-1]}"
    return ",".join(map(str, cores))


def bar(n: int, scale: int, width: int) -> str:
    return "█" * min(width, (n + scale - 1) // scale) if n > 0 else ""


# ----------------------------------------------------------------------------- live dashboard
async def dashboard(term: Term, title: str, subtitle: str, duration_s: float, slo_ms: float,
                    show_padding: bool, stop: asyncio.Event) -> None:
    t0 = time.perf_counter()
    prev: Optional[Tuple[float, int, int]] = None
    events_seen = 0
    log: List[str] = []
    async with httpx.AsyncClient(base_url=URL, timeout=5.0) as client:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=1.0)
                break
            except asyncio.TimeoutError:
                pass
            try:
                st = (await client.get("/status")).json()
            except httpx.HTTPError:
                continue
            now = time.perf_counter()
            elapsed = now - t0
            arr_rate = comp_rate = 0.0
            if prev:
                dt = max(1e-6, now - prev[0])
                arr_rate = (st["arrived"] - prev[1]) / dt
                comp_rate = (st["completed"] - prev[2]) / dt
            prev = (now, st["arrived"], st["completed"])

            evs = st.get("scaling_events", [])
            new_events = evs[events_seen:]
            for e in new_events:
                arrow = "▲ added" if e["action"] == "scale_up" else "▼ removed"
                log.append(f"t={elapsed:4.0f}s  {arrow} a worker ({e['workers_before']} → "
                           f"{e['workers_after']}), reason: {e['reason']}")
            events_seen = len(evs)

            queue_total = sum(w["queued"] + w["in_flight"] for w in st["workers"])
            p95 = st["recent_p95_ms"]
            ok = p95 <= slo_ms
            phase = (f"{elapsed:4.0f} s of {duration_s:.0f} s" if elapsed <= duration_s
                     else f"{elapsed:4.0f} s  (traffic stopped, draining the backlog)")

            if term.plain:
                ws = " ".join(f"{w['id'][-1]}:{w['queued'] + w['in_flight']}"
                              + ("" if w["ready"] else "(loading)") for w in st["workers"])
                pad = (f" pad={st['recent_padding_frac']:.0%}" if show_padding
                       and st["recent_padding_frac"] is not None else "")
                print(f"[{elapsed:5.1f}s] arr={arr_rate:5.1f}/s done={comp_rate:5.1f}/s "
                      f"queue={queue_total:4d} p95={fmt_ms(p95):>8} bs={st['recent_batch_size']}{pad} "
                      f"workers[{ws}]", flush=True)
                for line in log[len(log) - len(new_events):]:
                    print(f"         {line}", flush=True)
                continue

            width = shutil.get_terminal_size((100, 30)).columns
            bar_w = max(10, min(50, width - 60))
            max_q = max([w["queued"] + w["in_flight"] for w in st["workers"]] + [1])
            scale = max(1, -(-max_q // bar_w))
            lines = [
                term.bold("CS 532 · CPU model serving · live demo"),
                term.bold(title) + "  " + term.dim(subtitle),
                term.dim(phase),
                "",
                f"  Arrivals      {arr_rate:5.1f} req/s        Completed  {comp_rate:5.1f} req/s"
                f"   (total {st['completed']} / {st['arrived']})",
                f"  Recent p95    {fmt_ms(p95):>8}   "
                + (term.green(f"✓ within SLO {fmt_ms(slo_ms)}") if ok
                   else term.red(f"✗ over SLO {fmt_ms(slo_ms)}")),
                f"  Waiting       {queue_total:5d} requests (queued + in flight)",
            ]
            if st["recent_batch_size"] is not None:
                ln = f"  Batches       avg size {st['recent_batch_size']:.1f} (last 5 s)"
                if show_padding and st["recent_padding_frac"] is not None:
                    pf = st["recent_padding_frac"]
                    txt = f"padding = {pf:.0%} of computed tokens wasted"
                    ln += "     " + (term.red(txt) if pf > 0.3 else term.green(txt))
                lines.append(ln)
            lines += ["", term.dim(f"  {'worker':<10}{'threads':>8}  {'cores':<8}  queued + in flight"
                                   + (f"  (1 █ = {scale})" if scale > 1 else ""))]
            for w in st["workers"]:
                n = w["queued"] + w["in_flight"]
                state = ("" if w["ready"] else term.yellow(" loading model…")) + \
                        (term.yellow(" draining") if w["draining"] else "")
                b = bar(n, scale, bar_w)
                b = term.red(b) if n > 20 else (term.yellow(b) if n > 5 else term.green(b))
                tgt = f"   batch≤{w['target_batch']}" if w["target_batch"] else ""
                lines.append(f"  {w['id']:<10}{w['threads']:>8}  {fmt_cores(w['cores']):<8}  "
                             f"{b} {n}{tgt}{state}")
            if log:
                lines += ["", term.dim("  Autoscaler events:")] + [f"  {x}" for x in log[-5:]]
            term.clear()
            print("\n".join(lines), flush=True)


async def run_scenario(term: Term, title: str, subtitle: str, load_cfg: Dict[str, Any],
                       show_padding: bool) -> Dict[str, Any]:
    stop = asyncio.Event()
    dash = asyncio.create_task(dashboard(term, title, subtitle, load_cfg["duration_s"],
                                         load_cfg["slo_latency_ms"], show_padding, stop))
    try:
        res = await run_load_test(gateway_url=URL, seed=42, **load_cfg)
    finally:
        stop.set()
        await dash
    return res


# ----------------------------------------------------------------------------- helpers
class Demo:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.term = Term(args.plain)
        caps: Dict[str, Any] = {}
        cap_path = os.path.join("results", "capacity.json")
        if os.path.exists(cap_path):
            with open(cap_path) as f:
                caps = json.load(f)
        self.sst2_cap = args.sst2_capacity_rps or caps.get("sst2_capacity_rps")
        self.mixed_cap = args.mixed_capacity_rps or caps.get("mixed_capacity_rps")
        if not self.sst2_cap or not self.mixed_cap:
            sys.exit("No capacity numbers: run `python profile_model.py` first on this machine.")
        self.worker_cpus = parse_cpu_list(args.worker_cpus) if args.worker_cpus else None
        self.gateway_cpus = parse_cpu_list(args.gateway_cpus) if args.gateway_cpus else None
        if self.worker_cpus and hasattr(os, "sched_getaffinity"):
            allowed = sorted(os.sched_getaffinity(0))
            if self.gateway_cpus is None:
                self.gateway_cpus = [c for c in allowed if c not in self.worker_cpus]
            os.sched_setaffinity(0, set(resolve_reserved_cpus(self.gateway_cpus, allowed)))
        os.makedirs(LOG_DIR, exist_ok=True)

    def gw(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        cfg = dict(cfg)
        if self.args.model:
            cfg["model_name"] = self.args.model
        if self.worker_cpus:
            cfg.update({"pin_cpus": True, "worker_cpus": self.worker_cpus,
                        "reserved_cpus": self.gateway_cpus or [0]})
        return cfg

    def dur(self, seconds: float) -> float:
        return max(5.0, seconds * self.args.duration_scale)

    def pause(self, msg: str = "Press Enter to continue…") -> None:
        if not self.args.no_pause and sys.stdin.isatty():
            input(self.term.dim(f"\n{msg}"))

    def heading(self, text: str, explain: str) -> None:
        self.term.clear()
        print(self.term.bold(f"\n=== {text} ==="))
        print(explain)

    def start(self, cfg: Dict[str, Any], name: str):
        print(self.term.dim(f"\nStarting gateway: loading DistilBERT into "
                            f"{len(cfg.get('worker_threads', [2]))} worker process(es)…"), flush=True)
        return start_gateway(self.gw(cfg), port=PORT, log_path=os.path.join(LOG_DIR, f"{name}.log"))

    def result_line(self, s: Dict[str, Any]) -> str:
        slo = s["slo_attainment_pct"]
        slo_txt = (self.term.green if slo >= 90 else self.term.red if slo < 50 else self.term.yellow)(
            f"{slo:.1f}% within SLO")
        pad = f" | padding {s['padding_waste_frac']:.0%}" if "padding_waste_frac" in s else ""
        return (f"{slo_txt} | p50 {fmt_ms(s['p50_ms'])} | p99 {fmt_ms(s['p99_ms'])} | "
                f"throughput {s['throughput_rps']:.1f} req/s | avg batch {s['avg_batch_size']:.1f}{pad}")

    def compare(self, rows: List[Tuple[str, Dict[str, Any]]], show_padding: bool) -> None:
        t = self.term
        print(t.bold("\nSide by side (same traffic, same seed):"))
        head = f"  {'':<16}{'within SLO':>11}{'p50':>9}{'p99':>9}{'throughput':>12}{'avg batch':>11}"
        if show_padding:
            head += f"{'padding':>9}"
        print(t.dim(head))
        for name, s in rows:
            line = (f"  {name:<16}{s['slo_attainment_pct']:>10.1f}%{fmt_ms(s['p50_ms']):>9}"
                    f"{fmt_ms(s['p99_ms']):>9}{s['throughput_rps']:>8.1f} r/s{s['avg_batch_size']:>11.1f}")
            if show_padding:
                line += f"{s.get('padding_waste_frac', 0):>9.0%}"
            print(line)

    async def ab(self, title: str, base_cfg: Dict[str, Any], variants: List[Tuple[str, Dict[str, Any]]],
                 load_cfg: Dict[str, Any], show_padding: bool, slug: str) -> List[Tuple[str, Dict[str, Any]]]:
        rows = []
        for i, (name, extra) in enumerate(variants):
            if i > 0:
                self.pause(f"Press Enter to run the same traffic with {name}…")
            proc = self.start({**base_cfg, **extra}, f"{slug}_{name}")
            try:
                res = await run_scenario(self.term, f"{title}: {name}",
                                         f"[{load_cfg['dataset']}, {load_cfg['base_rps']} req/s offered]",
                                         load_cfg, show_padding)
            finally:
                stop_gateway(proc)
            print(self.term.bold(f"\n{name}: ") + self.result_line(res["summary"]))
            rows.append((name, res["summary"]))
        return rows

    # ------------------------------------------------------------------------- scenarios
    async def hello(self) -> None:
        t = self.term
        self.heading("1 · Hello: the system answering requests",
                     "One worker process with 2 CPU threads, fixed batching (up to 8 requests, waiting at "
                     "most 20 ms for a batch to fill).")
        proc = self.start({"worker_threads": [2], "batching_strategy": "fixed",
                           "max_batch_size": 8, "max_wait_ms": 20.0}, "hello")
        try:
            async with httpx.AsyncClient(base_url=URL, timeout=30.0) as c:
                for _ in range(2):  # hidden warm-up: the first real inferences are slower (one-time init)
                    await c.post("/predict", json={"text": "warming up the model before the demo"})
                st = (await c.get("/status")).json()
                w = st["workers"][0]
                print(f"Worker ready: {w['id']}, {w['threads']} threads on cores {fmt_cores(w['cores'])}\n")
                for text in ["A wonderful, moving film with a brilliant cast.",
                             "Two hours of my life I will never get back.",
                             "The plot was predictable, but the acting saved it."]:
                    r = (await c.post("/predict", json={"text": text})).json()
                    print(f"  “{text}”\n     → {t.bold(r['label'])} ({r['score']:.2f})   "
                          f"latency {fmt_ms(r['latency_ms'])} (waited {fmt_ms(r['queue_ms'])} for a batch, "
                          f"model {fmt_ms(r['inference_ms'])}), batch size {r['batch_size']}")
                self.pause("Press Enter to send 16 requests at the same moment…")
                texts = [f"Review number {i}: " + ("great fun, loved it" if i % 2 else "dull and far too long")
                         for i in range(16)]
                rs = await asyncio.gather(*[c.post("/predict", json={"text": x}) for x in texts])
                sizes = [r.json()["batch_size"] for r in rs]
                lat = [r.json()["latency_ms"] for r in rs]
                batches: List[int] = []
                seen = 0
                for s in sorted(sizes, reverse=True):
                    if seen == 0:
                        batches.append(s)
                        seen = s
                    seen -= 1
                print(f"\n  16 requests sent at once were served in {len(batches)} batches of {batches} "
                      f"(the cap is 8).\n  Latency: {fmt_ms(min(lat))} to {fmt_ms(max(lat))}. "
                      "Requests in the second batch waited for the first to finish.")
        finally:
            stop_gateway(proc)

    async def batching(self) -> None:
        rate = round(0.8 * self.mixed_cap, 1)
        self.heading("2 · Batching: fixed vs length-aware on mixed text",
                     f"Half short SST-2 sentences, half long IMDb reviews, {rate} req/s (80% of one worker's "
                     "capacity), latency target 1 s.\nFixed batching pads every request to the longest one in "
                     "its batch; length-aware groups similar lengths. Watch the padding line and the queue.")
        self.pause()
        load = {"dataset": "mixed", "pattern": "random", "duration_s": self.dur(30),
                "base_rps": rate, "slo_latency_ms": 1000.0}
        base = {"worker_threads": [2], "max_batch_size": 8, "max_wait_ms": 25.0, "slo_latency_ms": 1000.0}
        rows = await self.ab("Batching", base, [("fixed", {"batching_strategy": "fixed"}),
                                                ("length_aware", {"batching_strategy": "length_aware"})],
                             load, True, "batching")
        self.compare(rows, True)
        f, la = rows[0][1], rows[1][1]
        print(f"\nTakeaway: padding wasted {f['padding_waste_frac']:.0%} of the work with fixed batching vs "
              f"{la['padding_waste_frac']:.0%} with length-aware; {la['slo_attainment_pct']:.0f}% vs "
              f"{f['slo_attainment_pct']:.0f}% of requests met the 1 s target.")

    async def balancing(self) -> None:
        threads = [int(x) for x in self.args.balancing_threads.split(",")]
        rate = round(self.args.balancing_load * self.sst2_cap, 1)
        self.heading("3 · Load balancing with unequal workers",
                     f"Three workers with {threads} threads (each on its own cores), SST-2 at {rate} req/s, "
                     "latency target 250 ms.\nRound robin sends each worker the same share; JSQ sends each "
                     "request to the worker with the shortest queue. Watch the slowest worker's bar.")
        self.pause()
        load = {"dataset": "sst2", "pattern": "random", "duration_s": self.dur(30),
                "base_rps": rate, "slo_latency_ms": 250.0}
        base = {"worker_threads": threads, "batching_strategy": "fixed", "max_batch_size": 4,
                "max_wait_ms": 15.0, "slo_latency_ms": 250.0}
        rows = await self.ab("Load balancing", base, [("round_robin", {"load_balancer": "round_robin"}),
                                                      ("jsq", {"load_balancer": "jsq"})],
                             load, False, "balancing")
        self.compare(rows, False)
        rr, jsq = rows[0][1], rows[1][1]
        print(f"\nTakeaway: JSQ kept {jsq['slo_attainment_pct']:.0f}% of requests within 250 ms vs "
              f"{rr['slo_attainment_pct']:.0f}% for round robin (p99 {fmt_ms(jsq['p99_ms'])} vs "
              f"{fmt_ms(rr['p99_ms'])}).")

    async def autoscale(self) -> None:
        base, burst = round(0.3 * self.sst2_cap, 1), round(1.6 * self.sst2_cap, 1)
        duration = self.dur(75)
        self.heading("4 · Autoscaling under a traffic spike",
                     f"Starts with 1 worker. Traffic: {base} req/s, then a spike to {burst} req/s from "
                     f"{0.3 * duration:.0f} s to {0.7 * duration:.0f} s, then back down.\nThe autoscaler adds a "
                     "worker when the queue or p95 latency is high (at most one per 8 s), and removes one when "
                     "both are low. New workers need a few seconds to load the model.")
        self.pause()
        cfg = {"worker_threads": [2], "default_worker_threads": 2, "load_balancer": "jsq",
               "batching_strategy": "adaptive", "max_batch_size": 16, "max_wait_ms": 20.0,
               "slo_latency_ms": 250.0, "autoscaler_enabled": True, "min_workers": 1, "max_workers": 4,
               "scale_up_queue_threshold": 10, "scale_down_queue_threshold": 2,
               "scale_up_latency_ms": 200.0, "cooldown_s": 8.0}
        load = {"dataset": "sst2", "pattern": "bursty", "duration_s": duration, "base_rps": base,
                "burst_rps": burst, "slo_latency_ms": 250.0}
        proc = self.start(cfg, "autoscale")
        try:
            res = await run_scenario(self.term, "Autoscaling 1 → 4 workers",
                                     f"[sst2, {base} → {burst} → {base} req/s]", load, False)
        finally:
            stop_gateway(proc)
        s = res["summary"]
        print(self.term.bold("\nautoscaled: ") + self.result_line(s))
        ev = res.get("gateway_metrics", {}).get("scaling_events", [])
        ups = sum(e["action"] == "scale_up" for e in ev)
        downs = len(ev) - ups
        print(f"\nTakeaway: the autoscaler added {ups} and removed {downs} worker(s) during the run. In the "
              "full experiment this kept 77% of requests within 250 ms, vs 11% with one fixed worker and "
              "100% with four always-on workers, at about half the cost of the four.")


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", choices=["hello", "batching", "balancing", "autoscale", "all"])
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--duration-scale", type=float, default=1.0)
    p.add_argument("--worker-cpus", default=os.environ.get("WORKER_CPUS"))
    p.add_argument("--gateway-cpus", default=os.environ.get("GATEWAY_CPUS"))
    p.add_argument("--balancing-threads", default="4,2,1",
                   help="threads per worker in the balancing scenario (needs that many free cores)")
    p.add_argument("--balancing-load", type=float, default=1.5,
                   help="offered load as a multiple of one 2-thread worker's capacity")
    p.add_argument("--sst2-capacity-rps", type=float, default=None)
    p.add_argument("--mixed-capacity-rps", type=float, default=None)
    p.add_argument("--model", default=None)
    args = p.parse_args()
    if not sys.stdout.isatty():
        args.plain = True

    demo = Demo(args)
    order = ["hello", "batching", "balancing", "autoscale"] if args.scenario == "all" else [args.scenario]
    for i, name in enumerate(order):
        if i > 0:
            demo.pause(f"Press Enter for the next part ({name})…")
        await getattr(demo, name)()
    print(demo.term.dim("\nDemo finished. Gateway logs: results/demo_logs/"))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped. (Any running gateway is shut down by its finally block; if one lingers: "
              "pkill -f gateway.py)")
