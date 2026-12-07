import argparse
import asyncio
import json
import os
import random
import time
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pandas as pd


def load_texts(dataset_name: str, max_samples: int = 1000, seed: int = 42) -> List[str]:
    """Loads text samples from SST-2, IMDb, or a 50/50 mixed pool.

    Note: the SST-2 validation split has only 872 sentences, so "sst2" returns 872 texts and
    requests cycle through them (fine for serving; mention it in the report).
    """
    from datasets import load_dataset  # imported lazily so the module works without `datasets`

    rng = random.Random(seed)

    if dataset_name == "sst2":
        # FIX: newer huggingface_hub rejects bare names like "glue"; use the namespaced repo
        ds = load_dataset("nyu-mll/glue", "sst2", split="validation")
        texts = [row["sentence"] for row in ds][:max_samples]
    elif dataset_name == "imdb":
        ds = load_dataset("stanfordnlp/imdb", split="test")
        indices = rng.sample(range(len(ds)), min(max_samples, len(ds)))
        texts = [ds[i]["text"] for i in indices]
    elif dataset_name == "mixed":
        half = max_samples // 2
        sst2 = load_texts("sst2", max_samples=half, seed=seed)
        imdb = load_texts("imdb", max_samples=half, seed=seed)
        texts = sst2 + imdb
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 'sst2', 'imdb', or 'mixed'.")

    rng.shuffle(texts)
    return texts


def generate_arrival_times(
    pattern: str,
    duration_s: float,
    base_rps: float,
    burst_rps: Optional[float] = None,
    azure_csv: Optional[str] = None,
    seed: int = 42,
    azure_source_window_s: float = 1800.0,
    azure_offset_s: Optional[float] = None,
) -> List[float]:
    """Generates relative arrival timestamps (in seconds) for open-loop traffic."""
    rng = random.Random(seed)
    arrivals: List[float] = []

    if pattern == "constant":
        interval = 1.0 / base_rps
        t = 0.0
        while t < duration_s:
            arrivals.append(t)
            t += interval

    elif pattern == "random":
        # Poisson process (exponential inter-arrival times)
        t = 0.0
        while t < duration_s:
            t += rng.expovariate(base_rps)
            if t < duration_s:
                arrivals.append(t)

    elif pattern == "bursty":
        # 3 phases: low baseline -> high burst -> low baseline
        spike_rps = burst_rps if burst_rps is not None else base_rps * 4.0
        p1_end = duration_s * 0.30
        p2_end = duration_s * 0.70
        t = 0.0
        while t < duration_s:
            rate = spike_rps if (p1_end <= t < p2_end) else base_rps
            t += rng.expovariate(rate)
            if t < duration_s:
                arrivals.append(t)

    elif pattern == "azure":
        arrivals = _load_azure_arrivals(
            azure_csv, duration_s, target_avg_rps=base_rps, seed=seed,
            source_window_s=azure_source_window_s, offset_s=azure_offset_s,
        )

    else:
        raise ValueError(f"Unknown traffic pattern: {pattern}")

    return arrivals


def _load_azure_arrivals(
    csv_path: Optional[str],
    duration_s: float,
    target_avg_rps: float,
    seed: int = 42,
    source_window_s: float = 1800.0,
    offset_s: Optional[float] = None,
    bin_s: float = 1.0,
) -> List[float]:
    """
    Replays the *shape* of the Azure Functions 2021 trace at a rate our CPU pool can serve.
    Schema (AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt): app, func, end_timestamp, duration.

    FIX vs. the old version:
      * Old: took a raw 60 s slice and thinned it by index. A 60 s slice has almost no
        minute-scale burst structure, and if it held fewer invocations than duration*rps it was
        silently replayed at a LOWER rate than requested (it could only thin, never add).
      * New: take a longer source window (default 30 min), time-compress it into duration_s,
        bin it, rescale per-bin rates so the mean equals target_avg_rps, and draw Poisson
        arrivals per bin. Burst shape is preserved and the average rate is what you asked for.
      * If offset_s is None, picks the non-overlapping source window with the highest
        peak-to-mean ratio (the burstiest), which is what an autoscaling experiment wants.
        Report the chosen offset (printed to stdout) so the run is reproducible.
    """
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Azure trace CSV not found at '{csv_path}'. "
            "Download AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar from "
            "github.com/Azure/AzurePublicDataset, extract the .txt into data/ "
            "and pass --azure-csv data/<filename>."
        )

    df = pd.read_csv(csv_path, usecols=["end_timestamp", "duration"])
    start_ts = np.sort((df["end_timestamp"] - df["duration"]).to_numpy())
    start_ts = start_ts - start_ts[0]  # Normalize to t=0

    n_bins = max(1, int(round(duration_s / bin_s)))
    src_bin = source_window_s / n_bins  # seconds of source trace per output bin

    if offset_s is None:
        best_ratio, offset_s = -1.0, 0.0
        n_windows = int(start_ts[-1] // source_window_s)
        for k in range(max(1, n_windows)):
            lo = k * source_window_s
            counts, _ = np.histogram(start_ts, bins=n_bins, range=(lo, lo + source_window_s))
            if counts.mean() > 0 and counts.max() / counts.mean() > best_ratio:
                best_ratio, offset_s = counts.max() / counts.mean(), lo
        print(f"[azure] using source window offset={offset_s:.0f}s "
              f"(peak/mean={best_ratio:.2f}), {source_window_s:.0f}s -> {duration_s:.0f}s")

    counts, _ = np.histogram(start_ts, bins=n_bins, range=(offset_s, offset_s + source_window_s))
    if counts.sum() == 0:
        raise ValueError("Selected Azure trace window contains no invocations.")

    # Per-bin rate with the trace's shape, rescaled so the mean rate equals target_avg_rps
    rates = counts / counts.mean() * target_avg_rps
    np_rng = np.random.default_rng(seed)
    arrivals: List[float] = []
    for i, rate in enumerate(rates):
        n = np_rng.poisson(rate * bin_s)
        arrivals.extend((i * bin_s + np_rng.uniform(0.0, bin_s, size=n)).tolist())
    arrivals.sort()
    return arrivals


async def _with_retries(call, gateway_url: str, attempts: int = 4) -> httpx.Response:
    """Control-plane request (/metrics, /metrics/reset) on a fresh client, retried on transport
    errors. NEW: one dropped connection used to abort the whole multi-hour suite."""
    last_exc: Optional[Exception] = None
    for i in range(attempts):
        try:
            async with httpx.AsyncClient(base_url=gateway_url, timeout=30.0) as c:
                return await call(c)
        except httpx.TransportError as exc:
            last_exc = exc
            await asyncio.sleep(0.5 * (i + 1))
    raise RuntimeError(f"gateway control request failed {attempts}x: {last_exc!r}")


def summarize(
    records: List[Dict[str, Any]],
    slo_latency_ms: float,
    window_s: float,
    warmup_s: float = 0.0,
) -> Dict[str, Any]:
    """Aggregate per-request records. Requests scheduled during warmup are excluded."""
    measured = [r for r in records if r["scheduled_s"] >= warmup_s]
    ok = [r for r in measured if r["ok"]]
    lat = [r["latency_ms"] for r in ok]
    slo_hits = sum(1 for r in ok if r["latency_ms"] <= slo_latency_ms)
    span = max(1e-9, window_s - warmup_s)
    pct = lambda q: round(float(np.percentile(lat, q)), 2) if lat else 0.0  # noqa: E731
    # Throughput = successful COMPLETIONS inside the measurement window per second. In an
    # open-loop test this tracks offered load until saturation, then flattens at capacity.
    completed_in_window = sum(
        1 for r in records
        if r["ok"] and warmup_s <= r["scheduled_s"] + r["latency_ms"] / 1000.0 < window_s
    )
    return {
        "total_requests": len(measured),
        "successful_requests": len(ok),
        "errors": len(measured) - len(ok),
        "offered_rps": round(len(measured) / span, 2),
        "throughput_rps": round(completed_in_window / span, 2),
        # NEW: goodput = requests that met the SLO per second (the metric that ranks strategies)
        "goodput_rps": round(slo_hits / span, 2),
        "p50_ms": pct(50),
        "p95_ms": pct(95),
        "p99_ms": pct(99),
        "mean_queue_ms": round(float(np.mean([r["queue_ms"] for r in ok])), 2) if ok else 0.0,
        "mean_inference_ms": round(float(np.mean([r["inference_ms"] for r in ok])), 2) if ok else 0.0,
        # FIX: failed/timed-out requests count as SLO misses (they used to be dropped from the
        # denominator, which INFLATED SLO attainment exactly when the system was overloaded)
        "slo_attainment_pct": round(slo_hits / len(measured) * 100.0, 2) if measured else 0.0,
        "avg_batch_size": round(float(np.mean([r["batch_size"] for r in ok])), 2) if ok else 0.0,
        "max_send_lag_ms": round(max((r["send_lag_ms"] for r in measured), default=0.0), 2),
    }


async def run_load_test(
    gateway_url: str,
    dataset: str = "sst2",
    pattern: str = "constant",
    duration_s: float = 30.0,
    base_rps: float = 10.0,
    burst_rps: Optional[float] = None,
    slo_latency_ms: float = 250.0,
    azure_csv: Optional[str] = None,
    seed: int = 42,
    warmup_s: float = 2.0,
    azure_source_window_s: float = 1800.0,
    azure_offset_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Runs an open-loop load test against the FastAPI gateway and collects telemetry."""
    texts = load_texts(dataset, max_samples=1000, seed=seed)
    arrivals = generate_arrival_times(
        pattern=pattern,
        duration_s=duration_s,
        base_rps=base_rps,
        burst_rps=burst_rps,
        azure_csv=azure_csv,
        seed=seed,
        azure_source_window_s=azure_source_window_s,
        azure_offset_s=azure_offset_s,
    )

    # keepalive_expiry < the gateway's timeout_keep_alive (30 s): the client drops idle connections
    # first, so it never reuses one the server is closing
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=256, keepalive_expiry=2.0)
    records: List[Dict[str, Any]] = []

    async with httpx.AsyncClient(base_url=gateway_url, limits=limits, timeout=90.0) as client:
        # Reset gateway counters before test starts
        await _with_retries(lambda c: c.post("/metrics/reset"), gateway_url)

        t0 = time.perf_counter()

        async def _send_one(req_idx: int, scheduled_t: float, text: str) -> None:
            delay = scheduled_t - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)

            # FIX: measure latency from the SCHEDULED send time. If the client event loop falls
            # behind (many concurrent tasks), measuring from the actual send hides that delay
            # (coordinated omission). send_lag_ms tells you if the load generator is a bottleneck.
            scheduled_abs = t0 + scheduled_t
            send_lag_ms = max(0.0, (time.perf_counter() - scheduled_abs) * 1000.0)
            rec: Dict[str, Any] = {
                "req_idx": req_idx,
                "scheduled_s": round(scheduled_t, 4),
                "send_lag_ms": round(send_lag_ms, 2),
                "text_len": len(text),
            }
            try:
                resp = await client.post("/predict", json={"text": text})
                rec["latency_ms"] = round((time.perf_counter() - scheduled_abs) * 1000.0, 2)
                if resp.status_code == 200:
                    body = resp.json()
                    rec.update({
                        "ok": True,
                        "server_latency_ms": body["latency_ms"],
                        "queue_ms": body["queue_ms"],
                        "inference_ms": body["inference_ms"],
                        "batch_size": body["batch_size"],
                        "worker_id": body["worker_id"],
                    })
                else:
                    rec.update({"ok": False, "status": resp.status_code})
            except Exception as exc:  # noqa: BLE001
                rec["latency_ms"] = round((time.perf_counter() - scheduled_abs) * 1000.0, 2)
                rec.update({"ok": False, "status": type(exc).__name__})
            records.append(rec)

        tasks = [
            asyncio.create_task(_send_one(i, arr_t, texts[i % len(texts)]))
            for i, arr_t in enumerate(arrivals)
        ]
        await asyncio.gather(*tasks)
        total_elapsed_s = time.perf_counter() - t0

    # Fetch server-side CPU, cost, and autoscaling metrics on a FRESH connection, with retries
    metrics_resp = await _with_retries(lambda c: c.get("/metrics"), gateway_url)
    gateway_metrics = metrics_resp.json() if metrics_resp.status_code == 200 else {}

    summary = summarize(records, slo_latency_ms, window_s=duration_s, warmup_s=warmup_s)
    cpu_core_s = gateway_metrics.get("cpu_core_seconds", 0.0)
    total_ok = summary["successful_requests"]
    summary.update({
        "dataset": dataset,
        "pattern": pattern,
        "duration_s": round(total_elapsed_s, 2),
        "cpu_core_seconds": cpu_core_s,
        "cpu_used_core_seconds": gateway_metrics.get("cpu_used_core_seconds", 0.0),
        "cpu_core_seconds_per_1k_req": round(cpu_core_s / total_ok * 1000.0, 2) if total_ok else 0.0,
    })
    # Token-weighted padding waste: [PAD] slots / all computed token slots, over all batches
    batches = [b for b in gateway_metrics.get("batches", []) if b.get("padded_len")]
    slots = sum(b["padded_len"] * b["batch_size"] for b in batches)
    wasted = sum(b["padding_frac"] * b["padded_len"] * b["batch_size"] for b in batches)
    summary["padding_waste_frac"] = round(wasted / slots, 4) if slots else 0.0

    return {
        "summary": summary,
        "requests": records,
        "gateway_metrics": gateway_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open-loop load generator for DistilBERT gateway")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", choices=["sst2", "imdb", "mixed"], default="sst2")
    parser.add_argument("--pattern", choices=["constant", "random", "bursty", "azure"], default="constant")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--rps", type=float, default=8.0)
    parser.add_argument("--burst-rps", type=float, default=None)
    parser.add_argument("--slo-ms", type=float, default=250.0)
    parser.add_argument("--azure-csv", default=None)
    args = parser.parse_args()

    result = asyncio.run(
        run_load_test(
            gateway_url=args.url,
            dataset=args.dataset,
            pattern=args.pattern,
            duration_s=args.duration,
            base_rps=args.rps,
            burst_rps=args.burst_rps,
            slo_latency_ms=args.slo_ms,
            azure_csv=args.azure_csv,
        )
    )
    print(json.dumps(result["summary"], indent=2))
