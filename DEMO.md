# Live demo guide

`demo.py` runs the real system on your machine and shows a live terminal dashboard: requests
arriving, per-worker queues, batch sizes, latency against the target, and autoscaler decisions.
Four short parts, about **6 minutes of runtime** (8–10 minutes with talking).

| Part | Command | Runtime | What the audience sees |
|---|---|---|---|
| 1. Hello | `python demo.py hello` | ~30 s | real classifications; 16 simultaneous requests served as 2 batches of 8 |
| 2. Batching | `python demo.py batching` | ~2 min | fixed batching wasting most of its compute on padding and falling behind; length-aware keeping up |
| 3. Load balancing | `python demo.py balancing` | ~1.5 min | round robin piling a queue on the slow worker; JSQ keeping all queues short |
| 4. Autoscaling | `python demo.py autoscale` | ~1.5 min | a traffic spike, workers being added one by one, the queue draining, then scale-down |
| All four | `python demo.py all` | ~6 min | pauses for Enter between parts, so you control the pace |

---

## Before the demo (do this 10 minutes ahead)

```bash
conda activate AI
cd ~/coding/cs532-model-serving          # or wherever your clone is
git pull
ls results/capacity.json                 # must exist; if not: python profile_model.py --threads 2 --cpus 12-19
export WORKER_CPUS=12-19 GATEWAY_CPUS=0-11
python demo.py hello --no-pause          # 30-second smoke test
```

- **Laptop:** plugged in, and close the browser and other heavy apps (they steal CPU from the demo).
- **Terminal:** at least 100 columns × 30 rows, and a **large font** (Ctrl + a few times) so the back
  row can read it. Dark background works best with the colours.
- **Rehearse once** at half speed: `python demo.py all --duration-scale 0.5 --no-pause` (~3 min).

> **Gotcha:** the scenarios use `results/capacity.json` from *this* machine to set traffic rates.
> On a different laptop, profile it first (`python profile_model.py --threads 2 --cpus <cores>`),
> or parts 2–4 will be too light or too heavy.

> **Gotcha:** part 3 needs 4 + 2 + 1 = 7 free cores for its workers. On a smaller machine use
> `python demo.py balancing --balancing-threads 2,1,1`.

---

## Talk track

### Part 1 · Hello (~1 min)

**Before:** "This is our serving gateway with one DistilBERT worker on 2 CPU cores. Requests come in
over HTTP; the gateway batches them and sends each batch to a worker process."

**During:** point at the three answers: label, confidence, and the latency split into *waiting for
a batch* (≈20 ms, the batching timeout) and *model time*. Then press Enter for the 16 simultaneous
requests: "16 at once became exactly two batches of 8, our batch cap, and the second batch had to
wait for the first."

### Part 2 · Batching on mixed text (~2.5 min)

**Before:** "Half the requests are short one-sentence reviews from SST-2, half are long IMDb reviews.
A batch is padded to its longest member, so mixing them wastes work. First, plain fixed batching."

**During `fixed`:** point at the **padding** line (it goes red, typically 50–65% wasted) and the
**queue bar growing**. "Batches fill up with long reviews, each takes seconds, more requests pile
up, so the next batch is full again: it can't climb out."

**During `length_aware`:** "Same traffic, same random seed, but requests are grouped by length."
Point at padding (green, low single digits to ~20%) and the queue staying short.

**After:** read the side-by-side table. In our full experiment at this load: fixed met the 1 s target
for **0%** of requests vs **84%** for length-aware, with padding **64% vs 7%**. One honest twist: no
batching at all did best (94%), because on CPU, batching long texts gives no speed-up.

### Part 3 · Load balancing (~2 min)

**Before:** "Three workers of different sizes: 4, 2 and 1 CPU threads. Round robin gives each the
same share; JSQ sends each request to whoever has the shortest queue."

**During `round_robin`:** point at the **1-thread worker's bar growing** while the big worker's
bar stays near zero. "A third of the traffic goes to the slowest worker, which can't keep up."

**During `jsq`:** "All bars stay short; the big worker simply takes more."

**After:** full-experiment numbers at this load: JSQ **98.8%** within 250 ms vs **68.7%** for round
robin; p99 **0.25 s vs 3 s**. Power-of-two choices (not shown) was within a point of JSQ.

### Part 4 · Autoscaling (~2 min)

**Before:** "One worker, then a spike to about 1.6× what one worker can handle. The autoscaler adds a
worker when the queue or latency is high, at most one every 8 seconds, and removes one when it's quiet."

**During:** when the spike hits, point at the **queue growing** and p95 turning red; then the
**autoscaler events** and new workers showing *loading model…* for ~6 s before they help; the queue
draining; after the spike, workers being **removed**.

**After:** "Full experiment: autoscaling kept **77%** of requests within 250 ms versus **11%** for one
fixed worker and **100%** for four always-on workers, at about **half the cost** of the four. What
holds it back is reaction time: detection, plus ~6 s to load the model, plus the cooldown."

---

## Likely questions (short answers)

| Question | Answer |
|---|---|
| Why doesn't batching help more? | On CPU, one sentence already gives the matrix multiplications one row per token, so batching adds little, while padding adds waste. On GPUs it's the opposite. Our profile: batch 2 is the sweet spot for short text, and long text gets *slower* with batching. |
| What is adaptive batching? | Clipper-style AIMD: grow the batch by one while a batch processes within budget (half the SLO), shrink by 10% when it doesn't. It settled at ~3.7 on its own, next to our hand-tuned best of 4. |
| How do you measure latency? | Open loop: requests are sent on a fixed random schedule whether or not the server keeps up, and latency is measured from the *scheduled* send time, so queueing can't hide. |
| Why does round robin score higher past capacity? | JSQ uses every worker fully and spreads the delay, so almost everyone is a bit late; round robin gives up on the slow worker's share and the rest stay on time. JSQ actually served more requests (80 vs 65 req/s). Past capacity you need admission control, not a better router. |
| Why pin workers to efficiency cores? | This laptop mixes fast and slow core types, and hyperthreads share a core. Pinning every worker to the 8 identical efficiency cores makes "1, 2, 4 threads" mean exactly that. |
| Is it reproducible? | 177 runs: 59 settings × 3 repeats, fresh gateway each time, repeats interleaved and shuffled, same random arrivals for every strategy within a repeat. |

---

## Recording a backup video (recommended)

Record the demo once the day before, so a live problem doesn't sink the presentation.

- **Terminal only, crisp and tiny files:** `sudo pacman -S asciinema`, then
  `asciinema rec demo.cast -c "python demo.py all --no-pause"`; play back with `asciinema play demo.cast`.
- **Whole screen with voice:** OBS Studio (`sudo pacman -S obs-studio`): add a screen-capture
  source and your microphone, then *Start Recording*.

Use `--no-pause` for recordings so it runs straight through.

## If something goes wrong live

| Symptom | Fix |
|---|---|
| `address already in use` / a gateway left over | `pkill -f gateway.py`, then rerun the part |
| A part looks wrong or hangs | Ctrl-C, `pkill -f gateway.py`, skip to the next part; show that result from the README plots instead |
| No capacity numbers | `python profile_model.py --threads 2 --cpus 12-19` (≈5 min) |
| Dashboard looks garbled | enlarge the terminal (≥ 100 × 30) or add `--plain` |
| Need it shorter | `--duration-scale 0.5` halves every traffic phase |

Gateway logs for each part are in `results/demo_logs/`.
