# What can a client learn from live residency?

Four clients share a Muse server. An artist requests images, a narrator
requests speech, an editor requests transcription and an indexer requests
embeddings. The indexer can use either of two explicitly acceptable
implementations. The server runs the same LRU policy in every replay.

In this workload, **the client with advance knowledge did best**. Choosing
CPU embeddings throughout avoided every reload. Choosing from a live
snapshot usually achieved that result, but a client that went first could
use space that a later image request needed. The server had no information
about that future request.

## Reproduce

From the repository root with the server and test dependencies installed,
run the following commands.

```bash
python -m scripts.bench.bench_agents --orders
python -m pytest -q tests/scripts/test_bench_agents.py
```

The replay sends HTTP requests in process through Muse's gateway, queue
gates and load director. A temporary catalog, synthetic memory readings
and worker stubs replace real models. The workers accept routing payloads
without decoding media. Status includes synthetic timing observations for
each model from a prior batch. Each load releases exactly the size charged
on eviction. The tests also exercise overlapping HTTP requests, live
changes in external memory use, worker sharing and the idle clock.

The pool has 10 GiB of usable GPU memory and 6 GiB of usable CPU memory
after headroom. Voice and transcription start warm. A reload is a load
of a model seen before, including these two. Modeled service time sums
load and forward durations for completed calls. It excludes probe latency,
queue time, overlap and initial warmup. **All costs below are inputs to the
simulation.** They do not estimate throughput or quality on a particular GPU.

| Model | Pool | GiB | Load (s) | Forward (ms) |
|---|---|---:|---:|---:|
| Voice | GPU | 2 | 15 | 200 |
| Transcription | GPU | 1 | 5 | 100 |
| Draft image | GPU | 6 | 9 | 500 |
| Final image | GPU | 9 | 19 | 1,500 |
| GPU embedding | GPU | 4 | 5 | 20 |
| CPU embedding | CPU | 1 | 1 | 100 |
| Alternate voice | CPU | 1 | 4 | 150 |

## Same work, different client information

Each of the 24 possible orders of four clients repeats four times. Every
run completes all 16 jobs. Fixed clients select one embedding backend in
advance. The status client reads `/status?recent=0` before each call. It
filters by the caller's accepted models and forward-time limit, then uses
a resident or loading option, then one that fits without eviction. It
breaks ties in the caller's order, with GPU embeddings first. These rules
live in the benchmark client.

| Client | Reloads (min / median / max) | Evictions (min / median / max) | Modeled seconds (min / median / max) |
|---|---:|---:|---:|
| Fixed GPU | 12 / 12.5 / 14 | 13 / 14 / 15 | 119.28 / 121.78 / 139.28 |
| Fixed CPU | 0 / 0 / 0 | 0 / 0 / 0 | 13.60 / 13.60 / 13.60 |
| Live status | 0 / 0 / 2 | 0 / 0.5 / 3 | 13.60 / 16.06 / 38.52 |

The three non-embedding models total 9 GiB on the GPU. A 4 GiB embedding
model cannot join them. A 1 GiB CPU model fits in the other pool. A client
that sees only the speech models initially can fit either option. CPU
capacity and output equivalence are assumptions of this workload.

## When the client's constraints change

For the order image, embedding, speech, transcription repeated four times,
the fixed GPU client incurs 14 reloads and the status client incurs zero.
At a 40 ms embedding forward limit, the 100 ms CPU path is ineligible.
Both clients then incur 14 reloads and 139.28 modeled seconds. Grouping
the same independent jobs by model reduces that to 2 reloads and 37.28
seconds without a backend substitution. Reordering is an option only
when the caller knows the jobs are independent.

A smaller workload of image, speech and transcription fits throughout.
Both clients incur one initial image load, zero reloads and 11.40 modeled
seconds. In a separate case the narrator requires a specific alternate
voice. Both clients use it even when another voice is warm and has a
favorable operator note.

## Residency pins before removal

The pre-removal comparison used the same staged gateway and director
with pins on neither model, voice alone, or both warm speech models.
The following results are historical. The current harness has no pin API.

| Workload | No pins | Voice pinned | Both pinned |
|---|---:|---:|---:|
| Fixed GPU, interleaved, reloads | 14 | 10 | 6 |
| Status, flexible embeddings, reloads | 0 | 0 | 0 |
| Fixed GPU, grouped, reloads | 2 | 1 | 0 |
| Shift to final images, completed | 7/7 | 4/7 | 4/7 |

Pins helped repeated constrained GPU work. They also outlived that
workload. After one mixed round, the artist asked for three final images.
The 9 GiB model and pinned 2 GiB voice could not share the 10 GiB pool.
Every final call returned 503. Releasing the pins at the workload boundary
restored 7/7 completions. In a separate replay with only live free memory
and no configured budget, the director evicted the draft before it could
discover that the pinned voice still prevented the load.

The cost here was retaining state across a workload change. With pins
removed, warmup loads a model once. After that, active use, shared worker
state, admission pressure and the idle clock determine residency. A
different service can still face memory pressure until Muse releases
memory. Muse cannot observe another service's future allocation requests.
