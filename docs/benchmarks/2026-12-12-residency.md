# Choosing an eviction policy for mixed workloads

Run `python -m scripts.bench.bench_residency` from the repository root.
The replay uses Muse's load director with synthetic workers and exact
memory release. It needs no model files, server or GPU. Each policy gets
the same requests in the same order, starting empty. Each request finishes
before the next begins. RAM and simulated VRAM runs gave identical results.

The pool holds 11 GiB with 1 GiB reserved. Each trace first requests
speech (1 GiB), embeddings (1), vision (2) and text (6). The last column
sums the sizes of all loaded models across the trace, including initial
loads. It estimates reload work. Peak accounted residency was 10 GiB in
every run.

| Subsequent requests | Policy | Loads | Reloads | Unloads | GiB loaded |
|---|---|---:|---:|---:|---:|
| Repeat the initial four | Both | 4 | 0 | 0 | 10 |
| Image (4 GiB), speech, embeddings, vision | LRU | 8 | 3 | 4 | 18 |
| Same | Fewest | 5 | 0 | 1 | 14 |
| Image, text, repeated three times | LRU | 5 | 0 | 3 | 14 |
| Same | Fewest | 10 | 5 | 6 | 40 |
| Video (8 GiB), speech, embeddings, video | LRU | 7 | 2 | 4 | 20 |
| Same | Fewest | 5 | 0 | 2 | 18 |

**Why keep LRU as the default?** The image and text models fit together.
LRU frees the three older models once and keeps both large models ready.
`fewest` first unloads text, so repeated switches between image and text
force another load each time. The opposite choice pays off when the
small models are requested again.

Use these traces to understand selection order. Actual load times depend
on model files, shared weights, device placement and competing requests.
The replay measures neither inference latency nor physical VRAM.

## Checking real worker reuse

An isolated CPU server ran the eight-request small-model reuse trace
over HTTP. Five tiny test backends in one Python environment logged
each construction and close. The sizes above were accounting inputs.
The counts below exclude server shutdown. Both runs used the new
scheduler, first with the original restart behavior, then with in-place
loading for that same environment.

| Policy | Constructions before → after | Closes before → after |
|---|---:|---:|
| LRU | 21 → 8 | 17 → 4 |
| Fewest | 14 → 5 | 10 → 1 |

Restarting the shared process to add one model had reloaded all its
neighbors. With in-place loading, each cold admission built one backend.
As a separate check during each trace, an active text request kept a
5 GiB image request queued. Pinning text made a fit impossible. The
image request returned 503 and all four residents stayed loaded.
In a second check a 4 GiB image request resumed successfully once
the shared worker finished serving text.

With one virtual environment per model, the same trace started eight
worker processes under LRU and five under `fewest`. In this layout
the difference comes entirely from the eviction order.

## CPU memory and gateway overhead

Local measurements compared fresh Python 3.12 processes at `c9f32f9`
and with these changes. The first two rows show supervisor RSS. The
rest show additional Python allocations measured with `tracemalloc`,
excluding prebuilt inputs. Each row measures one stage independently.

| Stage | Before (MiB) | After (MiB) |
|---|---:|---:|
| Empty CPU catalog validation | 557.9 | 89.7 |
| Same supervisor after 101 automatic device checks | 557.9 | 109.0 |
| 16 MiB body in 64 chunks, retained after reading | 48.01 | 16.01 |
| 16 MiB multipart file, peak during model lookup | 48.36 | 16.01 |
| Disk-backed 2 MiB document, peak read with 50 MiB cap | 50.39 | 2.40 |
| Disk-backed 32 MiB recording, peak before decoding | 50.00 | 2.02 |
| 60 seconds of stereo float32 at 48 kHz, peak WAV encoding | 54.93 | 12.61 |
| 48 RGBA frames at 640 × 480, peak RGB conversion | 43.08 | 1.77 |

The supervisor's device check can briefly use additional memory in a
child process. The gateway skipped writing the multipart file to disk.
File-based audio decoders still use a private temporary file. WAV bytes
and RGB frame hashes matched across versions. The video measurement used
a hash sink to isolate conversion from FFmpeg. Separate H.264 and VP9
encodes each produced four frames at 8 fps. With VP9 deliberately
unavailable the VP8 fallback preserved all four frames.

With a fixed-response loopback worker and 49 catalog entries, median
gateway CPU time per request fell from 14.31 to 3.98 ms sequentially and
from 12.75 to 2.78 ms at concurrency eight. These are local measurements
from four alternating runs of 64 requests per setting, excluding model
inference. The numbers depend on the host and installed libraries.
