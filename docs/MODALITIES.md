# Modality notes

Use the [route index](../README.md#http-endpoints) to find the HTTP path.
For the models and examples available on your gateway, read
`/llms-full.txt?modality=<tag>` or the [capabilities document](AGENT_DISCOVERY.md).
The notes below describe the implementations and their input constraints.
For a new wire format, see [adding a modality](#adding-a-modality).

## Speech and transcription

Speech `timestamps: true` returns JSON with the audio and its SHA-256, one
entry per whitespace-separated written word, and native timing provenance.
Words without native measurements have `measured: false`; no silent timing
fallback is presented as measured. `pronunciations` keeps respellings or IPA
separate from display text. Kokoro native times come from its English pipeline
(`lang_code`, always "a" in muse today), so non-English voices get timings from
English G2P; models without native timings and streaming timestamps return 400. Legacy
`align` / `X-Alignment` remains Soprano paragraph timing. `stream: true`
returns base64 PCM16 SSE chunks, so it rejects `response_format: opus` (400
`format_not_streamable`) and `align` (400 `alignment_not_streamable`) instead
of dropping them. Speech and chat streaming share
`muse.modalities._common.streaming.threaded_sse_response`, which starts
the producer thread on the body's first iteration and, from the response's
own `__call__`, always sets the cancel flag and closes the generator when
the response ends (sse_starlette leaves a generator paused at `yield` when
the client leaves mid-send, and would otherwise rely on GC). A body that
never started still runs `on_finish`, which closes chat's decoded images. Qwen3-ASR returns
transcripts only: word timestamps and segment formats (`verbose_json`, `srt`,
`vtt`) return 400; use `/v1/audio/alignments`. Translation is unsupported.
Qwen3-ASR validates `language` before decoding and decodes at most
`limits.asr_max_duration_seconds` (`MUSE_ASR_MAX_DURATION_SECONDS`, default
600 s); longer audio returns 413 (it used to inherit alignment's 300 s
default silently).
For pronunciation checks omit `prompt`, whose context biases the listener.

Speech `speed` takes effect only on models with `supports_speed: true`
(Kokoro). OpenAI lets a model ignore `speed`, so muse reports rather than
refuses: other models synthesize at 1.0, `X-Muse-Speed` states the speed
used, and `X-Muse-Ignored: speed` names the ignored field. With
`timestamps: true` the JSON body carries the same facts in `speed` and
`ignored`. Bark, Soprano, Supertonic and both Qwen3-TTS models declare
`supports_speed: false`.

## Designed and saved voices

Designed and saved speech voices (Qwen3-TTS; spec
`docs/superpowers/specs/2026-11-20-npc-voices-design.md`). `POST
/v1/audio/speech` takes an optional `instructions` string (the OpenAI
`gpt-4o-mini-tts` field, at most 4096 chars), accepted only by models with
capability `supports_instructions` (else 400 `instructions_not_supported`) and
forwarded to the backend only when non-blank. `qwen3-tts-1.7b-voicedesign`
speaks from that description (a neutral default when omitted) and ignores
`voice`, so the response reports no voice. `qwen3-tts-0.6b-base`
(`supports_saved_voices`) clones a saved voice named by `voice`, defaults to
the bundled read-only `narrator` (about 4 s, package data under
`audio_speech/data/`), and refuses `instructions`. Neither changes `speed`
(reported in `X-Muse-Ignored`) and neither has word timestamps. With `stream: true` on CUDA a line streams as it is
generated (spec `docs/plans/2026-11-26-qwen3-tts-streaming-batching.md`):
qwen-tts builds the prompt exactly as for the one-call path and is unwound at
the talker call (`FastTalker.capture`), the talker's 12 Hz frames come one at
a time from a loop the runtime owns (`FastTalker.start` / `step`), and the
speech decoder runs split into its causal front (quantizer, `pre_conv`,
transformer; over every frame so far, the clone reference's included) and
its conv stack (over the new frames plus 6 frames of context;
`audio_speech/runtimes/qwen3_tts_stream.py`), on CUDA each half as a CUDA
graph per padded shape (codes padded at the end to 64, 128, ... frames; conv
widths rounded up to 4 frames; both causal). The first chunk is
`stream_first_frames` (2, 0.16 s of audio), each later one twice the last up
to `stream_chunk_frames` (16); both are hidden capabilities. Same seed, the
streamed codes equal the one-call codes token for token and the audio sits
at the decoder's own bf16 floor against the one-pass decode (34-44 dB SNR,
median ~39). On an RTX 3060 the first audio arrives ~90 ms after the request
on both models (from ~560 ms / ~800 ms for a short line in one chunk) and
every later chunk ahead of its playback by >= 106 ms; streaming costs ~5%
more GPU per second of audio. In clone mode qwen-tts's one-call audio is one
sample longer for ~5% of line lengths (its float cut keeps one reference
sample); the stream is exactly the generated frames. A stream holds the
model until it ends, unless the hidden capability `max_batch_size` is above 1
(runtime default 1). The 0.6B Base manifest uses two rows and warms both
on load. VoiceDesign stays at one. When batching is active, one engine thread
(`audio_speech/runtimes/qwen3_tts_batch.py`) shares each 12 Hz frame among up
to that many requests (lines join at a frame boundary and leave at their own
EOS; products of more than 2 rows read float layer weights kept beside the
int8), paces streams to `stream_lead_seconds` (1.5) ahead of playback, and the
route's lock admits that many requests. There a stream's chunks are
deadline-driven instead of the doubling schedule: a line's pending frames go
out when one more frame plus a decode would no longer fit in its audio ahead
of playback (plus the hidden `stream_buffer_seconds`, the client's jitter
buffer, default 0), or at `stream_chunk_frames`; a line already behind
waits for a chunk long enough to be outrun (ceil(1.5 f / (80 ms - f)) frames
at mean all-in frame time f) instead of decoding a frame or two at a time;
its first chunk is sized from the running mean while there is headroom
(under 10 live rows and f under 40 ms) and is the long chunk otherwise, and
lines joining in the same pass are sized for the bucket they land in. Whole lines
decode chunk by chunk as they generate. `warm_rows` (hidden, default 0)
allocates that many rows and captures their frame graphs at load. Up to
two rows warm just the reference prompt. Wider warmups also capture the
other padded prefill lengths (0.6B: 2.5 -> 3.1 GiB at 8 rows, 3.6 GiB at 16);
without it the first growth to each bucket recaptures graphs mid-stream
(measured: up to 256 ms late on lines already playing). Running out of
memory while growing the state keeps the live lines (more rows: the engine
caps itself there; more KV: only the line that needed it fails); any other
engine failure makes the model serve one request at a time. On every path
each line's frames are capped at 10 a character + 40 (at most qwen-tts's 4096;
measured: English prose uses at most 1.06 a character, Chinese and Japanese
2.5, digit strings 5.5): a sampled line that never
emits EOS ends there with a warning instead of running for minutes. Measured
capacity and costs: the streaming / batching plan. On CPU, with another
qwen-tts or after the fast talker or the split decoder has failed (a failure
before the first chunk falls back for that request) a stream is one chunk.
On CUDA both load
with SDPA attention, and qwen-tts's two nested HF `generate()` loops (the
talker's, and the 15-token code predictor it runs per 12 Hz frame) are
replaced by static-KV decoders (`audio_speech/runtimes/qwen3_tts_fast.py`).
On CUDA each frame (code predictor, codec-embedding sum, one talker token,
transformers' repetition-penalty / min-new-tokens / suppress-tokens
processors and sampling) is one CUDA graph, captured per KV capacity and
sampling parameters (about 1 s on a first request); the talker cache starts
at 512 tokens and doubles as a line needs it. Prefill runs eagerly. Without
graphs, greedy decoding reproduces upstream token for token. The graphed
frame fuses q/k/v and gate/up projections, and on CUDA with Triton
(`audio_speech/runtimes/qwen3_tts_triton.py`, lazily imported; torch ops
otherwise) runs its one- and two-row projections as Triton GEMVs and its
RMSNorms, residual adds, q/k norm + RoPE (writing K/V straight into the
cache), SiLU gating, decode attention over the live keys and
temperature/top-k/Gumbel-max sampling as fused kernels. That rounds
differently in bf16 (talker teacher-forced mean KL 5-8e-4; the code
predictor's error against an fp32 reference stays at or below upstream
bf16's own), and sampling draws from the same distributions with a
different random stream. The speech decoder's SnakeBeta activations run as
one Triton kernel each, bit-identical to upstream (`fast_decoder`). Only batch
1 is handled (larger batches use upstream). Both are installed only for
qwen-tts 0.1.1 with the expected module layout and a default talker
generation config; any other version, layout or call shape uses upstream
`generate()`, and an unexpected failure switches the failing one off for the
process. Constructor kwargs `fast_code_predictor` / `fast_talker` /
`fast_decoder` / `cuda_graphs` (default on) turn them, or just the graphs,
off (the talker needs the fast predictor). `int8_weights` (runtime default off, set by both bundled manifests; CUDA
with Triton) stores each talker
and predictor layer's projections as int8 only, one scale per output row,
quantized from the loaded checkpoint at construction; the float layer weights
are dropped. The frames' GEMVs read the int8 directly (half the bytes on a
bandwidth-bound loop: a frame takes 7.2 ms on the 0.6B and 10.2 ms on the
1.7B, RTF ~0.12 and ~0.15), and every other use of those layers (prefill,
larger batches, upstream `generate()`) computes from the same int8,
dequantized per call, which adds about 17 ms to a request's prefill on the
0.6B. Output heads stay float. Peak VRAM falls to 2.34 GiB on the 0.6B
(25 s paragraph) and 3.3 GiB on the 1.7B, whose peak is then the 3.9 GiB
load before quantization (2.5 GiB resident). It moves the token distributions
slightly (talker teacher-forced KL against a float copy 1.4-1.9e-3,
predictor KL against fp32 3-4.5e-3 where bf16's own is 0.9-1.5e-3); over 48
takes per arm and model, ASR errors were identical and UTMOS naturalness
differed by under 0.01. In float, on an RTX 3060 a short line
takes about 0.5 s on the 0.6B and 0.8 s on the 1.7B (RTF ~0.17 and ~0.24;
a frame is 11.5 ms and 17.6 ms of GPU time), from about 7 s and 11 s per
short line with upstream's loops.

### Voice catalog

An unknown `voice` is 400
`voice_not_found` (also before a stream starts, via the backend's
`check_voice`); a stored voice that cannot be read is 500 `voice_unreadable`
with no paths. Saved voices form a catalog. Besides the clip and transcript,
each may carry metadata (all optional; old voices without it read as null):
`category` (a slash path of 1-4 segments `[a-z0-9][a-z0-9_-]{0,31}`, e.g.
`narrator/epic`, `npc/human/guard`), `tags` (at most 16 of the same shape,
deduplicated and sorted), `description` (what it sounds like, at most 500
chars), `notes` (what it is for, at most 2000 chars) and `design`
(`{model, instructions}`: how the take was designed, instructions at most
4096 chars), plus server-set `created_at` / `updated_at`. Input is
normalized (lowercased, trimmed, outer slashes stripped; a comma string is
accepted for tags; an empty string or null clears a field); a rule violation
returns 400 `invalid_voice_metadata` naming the field. Manage voices at
`/v1/audio/speech/voices`. The gateway serves saved-voice reads, updates
and deletes from disk. Creating a voice and listing a model's built-in
presets can start a worker.

- `GET ?model=&category=&tag=&q=` returns `{"object": "list", model, voices:
  [names], data: [entries], categories: [{path, count}]}`. `category`
  matches the path and everything below it, `tag` repeats (all must match),
  `q` is a case-insensitive substring of name, category, description, notes
  and tags. `categories` always covers every voice. A model without saved
  voices lists its preset voices (`{object, model, name, read_only}` entries;
  the gateway forwards that case to the worker). MCP `muse_list_voices`.
- `GET /{name}?model=` returns one entry: `{"object": "audio.voice", model,
  name, category, tags, description, notes, design, transcript,
  duration_seconds, sample_rate, sha256, read_only, created_at, updated_at,
  audio_url}`. MCP `muse_get_voice`.
- `GET /{name}/audio?model=` returns the reference clip as `audio/wav`, to
  audition a voice without synthesizing. MCP `muse_get_voice_audio`.
- `PATCH /{name}` (JSON `{model, category?, tags?, description?, notes?,
  design?}`) changes only the fields sent (null clears) and returns the
  entry; audio and transcript are not editable. 422 `invalid_request` for an
  unknown field or wrong type. MCP `muse_update_voice`.
- `POST` (multipart `model`, `name`, `transcript`, optional `overwrite`
  default false, file `audio`, and the optional metadata form fields
  `category`, `tags` (comma-separated), `description`, `notes`,
  `design_model`, `design_instructions`) returns 200 `{"object":
  "audio.voice", model, name, duration_seconds, sha256, category, tags,
  description, notes, design}` (sha256 of the stored WAV). Errors: 400
  `invalid_voice_name` (name must match `^[a-z0-9][a-z0-9_-]{0,63}$`),
  `invalid_transcript` (1-1000 chars), `invalid_reference_audio` (1-30 s),
  `invalid_voice_metadata`, `voice_read_only` (`narrator`),
  `voice_saving_not_supported`; 500 `voice_storage_unavailable` (fixed
  message, no paths; a read failure on GET is `voice_unreadable`); 409
  `voice_exists` (without `overwrite`) and `voice_limit_reached`; 413
  `payload_too_large` (`limits.voice_reference_max_bytes`, default 20 MB);
  415 `unsupported_media_type` (undecodable audio). MCP tool `muse_save_voice`.
- `DELETE /{name}?model=` returns 200 `{"object": "audio.voice.deleted",
  model, name, "deleted": true}`; 404 `voice_not_found`, 409
  `voice_read_only`. MCP `muse_delete_voice`.
- Every route but `POST` answers 400 `voice_saving_not_supported` for a model
  without saved voices (except the preset listing above), 404
  `voice_not_found` for an unknown or malformed name, and 409
  `voice_read_only` for PATCH or DELETE of a bundled voice.

Storage: `<paths.home>/voices/<model_id>/<name>/{reference.wav, voice.json}`
(voices are per model id; the store root is created 0700). The reference is
decoded to mono 24 kHz and stored once as PCM16 WAV, never re-encoded;
`voice.json` holds transcript, sample rate, duration, sha256, created and
updated times, source filename and the metadata above. Saves write a temp
dir and rename it into place; metadata edits replace `voice.json` atomically.
Every process (gateway and worker) takes the voice root's advisory lock
`<root>/.lock` (shared for reads, exclusive for writes; `VoiceCatalog.lock`,
stdlib-only `voice_catalog.py`), so a reader in one process never sees
another's half-finished swap. The count cap `limits.max_saved_voices`
(default 200 per model) is read when the model loads, so a change needs a
reload. The clone prompt cache holds up to that limit plus the bundled
voices. It uses the voice name and the files' identities as the key.
Changes made through the gateway are visible on the next request.

For a recurring character, use this workflow.

1. Audition takes on the VoiceDesign model with `instructions`.
2. Save the chosen audio and its exact transcript with
   `POST /v1/audio/speech/voices` on `qwen3-tts-0.6b-base`. Include a
   `name` such as `grimbold`. Save the category, description and
   `design_instructions` to help reproduce the take.
3. Synthesize later lines with the Base model and `voice: "grimbold"`.
4. For a new performance, return to VoiceDesign with revised instructions.

## Audio quality

`POST /v1/audio/quality` accepts multipart `file` plus optional `model` and
returns `{id, object, model, primary_score, scores, metadata}`. Each
named score carries `value`, nominal `minimum` / `maximum`, and a
direction (`higher_is_better`, `lower_is_better`, or `descriptive`),
because a UTMOS 1-5 naturalness MOS is not numerically interchangeable
with Audiobox's 1-10 axes. Both runtimes use TorchCodec to decode 16kHz
mono ranges sequentially (10-second windows), return a duration-weighted
aggregate plus `metadata.segments`, the literal `metadata.worst_segment`,
and `metadata.worst_review_segment` (which ignores subsecond tail windows
when a longer review candidate exists), and reject audio over
`MUSE_AUDIO_QUALITY_MAX_DURATION_SECONDS` (600s default) with 413. The
priority-100 HF plugin claims only two
verified custom checkpoint shapes: `Blinorot/UTMOS-PyTorch` routes to
the local TorchScript runtime and `facebook/audiobox-aesthetics`
loads the package's official model class from Hub safetensors directly
onto Muse's selected device. Audiobox must
win before the broader priority-110 `audio/classification` plugin,
since its Hub card carries that generic tag. Curated aliases are
`utmos` (MIT, primary `naturalness`) and `audiobox-aesthetics`
(CC-BY-4.0, primary `production_quality`). Pairwise/text-conditioned
judges such as SpeechJudge are deferred to a separate comparison
route/capability rather than overloading this single-ended contract.

## Alignment and decoding

`POST /v1/audio/alignments` accepts multipart `file` + trusted reference `text`,
plus optional `model` and `language`, and returns `{id, object, model, text,
language, duration_seconds, words, metadata}`. Each word has `word`, `start`,
`end`, and an uncalibrated confidence derived from the mean probability of its
start/end timestamp tokens. This is forced alignment, not ASR: the model
locates supplied words and does not decide what was spoken. The priority-90 HF
plugin claims only `Qwen/Qwen3-ForcedAligner-0.6B-hf`, downloads its safe
safetensors checkpoint, and installs Transformers 5.13+, TorchCodec, Nagisa,
and SoyNLP. Audio is bounded before inference, resampled to 16kHz mono, and
limited by `MUSE_AUDIO_ALIGNMENT_MAX_BYTES` (50 MB),
`MUSE_AUDIO_ALIGNMENT_MAX_DURATION_SECONDS` (300s), and
`MUSE_AUDIO_ALIGNMENT_MAX_TEXT_CHARS` (50,000). The curated alias is
`qwen3-forced-aligner-0.6b` (Apache 2.0; 11 languages). Before audio decode,
the runtime tokenizes the reference and rejects more than 2,048 alignable
words; after processor preparation it enforces the checkpoint's 8,192-token
context before moving inputs to the device. Confidence calculation selects
timestamp-marker logits before its float32 softmax, avoiding a full-sequence
probability tensor. Only the typed `AudioAlignmentDecodeError` emitted at the
TorchCodec boundary maps to HTTP 415; model alignment failures remain 500s.

TorchCodec decoding for alignment, audio/quality and Qwen3-ASR lives in one
module, `muse.modalities._common.audio_decode` (`decode_audio`,
`WindowedAudio`). It raises typed errors: `AudioDecodeError` (undecodable
upload, 415; `AudioAlignmentDecodeError` is an alias),
`AudioDurationExceededError` (413) and `AudioDecoderUnavailableError` (a
missing TorchCodec/FFmpeg, 500). Routes catch only those types. The
message heuristic `_common.uploads.looks_like_audio_decode_error` remains
only for libraries that raise untyped errors (faster-whisper's PyAV,
librosa, soundfile): it matches decoder exception class names and
decoder-specific phrases, never bare "decode"/"ffmpeg"/"torchcodec", and
never an ImportError.

## Decisions

Both [decision routes](DECISIONS.md) require a model ID.
`POST /v1/systemone/batch` accepts 1–64 independent `items` and returns
results in input order. The 512 KiB batch limit covers the whole body.

`POST /v1/systemone` takes `{model, state, questions}` (a text-only subset of
TypeSafe's System One: Choice, Score, Noul; `model` is always required, no
default) and returns `{model, answers, usage}` built by the shared codec from
complete per-question distributions; confidence is concentration (Choice
`(max p - 1/K)/(1 - 1/K)`, Score an ordered-spread statistic), never
correctness, and `output_tokens` is 0. The `STRICT_REQUEST_PARSERS` declaration maps the two paths to
`validation.parse_request` and `validation.parse_batch_request`. The
gateway checks the raw JSON for duplicate keys, non-finite numbers,
unknown fields, media and byte limits before using the parsed model ID.

Two runtimes: `DecisionLlamaCppModel` renders
evalengine/decision-0.8b-gguf's published no-thinking prompt (framing parsed
for special tokens, user JSON as literal text), rejects any question over
2,048 tokens before evaluating any, and softmaxes `get_logits_ith(-1)` over the
option letters A-X (never `Llama.scores`, empty with `logits_all=False`);
`DecimaOnnxModel` uses decima-ai 2.2.0's sessions/tokenizer/ordinal head but
not its `decide*`/System One paths (they truncate, shorten options and may
download), and rejects state+question over 512 tokens or an option over 64.
Both reset/isolate per question and mark themselves `usable = False` after a
native failure; `muse.core.server`'s `/health` returns 503 when any registered
backend reports `usable is False`, so the supervisor's monitor replaces the
worker (a generic hook). The decision GGUF runtime is in
`muse.core.placement.NATIVE_GGUF_BACKENDS`, so admission resolves it on the
native-GGUF pool. The priority-80 HF plugin claims exactly the two repos in
its `SOURCES` table at their pinned commits (a moved Hub head is refused; the
curated ids carry the pin), downloads exact allow-lists and checks each pinned
file's size and the large files' SHA-256; this fixed the old misdispatch of
Decima (card tag zero-shot-classification) to the NLI classifier and of the
Decision GGUF to the chat runtime. In the worker, one `DecisionExecutor` per
model runs batches on its own thread behind a cap-1/32-deep `ConcurrencyGate`
and releases the slot from the native call's completion callback, so a
cancelled request cannot free the backend while native work continues.
Cancellation does stop the batch at the next question boundary: `evaluate`
takes `should_stop` and raises `DecisionCancelled` (native state stays
usable). The worker route wraps execution in
`muse.core.disconnect.unless_disconnected` (Starlette/uvicorn never cancel a
non-streaming handler on client disconnect, so it races the work against
the `http.disconnect` message), and the package exports
`CANCEL_ON_DISCONNECT_PATHS = ("/v1/systemone", "/v1/systemone/batch")`, a generic AST-read seam
(`discovery.disconnect_cancellable_paths`) that makes the gateway close its
worker connection, release its slot/refcount and record 499 when the
client leaves while the worker is still producing headers. Only declare it
where the worker owns admission, or a freed gateway slot could put two
runs on one backend.
`PROBE_DEFAULTS` runs one Choice, Score and Noul question. Both routes
use the [gateway inference access policy](CONFIG.md#access-to-the-gateway).

## Documents and entity extraction

`document/parse` takes a PDF in the multipart `file` part of
`POST /v1/documents/parse`. Request `output_format=markdown` to extract a
document for downstream text work. The default PDF cap is 50 MiB.

`text/extract` uses JSON. Send `text` and an array of `labels` to
`POST /v1/text/extract` for spans with character offsets. Send `text` to
`POST /v1/text/redact` to replace detected spans. Review the result for
missed or incorrect matches before sharing it.

## Text classification

Text routes (`/v1/moderations`, `/v1/text/classifications`, `/v1/embeddings`,
`/v1/rerank`, `/v1/summarize`, `/v1/translate`) share
`muse.modalities._common.inference`: `run_locked` runs the backend call
off-loop under its `_inference_lock` and turns a failure into an opaque 500,
and `check_text_batch` applies the batch and per-item caps. Every cap is read
per request with `config.get_positive`, so 0 or a bad value falls back to
the setting's default rather than rejecting every request (the same holds
for `MUSE_ASR_MAX_MB`). Zero-shot classification also bounds inputs x
`candidate_labels` at 16,384 NLI pairs per request (400 `invalid_parameter`).

## Reranking

`POST /v1/rerank` accepts a query and candidate documents. The
Cohere-compatible response includes `results[]`
with `index` + `relevance_score`, optional `document.text`, plus
`meta.billed_units.search_units` for SDK compatibility.

## Summarization

`POST /v1/summarize` accepts the Cohere-style request `{text, length,
format, model}`. Response: `{id, model, summary, usage, meta}`.
`length` ("short"|"medium"|"long") deterministically maps to
`max_new_tokens` in the runtime: short=80, medium=180, long=400.
`format` ("paragraph"|"bullets") is recorded in `meta.format` and is
metadata-only for non-instruction summarizers like BART-CNN; future
instruction-tuned summarizers can consult it. The bundled
`bart-large-cnn` (Apache 2.0, ~400MB, CPU-friendly) is the default;
the curated `bart-cnn-samsum` (`supports_dialog_summarization=true`)
is dialog-tuned. The HF resolver sniffs any `summarization`-tagged
repo at priority 110 and serves it via `BartSeq2SeqRuntime` over
`transformers.AutoModelForSeq2SeqLM` (BART, PEGASUS, T5).

## Translation

The `text/translation` package supports LibreTranslate clients sending JSON
or form data. Repeated `q` form fields make a batch. `POST /v1/translate` and the bare `POST
/translate` alias (LT clients hardcode that path) take `{q, source,
target, format?, model?}` (`q` is a string or list[str]; scalar in ->
scalar out) and return `{translatedText}`; `GET /languages` returns
`[{code, name, targets}, ...]` derived live from the resolved model's
tokenizer, not a hand-maintained table. `model` is a muse extension
LT clients never send -- see the default-model seam below. Single
runtime `TranslationRuntime` over `transformers.AutoModelForSeq2SeqLM`
+ `AutoTokenizer`, dispatching per family (`_family_for(hf_repo)`,
mirroring the 3D modality's precedent): m2m100 and NLLB use
`forced_bos_token_id` language-token injection (NLLB via a structured
ISO-639-1 -> FLORES-200 table); Opus-MT checkpoints are fixed-pair
(`capabilities.source_language`/`target_language`, any other pair
400s `invalid_language`); MADLAD-400 (curated-only, GPU-oriented)
prepends a T5-style `<2xx>` target prefix. The bundled `m2m100-418m`
(facebook/m2m100_418M, MIT, ~2GB, `device: auto`, covers all pairs
across 100 languages) is the default; curated additions are
`nllb-200-distilled-600m` (**CC-BY-NC-4.0**, 200 languages, non-
commercial license called out in its description) and the permissive
per-pair `opus-mt-en-es` / `opus-mt-en-de` (Helsinki-NLP, ~300MB
each, best per-pair quality). The HF resolver plugin sniffs
`translation`-tagged repos (plus `text2text-generation` + name-
pattern fallback) at **priority 109** -- one tier below the 110 group
that includes text/summarization's plugin -- so translation's both-
tagged disambiguation rule (a repo tagged both `summarization` and
`translation` goes to translation only on a translation-family name
match) is actually exercised by real `HFResolver` dispatch instead of
being shadowed by summarization's unconditional `"summarization" in
tags` sniff (an as-built fix; the design originally shipped this
plugin at the same 110 tier, which made the rule correct in isolated
unit tests but unreachable in practice since `"text/summarization" <
"text/translation"` alphabetically). Because LibreTranslate clients
never send `model`, the modality exports `MODEL_OPTIONAL_PATHS =
("/v1/translate", "/translate", "/languages")`; `discover_modalities`
aggregates every modality's declared paths into a `{path: modality}`
map, and the gateway's catch-all proxy resolves `model` from that map
(first ENABLED catalog model of the matching modality, by discovery
order -- bundled m2m100 wins on a fresh install) instead of 400ing
`model_required` when a declared path's request omits `model`; no
enabled model of that modality -> 503 `no_default_model`. Any other
path with a missing `model` keeps today's 400 exactly. This seam is
generic: a future modality can opt in by exporting its own
`MODEL_OPTIONAL_PATHS`, no gateway changes needed. Input size is
capped by `limits.translate_max_chars` (env `MUSE_TRANSLATE_MAX_CHARS`,
default 20000, read per-request) -> 400 `input_too_long`.
`source: "auto"` (language auto-detection) and `POST /detect` are
explicitly deferred; v1 returns a structured 400
`source_detection_not_supported`.

## Text embeddings

Send a string or a list of strings as `input` to `POST /v1/embeddings`
(`embedding/text`). Set `model` explicitly. Check the model's `dimensions`
and keep one model and revision for a vector index and its queries.
`dimensions` truncates vectors (matryoshka style). A value above the
model's native length returns 400 `invalid_parameter` instead of the
native length. `/v1/images/embeddings` applies the same rule.

## Image embeddings

`image/embedding` is muse's first image-to-vector modality. The wire
envelope at `POST /v1/images/embeddings` mirrors `/v1/embeddings`
exactly (`{object: "list", data, model, usage}`) so OpenAI SDK clients
that already consume embeddings can reuse helper code. Each `input`
entry is a `data:image/...;base64,...` URL or `http(s)://...` URL
pointing at PNG/JPEG/WEBP; image decoding goes through the shared
`muse.modalities._common.images.decode_image_input` helper, up to
`limits.image_embeddings_decode_concurrency` (default 8) inputs at a time
within one `limits.image_embeddings_decode_deadline_seconds` (default 60 s)
deadline (a missed deadline is 400 `invalid_parameter`). The response `model` is the registry id.
The bundled `dinov2-small` (Apache 2.0, 88MB, 384-dim, CPU-friendly)
is the default; curated additions cover SigLIP2 and CLIP. The HF
resolver sniffs any repo with an image-feature-extraction-class tag
plus a `preprocessor_config.json` sibling at priority 105 (between
embedding/text and image-generation file-pattern) and serves it via
`ImageEmbeddingRuntime` over `transformers.AutoModel` +
`AutoProcessor`. The runtime's `_extract_embeddings` dispatch picks
the right pooling per architecture: CLIP `image_embeds` >
SigLIP/DINOv2 `pooler_output` > DINOv2 base `last_hidden_state[:, 0]`
(CLS token).

## Audio embeddings

`audio/embedding` is muse's first audio-to-vector modality. Wire shape
is multipart-in (one or more `file` parts, mirroring
`/v1/audio/transcriptions`) and `/v1/embeddings`-shaped JSON out
(`{object: "list", data, model, usage}`). Audio decoding goes through
`librosa` (already installed for Whisper) inside the runtime/script,
which resamples on the way in to each model's preferred rate (CLAP
48kHz, MERT 24kHz). The bundled `mert-v1-95m` (CC-BY-NC-4.0
non-commercial, 95M parameters, 768-dim music understanding via
mean-pool over time, `trust_remote_code=True` for its custom model
architecture/config) is the default; the curated
`clap-htsat-fused` adds 512-dim audio + text-aligned embeddings
(BSD-3, supports_text_embeddings_too=True). The HF resolver sniffs
any repo with `feature-extraction` tag plus a name pattern matching
`clap`, `mert`, `audio-encoder`, `wav2vec`, or `audio-embedding` at
priority 105, and serves it via `AudioEmbeddingRuntime` over
`transformers.AutoModel` + `AutoFeatureExtractor` (with
`AutoProcessor` preferred for newer repos). The runtime's
`_extract_embeddings` dispatch picks the right pooling per
architecture: CLAP `audio_embeds` > pooler_output > MERT/wav2vec
`last_hidden_state.mean(dim=1)` (mean-pool over time). Per-file size
cap via `MUSE_AUDIO_EMBEDDINGS_MAX_BYTES` (default 50MB), and an aggregate
cap of max(64 MiB, the per-file cap) across up to 32 files. Duration is
bounded per model by `capabilities.max_duration_seconds` (default 60s):
librosa stops decoding there (`duration=`), so a long file is never fully
materialized. audio/classification takes the same capability (default
60s). The four upload routes (alignment, classification, quality,
embedding) resolve the model before reading the upload, so an unknown
model 404s without reading up to 50 MB, and `run_on_spooled_upload` writes
the temp file on the worker thread.

## Audio analysis and processing

Each route takes a multipart `file`. Choose a model and operation for the
result you need.

| Modality | Route | Inputs and result |
|---|---|---|
| `audio/classification` | `POST /v1/audio/classifications` | Supply `model` and optionally `top_k` for ranked sound, language or emotion labels. |
| `audio/diarization` | `POST /v1/audio/diarize` | Use `min_speakers` and `max_speakers` for speaker turns. Combine them with a transcription for speaker-attributed text. |
| `audio/separation` | `POST /v1/audio/separate` | Choose `stems` such as `vocals,instrumental` to split a recording. |
| `audio/process` | `POST /v1/audio/process` | Trim silence, set peak level, resample or loop. Request `response_format=audio` for raw audio. |

## Music and sound generation

`POST /v1/audio/music` and `POST /v1/audio/sfx` share the same
request body, codec, registry surface, and runtime. The only per-route
difference is the manifest capability key consulted: `supports_music`
or `supports_sfx`. When a flag is False (or a future MusicGen-only
model lacks `supports_sfx`), the unsupported route returns 400. The
two-URL split is for legibility: a "footsteps on gravel" prompt sent
to `/v1/audio/music` would silently produce a 30-second loop of
footsteps treated as music; routing the same prompt to `/v1/audio/sfx`
makes the user's intent explicit to operators reading logs and to the
model itself.

ACE-Step v1 3.5B (v0.49.0) is the second audio/generation backend and
muse's first *song* model: a genre/style `prompt` plus optional
structured `lyrics` (`[verse]`/`[chorus]` tags) produce a sung song;
empty/None lyrics produce an instrumental (the runtime substitutes
ACE-Step's literal `[instrumental]` tag). It is a bundled script
(`ace-step-v1-3.5b`) that aliases the shared `AceStepRuntime` as `Model`
(the VLM-bundled pattern), declares `supports_music: true` /
`supports_sfx: false` (so `/v1/audio/sfx` returns 400 for it), and pins
`device: cuda` (3.5B is impractical on CPU). The optional `lyrics` field
(max 8000 chars) was added to `AudioGenerationRequest` and the
`generate` protocol. The route `duration` ceiling was raised 120s -> 240s
for ACE-Step's long clips.

The route never changes a request silently. It returns 400
`invalid_parameter`, naming the limit, when:

- `duration` is above `capabilities.max_duration` or below
  `capabilities.min_duration` (Stable Audio: 1 to 47 s; ACE-Step: 1 to
  240 s). The runtimes raise instead of clamping.
- `lyrics` is non-blank and the model lacks `supports_lyrics: true`
  (only ACE-Step declares it).
- `negative_prompt` is set and the model declares
  `supports_negative_prompt: false` (ACE-Step; its pipeline takes none).

All three flags appear in `/v1/capabilities`. Unlike StableAudio (which returns in-memory numpy
arrays), ACE-Step *writes WAV file(s) to disk and returns the path(s)*:
`AceStepRuntime` hands the pipeline a temp `save_path`, resolves the
on-disk output defensively (returned path if present, else the
`save_path`), reads it back via `soundfile`, and deletes the temp dir in
a `finally` (leak-safe, per the #200 temp-WAV lesson). `trust_remote_code`
is NOT needed (`from acestep.pipeline_ace_step import ACEStepPipeline` is
a direct package import). Install pins the git source (`ace-step @
git+https://github.com/ace-step/ACE-Step.git` -- the distribution name
is `ace-step` with a hyphen even though the import is `acestep`; the
PyPI `ace-step` is a stale v0.1.0). `pip_extras` also pins `torchcodec`:
ACE-Step's `save_wav_file` calls `torchaudio.save`, which on modern
torchaudio (>=2.8) delegates encoding to torchcodec (backed by ffmpeg's
libav, already in `system_packages`); without it generation fails at
save time. Both the dist-name and torchcodec gaps were caught by
real-API verification on the GPU box (Step B1), not by the fully-mocked
unit tests. The `cpu_offload` / `overlapped_decode` / `torch_compile`
low-VRAM knobs are exposed as optional manifest capabilities (default
off) and forwarded to the pipeline constructor.

## Image inputs

Image uploads, video and 3D image inputs, and vision chat share the
decoder in `muse.modalities._common.images`. Consult the
[request limits](CONFIG.md#limits-per-modality-request-caps) before
submitting large images or a batch of references.

| HTTP status | Error code | What to check |
| --- | --- | --- |
| 413 | `payload_too_large` | Upload or fetched image exceeds the byte limit. |
| 413 | `input_too_large` | Check side length, pixels per image, total pixels and decompression limits. |
| 400 | `invalid_image` | The input is empty, malformed or undecodable. |
| 400 | `invalid_parameter` | Check URL access and multipart field ranges. |
| 422 | `invalid_request` | Check JSON types and field ranges against `/openapi.json`. |

The worker reads uploads asynchronously and runs pixel decoding,
inference and output encoding off the event loop. For multiple results,
`_common.inference.produce_each` encodes and closes each result before
moving on. A cancelled request can skip the remaining results.

## Image generation and editing

All three `image/generation` routes require `model`. Inspect the model's
capabilities at `/v1/capabilities?modality=image/generation` first.

| POST path | Request | Required model support |
| --- | --- | --- |
| `/v1/images/generations` | JSON `prompt`, optionally `image` and `strength` | `supports_img2img` when supplying an image |
| `/v1/images/edits` | Multipart `prompt`, one `image` and a `mask` | `supports_inpainting` |
| `/v1/images/edits` | Multipart `prompt` and one or more images without a mask | `supports_reference_images` |
| `/v1/images/variations` | Multipart `image`, no prompt | `supports_variations` |

For image-to-image generation, use a data URL or HTTP(S) URL and a
`strength` between 0 and 1. The Diffusers runtime defaults to 0.5.
Diffusers needs `steps * strength >= 1`, so it raises `strength` to at
least 0.01 and `steps` to `ceil(1 / strength)`. The response reports what
it used in `metadata.effective` (`steps`, `strength`) and lists the
requested fields it changed in `metadata.adjusted`. `strength` without
`image` has no effect and appears in `metadata.ignored`.
With the OpenAI Python client, pass both values in `extra_body`.

Edits combine `image` parts followed by `image[]` parts. The server
rejects more than 16 images before decoding. Check `max_reference_images`
for a lower model limit. Each unmasked reference needs sides of at least
64 pixels and an aspect ratio no greater than 8:1. Masked edits ignore
`steps`, `seed`, `guidance`, `negative_prompt` and `lora_scale`.

### Output options

Generation and editing accept these fields.

- `size` accepts `WxH` or `auto`. Models with `size_multiple` or `max_pixels`
  use their declared `default_size` when available. Otherwise the default
  is `512x512`. Muse applies pixel caps and rounds to the required multiple.
  Read the actual `size` from the response.
- `quality` accepts `low`, `medium`, `high` or `auto`. The aliases `standard`
  and `hd` select medium and high. Models with presets default to medium.
- `output_format` accepts `png` (default), `jpeg` or `webp`.
  `output_compression` applies to JPEG and WebP. `background` accepts
  `auto` or `opaque`. For transparency, see [matting](#mask-filling-and-foreground-extraction).
- Check `metadata.ignored` for fields with no effect, including `style`
  and `moderation`. The default `data[].b64_json` contains encoded bytes.
  With `response_format=url`, `data[].url` contains a data URL.

### Reference models and adapters

`DiffusersReferenceModel` loads the declared `pipeline_class`. The
FLUX.2 Klein reference configuration allows four references, a size
multiple of 16 and at most 4,194,304 pixels. `flux2-klein-4b` uses four
steps by default. The undistilled `flux2-klein-base-4b` uses 28.
CPU offload also consumes host RAM. Leave room for that separately from
the VRAM budget. `server.video_cpu_offload` applies only to video.

Pull a LoRA's `base_model` first. The route inserts `prompt_prefix` once
and reports `metadata.prompt_prefix_applied` when configured. The runtime
multiplies `lora_scale` by `lora_scale_factor`. When omitted, the factor is
derived from compatible rank-stabilized LoRA metadata or defaults to 1.
See the [pixel-art recipe](PIXELART.md) for scale and trigger examples.

Run the pull probe to measure the adapter with its base. For an unmeasured
adapter, Muse can use the base's [load estimate](INTERNALS.md#placement-and-load-estimates).
The image probe also tests a reference edit when supported and rejects
flat or noise-like output. See `image_generation/probe_check.py` for the
thresholds and `scripts/bench/image_compare.py` for side-by-side samples.

## Mask filling and foreground extraction

For `image/inpaint`, supply multipart `image` and `mask` parts to
`POST /v1/images/inpaint`. The mask controls which pixels to fill.
Use `/v1/images/edits` with a compatible model for a prompt-guided edit.

For `image/matting`, upload `image` to `POST /v1/images/matting` to
extract an RGBA foreground. `sprite-matte` handles simple backgrounds
on CPU. Choose a neural model for more complex backgrounds.

## Upscaling

Send multipart `image` and `model` to `POST /v1/images/upscale`. For
`stable-diffusion-x4-upscaler`, omit `scale` or use `4`. Other models
advertise `supported_scales` and `default_scale`. An unsupported scale
returns 400. An input side over `limits.upscale_max_input_side` (1024
pixels by default) returns 413.

Use `prompt`, `negative_prompt`, `steps`, `guidance` or `seed` to guide
diffusion. Request `n` results and read `data[].b64_json`, or set
`response_format=url` for data URLs.

## Vectorization

For icons, logos and line drawings, upload a multipart `image` to
`POST /v1/images/vectorize`. The gateway can select the model. The
default input side limit is 2048 pixels. Set `max_new_tokens` (1–7680),
`temperature`, `top_p`, `num_beams` and `seed` to control decoding.

The default JSON includes `svg`, dimensions, `view_box` and usage.
Set `response_format=svg` for an `image/svg+xml` body. Muse accepts a
static SVG subset and rejects active content, external references,
embedded rasters, DTDs, entities and oversized or deeply nested documents.

The bundled `starvector-1b-im2svg` script pins a specific Hub revision.
It downloads model data and uses the inference implementation in Muse.
There is no generic Hub resolver for this modality.

## Segmentation

Send multipart `image` and `model` to `POST /v1/images/segment`. Select a
`mode` supported by the model. `sam2-hiera-tiny` supports the first three
modes below. Selecting an unsupported mode returns 400.

| Mode | Extra form field | Capability |
| --- | --- | --- |
| `auto` (default) | None | `supports_automatic` |
| `points` | `points` as JSON, e.g. `[[24,32]]` | `supports_point_prompts` |
| `boxes` | `boxes` as JSON, e.g. `[[4,8,48,56]]` | `supports_box_prompts` |
| `text` | `prompt` | `supports_text_prompts` |

`max_masks` defaults to 16. Each mask has a score, area and `bbox` in
`[x,y,width,height]` order. `image_size` is `[width,height]`.

The default `mask_format=png_b64` returns base64 PNGs. For `rle`, the
`size` order is **height, width**. The `counts` string starts with `p:`
followed by comma-separated column-major runs, beginning with zeros.
Use `muse.modalities.image_segmentation.codec.decode_mask_rle` to read
it. COCO's compressed-count decoder cannot read this representation.

## Computer vision

All three `image/cv` routes take multipart `image` and `model`.
A model without the required capability returns 400 `wrong_primitive`.

| POST path | Capability | Example model |
| --- | --- | --- |
| `/v1/images/depth` | `supports_depth` | `depth-anything-v2-small` |
| `/v1/images/keypoints` | `supports_keypoints` | `vitpose-base-simple` |
| `/v1/images/detect` | `supports_detection` | `detr-resnet-50` |

- Decode `depth_map` from base64. The default `png16` maps the reported
  `min_depth` and `max_depth` to a 16-bit grayscale PNG. Set
  `response_format=float32` for little-endian floats. Check `metric_depth`
  before interpreting values as distances.
- For keypoints, ViTPose uses a single box covering the image. Crop to
  each subject first for a multi-person scene.
- Keypoints and detection accept `threshold`. Detection also accepts
  `max_detections`.

## Optical character recognition

Send multipart `image` and `model` to `POST /v1/images/ocr`. The JSON
response includes `text` and `usage.completion_tokens`. Limit the output
with `max_new_tokens` (1–4096). TrOCR ignores the optional task `prompt`.

Use `trocr-base-printed` for printed English, `trocr-large-handwritten`
for handwriting and `texteller` for formulas. The curated `nougat-base`
entry is marked non-commercial. Check the model's terms before use.
For PDFs, use [document parsing](#documents-and-entity-extraction).
For questions about an image, use [vision chat](#chat-and-vision-models).

## Pixel art

The bundled `pixel-tools` model runs on CPU without model weights. All
three `image/pixelart` routes accept multipart input. Omit `model` to use
the gateway's first enabled model for this modality.

- `POST /v1/images/pixelize` takes an `image`. Use `grid=auto` for existing
  pixel art or `target_size=64x64` for a generated sprite. Choose either
  a fixed grid or a target size. Set `palette` to a named palette, hex
  colors, `none` or `auto:N` (default `auto:32`). Use `response_format=png`
  for the image alone.
- `POST /v1/images/autotile` takes an existing `a2` block or a `fill`
  with an optional `base`. Use `response_format=zip` to keep the two PNGs,
  Godot and Tiled files and layout JSON together. Layout coordinates are
  in tiles. The eight neighbor bits run clockwise from north (1) to
  northwest (128).
- `POST /v1/images/spritesheet` takes an `image`. Describe the input as
  columns by rows (`grid=3x2`) and each output frame as width by height
  (`frame_size=48x48`). Set `align` to `bottom` or `center`. Choose JSON,
  PNG or ZIP output with `response_format`.

All three return JSON by default over HTTP. `limits.pixelart_max_input_side`
also bounds the scaled pixelize preview. See the [pixel-art recipe](PIXELART.md)
for a complete workflow, [MCP defaults](PIXELART.md#through-mcp) and
[example outputs](benchmarks/2026-10-28-pixel-assets-acceptance.md).

## Animation

Send JSON `model` and `prompt` to `POST /v1/images/animations`. Use
`frames` (4–64, default 16), `fps` (1–30) and `loop` (default true) for a
short clip. A starting `image` needs `supports_image_to_animation`. Use
a data URL or HTTP(S) URL and optionally set `strength` from 0 to 1.
`response_format` accepts `webp` (default), `gif`, `mp4` or `frames_b64`.

## Video generation

Send JSON `model` and `prompt` to `POST /v1/video/generations`. Set
`duration_seconds` (0.5–30), `fps` (1–60), `size` (`WxH`) and `n` (1–2).
The route also limits the total pixels across all requested frames.
Reduce the size, duration, frame rate or result count if it rejects the
combined request.

Choose `mp4` (default) or `webm` for a compressed clip. Both require
`imageio` in the worker. With `frames_b64`, each PNG becomes a separate
`data[].b64_json` entry in order. The default limit across all clips
is 240 frames (`limits.video_max_frames_b64`). For both animation and
video, `metadata` describes the first result's dimensions, frame count,
frame rate, duration and format.

### Video memory

`wan2-1-t2v-1-3b` uses sequential CPU offload and VAE tiling by default.
Allow for the text encoder, generator and decoder when sizing the worker.
The declared estimate cannot guarantee that a particular resolution will
fit. Inspect the live [memory estimates](AGENT_DISCOVERY.md) and probe
with the intended placement.

Leave `server.video_cpu_offload` unset to use each model's choice. An
override affects all video models.

| Value | Placement |
| --- | --- |
| `sequential` | Transfer submodules as needed to reduce peak device memory. |
| `model` | Transfer whole components, trading more device memory for fewer transfers. |
| `off` | Keep the pipeline on the selected device. |

Muse provides Wan and CogVideoX runtimes. Check the individual catalog
notes before selecting other families. For example, `ltx-video` uses an
untested Wan fallback.

## 3D generation

Select a `3d/generation` model by direction. A mismatch returns 400
`unsupported_route` before inference.

| POST path | Required input | Capability | Example models |
| --- | --- | --- | --- |
| `/v1/3d/generations` | JSON `model` and `prompt` | `supports_text_to_3d` | `shap-e`, `hunyuan3d-2` |
| `/v1/3d/from-image` | Multipart `model` and `image` | `supports_image_to_3d` | `triposr`, `trellis-image`, `hunyuan3d-2` |

The image route preserves transparency for runtimes that use it. Its
byte limit is `limits.model_3d_input_max_bytes`. Both routes accept `n`
and `seed` and return GLB assets as `data[].b64_json`. Request
`response_format=url` for inline data URLs.

The Hub resolver recognizes TripoSR, Shap-E, TRELLIS and Hunyuan3D by
family name. TRELLIS and Hunyuan3D use their own SDKs and can require
native CUDA dependencies. Hunyuan3D text generation first creates an
image, then converts it to a mesh.

## Chat and vision models

For `POST /v1/chat/completions` with images, use an enabled
`chat/completion` model with `supports_vision`, such as
`smolvlm-256m-instruct`. GGUF chat models run on `llama-server` and are
text-only for now (`supports_vision: false`). Put text and
`image_url` parts in a message's `content` array. Muse counts images
across the **whole conversation**. A second image requires
`supports_multi_image`. Check for 400 `vision_not_supported` or
`too_many_images` before retrying with another model.

Request fields are forwarded to the backend unchanged or rejected with
400 naming the field; responses carry the catalog id as `model`. Each
`llama-server` slot gets the full `context_length`, and
`parallel_slots` (default 1) sets how many requests run at once. See the
[vision client example](CHAT_COMPLETION.md#vision-and-raw-prompts) and
[chat guide](CHAT_COMPLETION.md) for the field rules, streaming, the
managed GGUF runtime, `/v1/completions` and the `/completion`
compatibility path.

## Adding a modality

Use a [model script](MODEL_SCRIPTS.md) or [Hub plugin](HF_PLUGINS.md)
if an existing route already fits the task. For a new protocol, follow
[the image upscale package](../src/muse/modalities/image_upscale/).

1. Create a package in `src/muse/modalities/` or `MUSE_MODALITIES_DIR`.
   Use underscores for the directory and a unique slash-separated tag
   for `MODALITY`. The bundled directories are scanned first.
2. Define the backend protocol, response codec and routes.
   Export `build_router(registry)` from `__init__.py`. Keep heavyweight
   dependencies inside runtime loaders. Supply a small `PROBE_DEFAULTS`
   call to exercise the model after installation.
3. Declare `DISCOVERY` as a literal dictionary in `__init__.py`. Give
   each route a method, path, content types, compatibility tag, MCP
   name, file and media fields, and an example. Use `None` for an
   HTTP-only tool name. Mark optional model paths in `MODEL_OPTIONAL_PATHS`.
   Explain [capability requirements](INTERNALS.md#how-discovery-reaches-clients)
   and list alternative response media types in the router's OpenAPI schema.
4. Update the [endpoint index](../README.md#http-endpoints). Add route
   and codec tests under `tests/modalities/<name>/`. Check the
   [discovery tests](AGENT_DISCOVERY.md#keep-discovery-current) and open
   `/llms-full.txt?modality=<tag>` on a fresh gateway. The guide can show
   the request shape before you install a model.
