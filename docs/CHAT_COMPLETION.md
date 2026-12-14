# Chat Completion modality

Use `GET /v1/capabilities?modality=chat/completion` to choose an enabled
model. The text examples use `muse pull qwen3.5-4b-q4`.

| Route | Input and result |
|---|---|
| `POST /v1/chat/completions` | `model` and `messages`. Returns assistant messages or streamed chat chunks. |
| `POST /v1/completions` | `model` and a raw `prompt`. Returns OpenAI-style text choices. |
| `POST /completion` | Native llama-server shape, including `n_predict`. Omitting `model` selects the first enabled chat model. |

The gateway accepts explicit model IDs on all three. For raw prompts,
choose a backend that implements text completions. Unsupported backends
return `400 completions_not_supported`.

## Chat request

```
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "qwen3.5-4b-q4",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Capital of France?"}
  ],
  "temperature": 0.7,
  "max_tokens": 200,
  "stream": false
}
```

Response (non-streaming):

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1742000000,
  "model": "qwen3.5-4b-q4",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Paris."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 24, "completion_tokens": 2, "total_tokens": 26}
}
```

## Streaming

`stream: true` switches the response to Server-Sent Events with the
OpenAI `chat.completion.chunk` shape:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","model":"...","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","model":"...","choices":[{"index":0,"delta":{"content":"Pa"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","model":"...","choices":[{"index":0,"delta":{"content":"ris."},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","model":"...","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Tokens dispatch as the model produces them (producer thread + asyncio
queue; no server-side buffering). Last line is the literal `[DONE]`
sentinel.

## Tool calling

Pass `tools` and optionally `tool_choice` per OpenAI's spec:

```json
{
  "model": "qwen3.5-4b-q4",
  "messages": [{"role": "user", "content": "What's the weather in Paris?"}],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

The model's response message will include a `tool_calls` array when it
decides to call a function:

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {
      "id": "call_abc",
      "type": "function",
      "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
    }
  ]
}
```

Muse forwards `tools` and `tool_choice` to `llama-server` unchanged.
`llama-server` renders them with the chat template embedded in the GGUF
and parses tool calls out of the reply. Test a complete exchange,
including a tool result, against the deployed model.

### supports_tools

`supports_tools` is true when the model's chat template text formats
tools (it contains `if tools`, `{{ tools` or `tool_calls`). The Hugging
Face resolver reads the template from the repo's `tokenizer_config.json`.
When it finds no template, `supports_tools` is not set, which means
unknown. Nothing derives it from the repo name. A `file://` GGUF has no
`supports_tools`. The vision runtime reports `supports_tools: false` and
rejects `tools` with 400.

## Structured output

To request a JSON object, set `response_format.type` to `json_object`.

```json
{
  "model": "qwen3.5-4b-q4",
  "messages": [{"role": "user", "content": "List three colors as a JSON object with a colors array."}],
  "response_format": {"type": "json_object"}
}
```

For more control over the response, supply a JSON schema.

```json
{
  "model": "qwen3.5-4b-q4",
  "messages": [{"role": "user", "content": "List three colors."}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "palette",
      "schema": {
        "type": "object",
        "properties": {
          "colors": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}
        },
        "required": ["colors"],
        "additionalProperties": false
      }
    }
  }
}
```

Structured output depends on the backend and the model. Validate the
returned JSON against your schema before using it.

## Request fields

Every request field is either forwarded to the backend unchanged or
rejected with 400 naming the field. Muse never drops or rewrites a field.

- **GGUF models (`llama-server`).** Muse forwards every field except
  `model` and `stream`, including fields it does not know. This covers
  the OpenAI fields (`stop`, `seed`, `tools`, `tool_choice`,
  `response_format`, `logprobs`, `frequency_penalty`, `presence_penalty`,
  `logit_bias`, `stream_options`, ...) and `llama-server`'s own
  (`top_k`, `min_p`, `repeat_penalty`, `grammar`, `cache_prompt`,
  `chat_template_kwargs`, `reasoning_format`, `n_probs`, `samplers`, ...).
  Refused with 400: `id_slot`, `lora`, and `n` or `n_cmpl` above 1,
  because they steer the shared server process or multiply one request's
  work. `llama-server` validates the rest. When it refuses a request (4xx), muse
  returns the same status with code `backend_rejected` and its message;
  in a stream this is an `error` event. `llama-server` ignores a field
  it does not implement.
- **Vision models (Transformers).** These honour `max_tokens`,
  `temperature`, `top_p` and `seed` only. Any other field is a 400
  `unsupported_parameter` that lists it. `temperature: 0` decodes
  greedily; any other `temperature` or a `top_p` samples.
- **Limits muse enforces (422).** `max_tokens`, `max_completion_tokens`
  and `n_predict` are 1–32,768, and a request may send only one of them
  (400 `conflicting_parameters`). `temperature` is 0–2, `top_p` is 0–1,
  `top_logprobs`, `n_probs` and the raw-completion `logprobs` are 0–20.
  At most 256 messages and 128 tools.
- **Null and `extra_body`.** A field set to `null` counts as absent.
  `extra_body` is not a request field (400): send backend fields at the
  top level. The OpenAI SDK's `extra_body` argument already does this.

To turn off a Qwen-style thinking trace, send
`"chat_template_kwargs": {"enable_thinking": false}`.

## Response fields

Muse returns the backend's response object unchanged except for two
fields. `model` is always the catalog id. `system_fingerprint` is muse's
provenance value, and absent when muse has none. `usage` and
`llama-server`'s `timings` pass through when the backend reports them;
muse never fills in usage numbers. In a stream with
`"stream_options": {"include_usage": true}`, the usage chunk passes through.

## Using the OpenAI SDK against muse

Because the wire contract is OpenAI-compatible, the OpenAI Python SDK
works against muse with no modifications:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-used")

resp = client.chat.completions.create(
    model="qwen3.5-4b-q4",
    messages=[{"role": "user", "content": "hello"}],
)
print(resp.choices[0].message.content)

# Streaming
for chunk in client.chat.completions.create(
    model="qwen3.5-4b-q4",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

For a gateway requiring an inference bearer, pass that credential as
`api_key`. Choose a model whose capabilities support the features you use.

## Vision and raw prompts

For image input, select a model with `supports_vision: true`. A second
image requires `supports_multi_image: true`. The route accepts at most
16 images and applies the [image limits](CONFIG.md#limits-per-modality-request-caps)
and URL fetch policy. For example, after `muse pull smolvlm-instruct`,
send a request with a local image encoded as a data URL.

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-used")
data = base64.b64encode(Path("cat.png").read_bytes()).decode("ascii")
result = client.chat.completions.create(model="smolvlm-instruct", messages=[{
    "role": "user",
    "content": [
        {"type": "text", "text": "What is in the image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    ],
}])
print(result.choices[0].message.content)
```

For a raw continuation, choose a managed `llama-server` model and send
the following JSON to `POST /v1/completions`. Check `supports_completions`
in `/v1/capabilities?model=<id>`. The Transformers vision runtime returns
400 `completions_not_supported` for raw prompts.

```json
{"model":"qwen3.5-4b-q4","prompt":"Once upon a time,","max_tokens":32}
```

Supply a single prompt or a one-element list. The OpenAI SDK's
`client.completions.create` also targets this route. Muse forwards
`/v1/completions` to `llama-server`'s `/v1/completions` and `/completion`
to its native `/completion`, with the body unchanged, under the same field
rules as chat. The native alias is HTTP-only and takes `llama-server`'s
native fields (`n_predict`, `n_probs`, a list `stop`). The generated MCP
tool is `muse_complete`.

## Pulling a chat model

```bash
muse search qwen3 --modality chat/completion --max-size-gb 10
muse pull qwen3.5-4b-q4
# Alternatively, import your own GGUF.
muse pull file:///absolute/path/to/model.gguf
```

GGUF pulls use `LlamaServerModel`. It supervises a local `llama-server`
executable. Set `llama_server.binary_path` for an existing binary, or
configure the [managed build](CONFIG.md#managed-llama-server).

One rule picks the runtime for `hf://repo@variant`. A repo with `.gguf`
files resolves to `llama-server`, whatever its pipeline tag. A repo
without `.gguf` files resolves to the Transformers vision runtime
(`HFVisionLanguageModel`) when it is tagged `image-text-to-text` or has a
known vision `model_type`. A GGUF model is text-only for now (muse does
not pass `--mmproj`), so it reports `supports_vision: false` and image
parts are a 400 `vision_not_supported`.

The variant is required. It is a quantization tag (`q4_k_m`) or the exact
name of one model file in the repo. A tag only selects model weights,
never a vision projector (`mmproj*`). When a tag matches more than one
model file (for example a model and its draft model), the pull fails and
lists the files; name the file instead. A split model needs all shards
for the chosen variant.

## GPU builds of llama-cpp-python

This setting applies to models whose dependencies include
`llama-cpp-python`, which today means decision models. The managed
`llama-server` executable used for GGUF chat has its own build selection.
For Python bindings the default is a source build. To request the
prebuilt CUDA wheel, configure the installer and refresh the affected model.

```bash
muse config set install.llama_cpp_wheel cu130   # or MUSE_LLAMA_CPP_WHEEL=cu130
muse models refresh decision-0.8b-q8           # for a previously pulled model
```

- **What gets installed.** llama-cpp-python comes binary-only from
  `https://abetlen.github.io/llama-cpp-python/whl/cu130`. It is capped at
  the newest version muse has verified (0.3.33), so a loose `>=0.2.90`
  requirement cannot pick up an untested wheel. NVIDIA's pip CUDA 13
  runtime and cuBLAS come with it (`nvidia-cuda-runtime`,
  `nvidia-cublas`, about 580 MB per venv).
- **The CPU build is replaced.** pip counts an existing CPU build of the
  same version as already satisfied. When the refresh finds one, it
  force-reinstalls the wheel without touching its dependencies.
- **Requirements.** Linux x86-64, glibc 2.35 or newer, and an NVIDIA
  driver new enough for CUDA 13 (580+). The CUDA toolkit is not needed.
- **Loading.** The wheel links `libcudart`/`libcublas` but does not ship
  them, and llama.cpp never searches pip's `nvidia/*/lib` directory.
  `muse.core.llama_cuda.prepare_llama_cpp()` loads them before
  `import llama_cpp`. This happens in the decision runtime, the probe and
  the supervisor's GPU capability query. In a CPU-only build it does
  nothing.
- **`cpu` means CPU.** Even with `n_gpu_layers=0`, a CUDA build still
  offloads large host matrix multiplies to the GPU and allocates VRAM. So
  for a model placed on the CPU (`set-device <id> cpu`, or
  `set-gpu-layers <id> 0`), muse hides the CUDA devices from that worker
  before llama.cpp loads.

Unset the setting (`muse config unset install.llama_cpp_wheel`) to go
back to source builds on the next pull or refresh.

## Implementation notes

- The in-process `llama-cpp-python` chat runtime (`LlamaCppModel`) was
  removed. A catalog entry that still names it fails at load with a
  message to run `muse models remove <id>` and `muse pull <uri>`.
- `llama-server` uses the chat template embedded in the GGUF (`--jinja`).
  Muse never passes `--chat-template`. A GGUF without a template gets
  `llama-server`'s own fallback.
- **Context per request.** `capabilities.context_length` is the context
  every request gets. `capabilities.parallel_slots` (default 1) is how
  many requests `llama-server` runs at once. Muse starts it with
  `--ctx-size context_length × parallel_slots --parallel parallel_slots`,
  because `llama-server` divides `--ctx-size` evenly across slots.
- **Slots and queueing.** The worker sends at most `parallel_slots`
  requests to `llama-server` at a time; further requests wait in the
  worker. The gateway's per-model `max_concurrency` cap applies before
  that, so set it to `parallel_slots` to queue the rest at the gateway.
- **Slots and memory.** The KV cache holds `context_length ×
  parallel_slots` tokens. Size `memory_gb` for that total, and probe the
  model again after changing either value.
- Other `llama-server` options a manifest can set: `n_gpu_layers`,
  `n_threads`, `n_threads_batch`, `n_batch`, `flash_attn` (`on`, `off` or
  `auto`), `use_mlock`, `type_k` and `type_v`. The removed options
  `parallel`, `chat_format`, `chat_template`, `no_jinja`, `cont_batching`
  and `cache_prompt` are a load error that names the replacement.
- To set the GPU layer split, use `muse models set-gpu-layers <id> <n>`.
  Zero selects CPU. `--all` requests all layers on GPU and `--clear`
  restores the manifest or runtime default. Reload the model to apply it.
- The HF resolver records a repo's trained maximum (`config.json`
  `max_position_embeddings`) as `capabilities.max_context_length` and
  sets `context_length` to at most 8192 (8192 when unknown). Before 0.63.0 it used
  the full trained maximum, which sized the KV cache for it: Qwen3-0.6B at
  40,960 tokens took 6.65 GB of VRAM instead of 1.66 GB. Re-pull an older
  entry to pick up the cap, or raise `context_length` for long-context work.
