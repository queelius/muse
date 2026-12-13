# Chat Completion modality

Use `GET /v1/capabilities?modality=chat/completion` to choose an enabled
model. The text examples use `muse pull qwen3-8b-q4`.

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
  "model": "qwen3-8b-q4",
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
  "model": "qwen3-8b-q4",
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
  "model": "qwen3-8b-q4",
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

Muse forwards tool definitions and tool choices to the selected backend.
Check the model's `supports_tools` hint and test a complete exchange,
including a tool result, against the deployed model and chat template.

### Earlier llama-cpp-python observations

The following results came from the in-process `llama-cpp-python` runtime.
The managed `llama-server` backend can use a different chat template.

| Capability | Worked in those tests | Less reliable |
|---|---|---|
| Emitting `tool_calls` | Qwen3.5, Hermes-3, Functionary, Llama-3.1+ | Base Llama-2, fine-tunes without tool-aware templates |
| Using the result in the next response | Qwen3.5-9B and larger, Hermes-3, Functionary | Qwen3.5-4B and smaller sometimes ignored the result |

### supports_tools sniffing

The Hugging Face GGUF resolver looks for tool formatting in the tokenizer
template and records `capabilities.supports_tools` when known. Check the
live entry before relying on tools. The vision runtime reports
`supports_tools: false`.

## Structured output

To request a JSON object, set `response_format.type` to `json_object`.

```json
{
  "model": "qwen3-8b-q4",
  "messages": [{"role": "user", "content": "List three colors as a JSON object with a colors array."}],
  "response_format": {"type": "json_object"}
}
```

For more control over the response, supply a JSON schema.

```json
{
  "model": "qwen3-8b-q4",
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

## Sampling parameters

| Field | Accepted values |
|---|---|
| `temperature`, `top_p` | 0–2 and 0–1 respectively |
| `max_tokens` | 1–32,768, subject to the model's context limit |
| `stop`, `seed` | A string or list of stop strings, and an integer seed |
| `logprobs`, `top_logprobs` | Boolean and 0–20 for chat. Raw completions take an integer `logprobs` from 0 to 20. |
| `grammar`, `cache_prompt` | A grammar string and a boolean cache hint on backends that support them |

For backend-specific options, use the HTTP body's `extra_body` object.
It cannot override validated top-level fields or supply alternate token
limits such as `max_new_tokens`. Omitted sampling values use backend defaults.

## Python client

```python
from muse.modalities.chat_completion import ChatClient

c = ChatClient()  # MUSE_SERVER env or http://localhost:8000

# Non-streaming
r = c.chat(
    model="qwen3-8b-q4",
    messages=[{"role": "user", "content": "Capital of France?"}],
)
print(r["choices"][0]["message"]["content"])

# Streaming
for chunk in c.chat_stream(
    model="qwen3-8b-q4",
    messages=[{"role": "user", "content": "Tell me a story"}],
):
    delta = chunk["choices"][0]["delta"].get("content", "")
    print(delta, end="", flush=True)
```

## Using the OpenAI SDK against muse

Because the wire contract is OpenAI-compatible, the OpenAI Python SDK
works against muse with no modifications:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-used")

resp = client.chat.completions.create(
    model="qwen3-8b-q4",
    messages=[{"role": "user", "content": "hello"}],
)
print(resp.choices[0].message.content)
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
from muse.modalities.chat_completion import ChatClient

data = base64.b64encode(Path("cat.png").read_bytes()).decode("ascii")
result = ChatClient().chat(model="smolvlm-instruct", messages=[{
    "role": "user",
    "content": [
        {"type": "text", "text": "What is in the image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
    ],
}])
print(result["choices"][0]["message"]["content"])
```

For a raw continuation, choose a managed `llama-server` model and send
the following JSON to `POST /v1/completions`. Check `supports_completions`
in `/v1/capabilities?model=<id>`. Muse's Transformers vision and legacy
Python chat backends return 400 `completions_not_supported` for raw prompts.

```json
{"model":"qwen3-8b-q4","prompt":"Once upon a time,","max_tokens":32}
```

`ChatClient.complete` and `complete_stream` target that route. Supply a
single prompt or a one-element list. When both token limits are present,
`max_tokens` takes precedence over `n_predict`. The native `/completion`
alias is HTTP-only. The generated MCP tool is `muse_complete`.

## Pulling a chat model

```bash
muse search qwen3 --modality chat/completion --max-size-gb 10
muse pull qwen3-8b-q4
# Alternatively, import your own GGUF.
muse pull file:///absolute/path/to/model.gguf
```

New GGUF pulls from these resolvers use `LlamaServerModel`. It supervises
a local `llama-server` executable. Set `llama_server.binary_path` for an
existing binary, or configure the [managed build](CONFIG.md#managed-llama-server).
The Hugging Face URI requires a quantization variant. A split model needs
all shards for the chosen variant. Supported Hugging Face vision models
use `HFVisionLanguageModel` with Transformers.

## GPU builds of llama-cpp-python

This setting applies to models whose dependencies include
`llama-cpp-python`, including in-process GGUF entries and decision models.
The managed `llama-server` executable has its own build selection.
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
  `import llama_cpp`. This happens in both GGUF runtimes, the probe and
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

- Existing manifests can still use the in-process `LlamaCppModel`.
  Inspect an installation with `muse models info <id>`.
- To set the GPU layer split, use `muse models set-gpu-layers <id> <n>`.
  Zero selects CPU. `--all` requests all layers on GPU and `--clear`
  restores the manifest or runtime default. Reload the model to apply it.
- The HF resolver records a repo's trained maximum (`config.json`
  `max_position_embeddings`) as `capabilities.max_context_length` and
  sets the active `context_length` to at most 8192. Before 0.63.0 it used
  the full trained maximum, which sized the KV cache for it: Qwen3-0.6B at
  40,960 tokens took 6.65 GB of VRAM instead of 1.66 GB. Re-pull an older
  entry to pick up the cap, or raise `context_length` for long-context work.
