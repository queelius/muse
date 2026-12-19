# Writing a Muse model script

A Python file can add a model to an existing modality. Muse imports
scripts during discovery, so only install code you trust. Keep large
dependencies inside the runtime constructor or a method.

## Run a model without downloading weights

Save this file as `~/.muse/models/text_stats.py`. It demonstrates the
`embedding/text` protocol by counting characters, words and digits.
These vectors are useful for testing the API. For semantic search, use
a trained embedding model such as `all-minilm-l6-v2`.

```python
MANIFEST = {
    "model_id": "text-stats-demo",
    "modality": "embedding/text",
    "weights": "none",
    "description": "Count characters, words and digits in a string",
    "capabilities": {"device": "cpu", "dimensions": 3, "memory_gb": 0.5},
}


class Model:
    model_id = MANIFEST["model_id"]
    dimensions = 3

    def __init__(self, **kwargs):
        pass  # This example needs no weights or device setup.

    def embed(self, input, *, dimensions=None, **kwargs):
        from muse.modalities.embedding_text import EmbeddingResult

        texts = [input] if isinstance(input, str) else input
        vectors = []
        for text in texts:
            counts = [len(text), len(text.split()), sum(c.isdigit() for c in text)]
            vectors.append([float(n) for n in counts[:dimensions]])
        return EmbeddingResult(
            embeddings=vectors,
            dimensions=len(vectors[0]),
            model_id=self.model_id,
            prompt_tokens=sum(len(t.split()) for t in texts),
        )
```

Start a gateway with a bearer token (or keep an already-running gateway),
then pull the script through it from a second terminal. Muse watches the
model script directories and reloads newly dropped-in, edited, or removed
scripts on the next lookup, so you do not need to restart `muse serve`.

```bash
export MUSE_TOKEN="$(openssl rand -hex 32)"
muse serve --host 127.0.0.1 --port 8000
```

From a second terminal with the same `MUSE_TOKEN`, pull the script, check
the model ID, and send a request.

```bash
export MUSE_TOKEN=...  # same value as the server
muse pull text-stats-demo
curl -fsS -H "Authorization: Bearer $MUSE_TOKEN" \
  'http://127.0.0.1:8000/v1/capabilities?model=text-stats-demo'
curl -fsS http://127.0.0.1:8000/v1/embeddings \
  -H "Authorization: Bearer $MUSE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"model":"text-stats-demo","input":"Muse 12"}'
```

Expect `data[0].embedding` to contain `[7.0, 2.0, 2.0]`. The model runs
on the CPU. The first pull sets up the Python environment and can require
network access for dependencies. See [agent discovery](AGENT_DISCOVERY.md)
and [auth](AUTH.md) for scoped credentials.

## MANIFEST schema

| Field | What to supply |
|---|---|
| `model_id` | A unique catalog ID, conventionally kebab-case. |
| `modality` | The exact tag of an installed modality such as `audio/speech`. |
| `hf_repo` | A Hub repository in `owner/name` form for a model with weights. |
| `weights` | Use `"none"` to opt out of weight downloads. |
| `description`, `license` | A short description and the applicable license. |
| `summary`, `strengths`, `limits`, `quality_tier` | Help clients choose models. Tiers are `best`, `good` and `draft`. |
| `pip_extras`, `system_packages` | Python dependencies and required system tools. |
| `capabilities` | Device, memory estimate, feature flags and limits used by the modality. |

For a weightless script, omit `hf_repo`, `revision`, `allow_patterns` and
`hf_artifacts`. Set a positive `capabilities.memory_gb` so the scheduler
can budget for the process. The pull creates an empty
`<catalog>/local/<model_id>` directory and records the script digest and
Muse version. The model has no weight revision. Use `X-Muse-Model-Artifacts`
to identify the code and running Muse version. See
[pixel-tools](../src/muse/models/pixel_tools.py) for a bundled
example.

`/v1/models` includes manifest capabilities. `/v1/capabilities` filters
them through [capability_keys.py](../src/muse/core/capability_keys.py).
Use public keys such as `voices`, `sample_rate`, `dimensions` or
`supports_inpainting` where appropriate. Classify any new bundled keys
and keep credentials out of the manifest.

## The `Model` class

Expose a class as `Model`. This can be an import alias such as
`from my_package import Embedder as Model`. Match the protocol in
`src/muse/modalities/<name>/protocol.py`. For example, `EmbeddingsModel`
declares `model_id`, `dimensions` and `embed`.

Accept the loader's keyword arguments, including `hf_repo`, `local_dir`
and `device`. Load downloaded weights from `local_dir`. Defer imports of
Torch, Transformers or Diffusers until the worker initializes the model.

## Scan order and troubleshooting

Muse checks `src/muse/models/`, `~/.muse/models/` and then the directory
in `MUSE_MODELS_DIR`. The first script for an ID wins. Choose a new ID
to avoid a collision with a bundled model. Files beginning with `_`
are ignored. Muse logs import failures and skips the broken file.

To inspect discovery for the user directory alone, run this in the
same environment as the CLI.

```python
from pathlib import Path
from muse.core.discovery import discover_models

print(sorted(discover_models([Path.home() / ".muse" / "models"])))
```

If the ID is missing, check the logs for `skipping model script` and
verify that the script exposes both `MANIFEST` and `Model`. To introduce a
new request shape, see [adding a modality](MODALITIES.md#adding-a-modality).

## Publishing a package for muse

To share a model, and a modality if it needs new routes, put the code in a
GitHub repository with a `muse.yaml` header at its root. One repository can
hold several packages. Others then pull it at a commit:

```bash
muse pull github://you/muse-tools/text-stats --revision v1.0.0
```

1. Put the model code in a directory that is a Python package, for example
   `text_stats/` with an `__init__.py` and a `model.py` holding `Model`.
   The class follows the same rules as a script's `Model`.
2. Declare it in `muse.yaml`. The header replaces the script's `MANIFEST`:

   ```yaml
   packages:
     - id: text-stats
       model:
         model_id: text-stats-demo
         modality: embedding/text
         path: text_stats
         entry: text_stats.model:Model
         weights: none
         description: Count characters, words and digits in a string
         capabilities: {device: cpu, dimensions: 3, memory_gb: 0.5}
   ```

3. For new routes, add a modality directory that exports `MODALITY`,
   `build_router` and a literal `DISCOVERY`, as described in
   [adding a modality](MODALITIES.md#adding-a-modality), and name it under
   `modality.path`. Import it by its directory name, not as
   `muse.modalities.<name>`.
4. Commit, tag and test with `muse pull github://you/repo/<package id>`.

Muse reads the header without running your code, then runs it with the
server's privileges, so pullers must trust the repository. The full schema
and the install steps are in [GitHub packages](RESOLVERS.md#github-packages).
