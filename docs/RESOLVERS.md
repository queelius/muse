# Resolvers

A **resolver** translates a URI like `hf://Qwen/Qwen3-8B-GGUF@q4_k_m`
into a `ResolvedModel` (synthesized MANIFEST + backend class path +
downloader function) so muse can pull the model without a hand-written
`.py` script. Resolvers also expose `search()` for discovering models.

Use a [model script](MODEL_SCRIPTS.md) when a backend needs custom code.
Use a resolver for a family of models sharing a runtime. Muse ships
resolvers for Hugging Face, local GGUF files and code packages on GitHub.

## Providers

A provider is a resolver registered under one URI scheme. Muse ships three:
`hf://` (Hugging Face Hub), `file://` (local GGUF files) and `github://`
(code packages, see [GitHub packages](#github-packages)). Every
provider follows one contract, written in `muse.core.resolvers.Resolver`:

1. **Options.** A provider lists the shared options it honours:
   `modality`, `revision` and `base` (`base_override` in code). A set
   option the provider does not honour is an error with the reason. It is
   never ignored. `--id` and `--no-probe` apply to every resolver pull.
2. **Revisions.** `--revision` takes a commit, a tag or a branch. The
   provider resolves it to one immutable commit before anything is
   downloaded. That commit is installed, stored in the catalog and
   reported in `X-Muse-Model-Revision`. An unknown revision is an error
   (exit 2) and nothing is downloaded.
3. **Identity.** `resolve` returns an immutable identity: a 40-character
   commit for the Hub or GitHub, or a SHA-256 for every local file.

| Provider | Options | Identity |
|---|---|---|
| `hf://` | `modality`, `revision`, `base` | Hub commit |
| `file://` | `modality` | SHA-256 of each shard |
| `github://` | `revision` | Git commit, plus a SHA-256 of the installed files |

`file://` refuses `--revision`. A local file has no revisions; muse
identifies it by the hashes of its contents, recorded at pull time.

### Pins

Every curated URI entry pins a full commit with `revision:`, and every
bundled script with weights pins one in its MANIFEST. The pull fetches the
pinned commit, even after the repo's main branch has moved. A curated pull
with `--revision` (for example `--revision main`) installs that revision
instead; following a branch is the caller's choice for one pull.

Some repos are supported only at one reviewed commit. A curated entry that
enables `trust_remote_code` is one, and an HF plugin pins one with
`pinned_revision` (the decision models do this). For those, a `--revision`
that resolves to a different commit is an error naming both commits.

`python scripts/check_curated_pins.py` (or `--json`) asks the Hub for each
pinned repo's default-branch commit and lists the pins that are behind. It
is read-only; moving a pin is a reviewed edit.

### Re-pulls

- `muse pull <id>` for a model pulled from an uncurated URI reinstalls the
  commit it is installed at. Pass `--revision` to move it.
- `muse pull <curated-id>` uses the entry's pin unless `--revision` is given.
- `muse pull <uri>` uses the default branch, or a plugin pin.

The CLI says which happened: `<id> installed at revision <commit>`,
`<id> stays at revision <commit>`, or
`<id> updated from revision <old> to <new>`.

The installed providers and their options are published in
`GET /v1/capabilities` (`server.pull`) and in one line of `/llms.txt`.

## GitHub packages

A GitHub repository can offer muse one or more packages. Each package
provides one model and, optionally, the modality package that model serves.
The repository describes them in a `muse.yaml` file at its root. Muse reads
that header as data at a pinned commit, the way it reads a GGUF header, and
then installs the code with the same mechanism for every package.

```bash
muse pull github://acme/muse-tools/pixel-tools --revision v1.2.0
muse pull github://acme/muse-tools/shout          # default branch
```

### URI and options

- The URI is `github://owner/repo/<package id>`. A URI without a package id
  works only when the header declares exactly one package. Otherwise the
  error lists the package ids.
- `--revision` takes a commit, a tag or a branch. Muse resolves it to one
  full commit before anything is installed, and stores only that commit.
  A name that is both a branch and a tag is an error, as is an abbreviated
  commit. Without `--revision` the pull uses the default branch. A curated
  entry pins its commit with `revision:`.
- `--modality` and `--base` are refused with a reason. The header declares
  the modality, and a package is not a LoRA adapter.
- `--id` installs the model under another catalog id, as for any provider.
- A bare-id re-pull (`muse pull <id>`) reinstalls the installed commit.

### The header

The schema is strict. An unknown key or a wrong type is an error that names
the file and the key.

| Key | Required | Meaning |
|---|---|---|
| `packages` | yes | A non-empty list of packages. |
| `packages[].id` | yes | Lowercase id used in the URI. Unique in the file. |
| `packages[].model` | yes | The model the package provides (below). |
| `packages[].modality.path` | no | Directory of a modality package the package brings. |
| `model.model_id` | yes | Catalog id. Unique in the file. |
| `model.modality` | yes | Modality tag. It must equal the `MODALITY` of the package's own modality, or name an installed modality. |
| `model.path` | yes | Directory holding the model code. It is a Python package. |
| `model.entry` | yes | `module:Class` of the `Model` class. The module starts with the directory name of `path`. |
| `model.weights` | yes | `none`, or `hf://owner/repo@<full 40-character commit>`. |
| `model.capabilities` | yes | Passed to the `Model` constructor. `weights: none` requires a positive `memory_gb`. |
| `model.requirements` | no | pip requirements installed into the model's venv. |
| `model.description`, `license`, `summary`, `strengths`, `limits`, `quality_tier` | no | Shown in `/v1/models` and `/v1/capabilities`. |

Paths are relative to the repository root and the last directory name is a
Python identifier. A modality directory must export `MODALITY`,
`build_router` and a literal `DISCOVERY`, exactly as a bundled modality does
(see [adding a modality](MODALITIES.md#adding-a-modality)).

A complete example with two packages:

```yaml
packages:
  # A model in a modality muse already has.
  - id: echo-tools
    model:
      model_id: echo-tools
      modality: audio/process
      path: echo_tools
      entry: echo_tools.model:Model
      requirements: ["numpy", "scipy"]
      weights: none
      description: Echo and delay effects. CPU, no weights.
      license: MIT
      quality_tier: good
      capabilities:
        device: cpu
        memory_gb: 0.5
        supports_echo: true

  # A model that brings its own modality with new routes.
  - id: shout
    model:
      model_id: shout
      modality: text/shout
      path: shout
      entry: shout.model:Model
      weights: hf://acme/shout-weights@0123456789abcdef0123456789abcdef01234567
      license: Apache-2.0
      capabilities:
        device: auto
        memory_gb: 2.0
    modality:
      path: modalities/text_shout
```

### Resolve, install and load

1. **Resolve.** Muse fetches the commit's git objects and reads
   `muse.yaml`, and the modality's `__init__.py` when the package brings one.
   It parses both without running them. It checks the `MODALITY` literal,
   the `DISCOVERY` literal and that `build_router` is defined.
2. **Checks before install.** A model id that names a bundled script, or a
   catalog entry from another source, is refused. A modality tag that the
   bundled tree or `$MUSE_MODALITIES_DIR` already has is refused. Another
   package may bring the same modality only from the same repository,
   commit and directory.
3. **Notice.** The pull log states the repository and commit and that muse
   will execute the package's code with the server's privileges. There is
   no sandbox. Pull is an admin operation.
4. **Install.** Muse checks out only the declared directories at the
   commit, into the model's venv under `muse-sources/`, using the same
   sparse checkout as a manifest's `python_sources`. A `.pth` file puts the
   model directory's parent on the venv's import path. pip installs the
   requirements. `weights: none` creates an empty `local_dir`. Hub weights
   download through the normal Hub path at the pinned commit.
5. **Record.** The catalog stores the URI as `source`, the commit as
   `revision`, and a receipt item
   `{kind: git, repo, revision, paths, files_sha256}`. `files_sha256` is a
   SHA-256 over every installed file of the declared directories, in sorted
   order, with `__pycache__` skipped.
6. **Load.** Before a model loads, and before its modality is offered to
   discovery, muse recomputes the hash. A mismatch is a load error that says
   to pull again.

Provenance reports the code commit as `X-Muse-Model-Revision`. The
components in `/v1/capabilities` are a `code` component for
`github.com/owner/repo` at the commit, plus a `weights` component for Hub
weights. `X-Muse-Model-Artifacts` is a digest over the components and the
file hash.

### A new modality without a restart

The gateway reads modality routes from `muse.core.discovery`. The scan
roots include the modality directory of every installed package, and the
caches follow the catalog file. So after a pull, `/v1/capabilities`,
`/llms.txt`, `/openapi.json`, the generated MCP tools and the gateway's
route check all show the new modality, and its first request starts a
worker that mounts its router. No restart is needed. The one exception is a
modality that also exports `build_light_router`: the gateway mounts those
model-free routes at startup, so that pull says to restart `muse serve`.

### Removal

`muse models remove <id>` drops the catalog entry, which removes the
model's modality from discovery unless another installed model brings the
same one. `--purge` also deletes the venv, which holds the checkout, and
the empty `local_dir`.

## URI format

```
<scheme>://<source-specific-id>[@<variant>]
```

- `scheme`: registered resolver name (e.g. `hf`)
- `source-specific-id`: whatever the resolver expects (e.g. `org/repo` for HF)
- `@variant`: optional, used by resolvers that have multiple files per source
  (e.g. GGUF quantizations: `q4_k_m`, `q8_0`, `f16`)

Examples:

```
hf://Qwen/Qwen3-8B-GGUF@q4_k_m         # GGUF chat model
hf://Qwen/Qwen3-Embedding-0.6B          # sentence-transformers embedder
hf://sentence-transformers/all-MiniLM-L6-v2
file:///absolute/path/to/model.gguf
github://acme/muse-tools/pixel-tools   # package in a muse.yaml header
```

## Local GGUF files

```bash
muse search qwen --backend file
muse pull 'file://~/models/chat.gguf'
```

Local search scans `paths.gguf_dir` (default `~/.muse/gguf`). For a pull,
use an absolute path or `~/...`. A directory can contain one model or
one complete split-shard set. The resolver stages the selected files under
the Muse weights directory and records their provenance. The resulting
`chat/completion` entry uses the [managed llama-server runtime](CHAT_COMPLETION.md#pulling-a-chat-model).

## How HF resolution works

The HF resolver discovers per-modality plugins at startup. Each
modality contributes a `hf.py` file next to its `__init__.py`
exporting an `HF_PLUGIN: dict` (sniff/resolve/search + metadata).

When you run `muse pull hf://Org/Repo[@variant]`, Muse reads Hub metadata
and resolves a full commit ID. It asks plugins in ascending order by
priority and modality. The first matching `sniff(info)` wins. A curated
entry can request a specific modality directly, skipping the sniff step.
The plugin returns a manifest and downloader pinned to that commit.
Muse verifies the repository and revision before downloading.

Muse does not guess from repository names. A plugin decides only from
deterministic metadata: the `pipeline_tag`, library tags, file names, the
diffusers pipeline class and the transformers config (`model_type`,
`architectures`). If no plugin can decide, the pull fails, names the
metadata it saw and lists the installed modalities. Choose one with
`--modality`:

```
$ muse pull hf://Org/some-t5-translator
error: cannot determine the modality of 'Org/some-t5-translator' from its Hub metadata (...); muse does not guess from repository names. Pass --modality <tag> to pull it as one of: ...
$ muse pull hf://Org/some-t5-translator --modality text/translation
```

`--modality` skips the sniff and uses that modality's plugin. It accepts
only installed modality tags and only `hf://` and other URIs. A re-pull of
a resolver-pulled model reuses the modality recorded in its manifest. A
plugin can still refuse a repo its runtime cannot serve; for example,
`video/generation` needs a known diffusers pipeline class.

Capabilities follow the same rule. A value comes from the repo's config
(for example a Marian tokenizer's `source_lang` / `target_lang`, or the
`is_distilled` flag of a FLUX.2 klein pipeline), is detected by the runtime
at load, or is measured by the probe. Values that only a person can know,
such as step and guidance presets for a turbo checkpoint, live in
`src/muse/curated.yaml`.

`muse search foo --modality M` consults plugins for that modality.
Without the filter all search plugins participate. Search labels each row
from the repo's tags; a row whose modality the tags do not settle is
labelled `unknown`. See
[authoring HF plugins](HF_PLUGINS.md) for a tested example.

A repo with `.gguf` files resolves to the managed `llama-server` chat
runtime, whatever its pipeline tag. GGUF repositories require a variant
so you can choose the memory and quality tradeoff. Omitting it lists the
available quantizations. A variant selects model weights only, never a
vision projector (`mmproj*`). When it matches more than one model file,
the pull fails and lists them; then use the exact file name as the
variant (`hf://org/repo@Model-Q8_0.gguf`).

```
$ muse pull hf://Qwen/Qwen3-8B-GGUF
error: variant required for GGUF repo Qwen/Qwen3-8B-GGUF; available: ['q4_k_m', 'q5_k_m', 'q6_k', 'q8_0']
```

For sentence-transformers, repos are monolithic so `@variant` is not used.

### Capability sniffing

When resolving a GGUF, the resolver reads the chat template in the repo's
`tokenizer_config.json`. `capabilities.supports_tools` is true when the
template formats tools, false when it does not, and absent when the repo
has no template. It also records `supports_vision: false`,
`parallel_slots: 1` and `context_length`. Surfaced via `/v1/models`:

```json
{
  "id": "qwen3.5-9b-gguf-q4-k-m",
  "modality": "chat/completion",
  "supports_tools": true,
  "gguf_file": "Qwen3.5-9B-Q4_K_M.gguf"
}
```

Test a full tool exchange with your model before relying on tools.

## Searching

```
muse search <query> [--modality <tag>]
                    [--limit N] [--sort {downloads, lastModified, likes}]
                    [--max-size-gb F] [--backend B]
```

Queries the HF Hub via `HfApi.list_models` with the appropriate filter,
prints a compact aligned table:

```
$ muse search qwen3 --modality chat/completion --max-size-gb 10 --limit 5
  hf://Qwen/Qwen3-8B-GGUF@q4_k_m                              4.5 GB  dl=    1,234,567  apache-2.0       Qwen/Qwen3-8B-GGUF (q4_k_m)
  hf://Qwen/Qwen3-8B-GGUF@q5_k_m                              5.6 GB  dl=    1,234,567  apache-2.0       Qwen/Qwen3-8B-GGUF (q5_k_m)
  ...
```

For GGUF results, **each variant in a repo is a separate row** so the
user can see sizes and pick by hand. For sentence-transformers, one
row per repo (no variants).

## Pulling

```
muse pull <uri> [--modality <tag>] [--revision <rev>] [--id <new-id>]
                [--base <base>] [--no-probe]
```

The resolver builds a manifest, selects a backend and stages the chosen
artifacts. Muse installs the model environment and persists the manifest
and source in the catalog. For Hugging Face GGUF models, the selected
variant can include multiple shards. The pull runs a probe by default.
A failed probe leaves the model disabled.

A running gateway can discover the enabled entry on the next listing or
inference request. Use `muse models warmup <id>` to load it ahead of time.
Bundled scripts and curated entries own their model IDs. A resolver URI
for another source needs a different ID, which you can select with
`muse pull <uri> --id <new-id>`. A resolver cannot replace a bundled model
script.

Models that require publisher Python need a reviewed manifest authorizing
the exact repository and immutable commit. Curated entries pin a separate
Transformers code repository with `code_revision` and `capabilities.code_repo`.
Muse checks these pins before constructing the backend.

A LoRA pull records the base repository and commit alongside the adapter.
When several revisions of a repository are installed, select the desired
catalog ID with `--base`. A local `file://` GGUF pull copies every shard into
one private snapshot identified by their names, sizes and SHA-256 hashes.
Re-pull older LoRA and local GGUF entries with `muse pull <id>` to record
the required snapshots before loading them.

## Writing a new resolver

If the weights live on the Hub, start with an [HF plugin](HF_PLUGINS.md).
For another source, follow `src/muse/core/resolvers_file.py`.

1. Subclass `muse.core.resolvers.Resolver` and choose a unique `scheme`.
   `parse_uri(uri)` returns the scheme, reference and optional variant.
   It splits at the last `@`.
2. Implement `resolve(self, uri, **options)`. Return a `ResolvedModel`
   with a manifest, a `module:Class` backend path and a downloader that
   accepts a cache directory and returns the weights path. List the shared
   options you honour in `options` and give a reason for the others in
   `unsupported_reasons`; dispatch refuses the rest. Return a commit or
   per-file hashes (see [Providers](#providers)). Record the provenance of
   every downloaded artifact.
3. Implement `search(self, query, **filters)`. Yield a `SearchResult` per
   pullable URI with its `model_id` and `modality`. Supply `size_gb` when
   known so `--max-size-gb` can filter it.
4. Call `register_resolver(YourResolver())` in the new module. Register
   it alongside the built-ins in `builtin_providers` in
   `src/muse/core/resolvers.py`, which the pull and search handlers in
   `src/muse/admin/manage.py` call. A later registration for the same
   scheme replaces the previous one.

Check registration without downloading weights, then test that
`muse search <query> --backend <scheme>` produces a URI that `muse pull`
can resolve.

```python
from muse.core import resolvers_file
from muse.core.resolvers import get_resolver, parse_uri

uri = "file:///tmp/model.gguf"
assert parse_uri(uri) == ("file", "/tmp/model.gguf", None)
assert isinstance(get_resolver(uri), resolvers_file.FileResolver)
```
