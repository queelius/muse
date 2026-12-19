# Pixel-art assets recipe

Use `klein-pixel-art` to generate a sprite and `pixel-tools` to process
sprites, terrain and animation sheets. The `image/pixelart` tools run on
CPU without model weights. If you already have artwork, you can skip the
generation models and go straight to [pixelizing](#2-pixelize-with-a-hard-palette)
or [packing frames](#3c-pack-an-existing-sprite-sheet).

These commands assume a running local gateway with `MUSE_TOKEN` set (see
[Quick start](../README.md#quick-start)), Bash, `jq` and `base64`. Include
`-H "Authorization: Bearer $MUSE_TOKEN"` on each generation and processing
request (or use a scoped token; see [auth](AUTH.md)).

```bash
export MUSE=${MUSE_SERVER:-http://127.0.0.1:8000}
export MUSE_TOKEN=...  # same token configured for `muse serve`
set -o pipefail
muse pull pixel-tools
```

## 1. Generate a sprite

For text-to-image generation, install the GPU model and its adapter.

```bash
muse pull flux2-klein-4b
muse pull klein-pixel-art
```

The curated model prepends `pixel art sprite, ` to your prompt unless the
prompt already contains `pixel art sprite` anywhere (any case). Output is 512x512 and soft: AI "pixel art" is rarely on a
true grid.

```bash
curl -fsS "$MUSE/v1/images/generations" -H 'content-type: application/json' -d '{
  "model": "klein-pixel-art",
  "prompt": "a knight in plate armor, full body, plain background",
  "size": "512x512", "response_format": "b64_json"}' \
  | jq -er '.data[0].b64_json' | base64 -d > knight_raw.png
```

`lora_scale` (extra field, 0 to 2, default 1.0) turns the style up or down per
request. It matches the LoRA card's ComfyUI strength (tested 0.85-1.4): the
curated entry's `lora_scale_factor` (0.0625) maps it to diffusers' adapter
weight, because diffusers applies the adapter's rsLoRA scaling (16x) and
weights of 0.25 or more destroy the image. A LoRA pulled by raw `hf://` URI
gets the same correction automatically: without an explicit
`lora_scale_factor`, muse reads the adapter's safetensors header at load and
uses sqrt(r)/alpha when its `lora_adapter_metadata` declares `use_rslora` and
there are no `.alpha` tensors (1.0 otherwise; the worker log names the factor). Even the top of the allowed range is too much:
at `lora_scale` 2 (adapter weight 0.125) sprites already look soft, with the
background bleeding into them, so stay near 1. `lora_scale: 0` is plain klein,
which with the trigger phrase already draws clean sprites.

## 2. Pixelize with a hard palette

Pixelize snaps the image to a grid, maps it to a palette and makes alpha
binary. Generated sprites have no consistent grid (their "pixels" drift between
about 6 and 10 px), so `grid=auto` usually finds none and keeps all 512x512
pixels. Give the size instead: `target_size=64x64` (about 8 px cells at 512) or
`96x96` for more detail. `grid=auto` is for art that really is on a grid, such
as an upscaled sprite.

```bash
curl -fsS "$MUSE/v1/images/pixelize" -F model=pixel-tools -F image=@knight_raw.png \
  -F target_size=64x64 -F palette=db32 -F response_format=png -o knight.png
```

`-F model=pixel-tools` is optional on all three processing routes.
Without it the server uses its first enabled `image/pixelart` model.

Palettes: `pico-8`, `db16`, `db32`, `endesga-32`, `nes`, `gameboy`, `auto:N`
(N colours picked from the image), `none`, or `#rrggbb,#rrggbb,...`. Useful
extras: `outline=dark` (or `#rrggbb`), `seamless=true` (tileable), `sheet=4x2`
(a 4-column by 2-row grid of cells inside ONE image, sharing one grid and one
palette; when the image does not divide evenly every cell is trimmed to the
smallest, reported as `metadata.cropped`), `preview_scale=8` (nearest-
neighbour enlargement for viewing; use 1 for the game asset). With the default
`response_format=json` the grid, palette and size come back too.

Background keying floods inward from the image border, so background that the
sprite encloses (between a character's legs, inside the crook of an arm,
beside a staff) stays opaque. For characters add `-F remove_enclosed=true`: it
also keys regions of the background colour (same tolerance) that the flood
cannot reach, but only regions of at least 4 art pixels (or 0.05% of the
grid, whichever is larger), so a single background-coloured highlight
survives. Leave it off when the sprite itself has larger areas close to the
background colour (grey armour on a grey backdrop): they would be punched
out. It applies to `background=auto`; an explicit `background=#rrggbb` is
already a global key.

## 3. Autotile a grass fill over dirt

Generate two seamless textures, then hand them to autotile. `base` is what
shows where there is no grass.

```bash
for n in "grass" "dirt"; do
  curl -fsS "$MUSE/v1/images/generations" -H 'content-type: application/json' -d "{
    \"model\": \"klein-pixel-art\", \"size\": \"512x512\", \"response_format\": \"b64_json\",
    \"prompt\": \"seamless $n texture, top-down, pixel art\"}" \
    | jq -er '.data[0].b64_json' | base64 -d > "$n.png"
done
curl -fsS "$MUSE/v1/images/autotile" -F model=pixel-tools \
  -F fill=@grass.png -F base=@dirt.png -F tile_size=48 -F name=grass \
  -F response_format=zip -o grass.zip && unzip -o grass.zip
```

The zip holds `grass_a2.png` (RPG Maker A2 block, 2x3 tiles), `grass_blob47.png`
(47 tiles, 8 wide), `grass.tres` (Godot 4), `grass.tsx` (Tiled) and
`grass_layout.json` (each tile's `x`/`y` in tile units and its neighbour
`mask`). Both tileset files point at `grass_blob47.png`, so keep them together.
Edge options: `edge_width`, `outline`, `highlight`, `roughness`,
`corner_radius`, `seed`, and `palette` to palette-map the result.

To re-cut a block you already have, send it as `a2` instead of `fill`.

## 3b. A 4-direction walk sheet

`klein-pixel-walk` draws a whole character sheet in one 512x512 image: a 4x4
grid whose rows are walking down, left, right and up (3 frames each), with an
arms-raised, two jumping and a lying frame in the last column. It is a LoRA
on the undistilled `flux2-klein-base-4b` (28 steps, guidance 4.0), so pull
both (about 16 GB of weights). The card's template sentence is prepended for
you; describe only the character.

```bash
muse pull flux2-klein-base-4b && muse pull klein-pixel-walk
curl -fsS "$MUSE/v1/images/generations" -H 'content-type: application/json' -d '{
  "model": "klein-pixel-walk", "seed": 7, "response_format": "b64_json",
  "prompt": "A pixel art spritesheet of a witch with long black hair, wearing a pointed black hat and a dark green robe."}' \
  | jq -er '.data[0].b64_json' | base64 -d > witch_sheet_raw.png
curl -fsS "$MUSE/v1/images/pixelize" -F model=pixel-tools -F image=@witch_sheet_raw.png \
  -F sheet=4x4 -F grid=4 -F palette=auto:24 -F response_format=png -o witch_sheet.png
```

`grid=4` is the card's 4x downscale: a 128x128 sheet of 32x32 frames, one
shared palette. This output is on a real grid, so `grid=auto` finds the same
4 px cell. Each sheet takes about 45 s on a 12 GB RTX 3060 once loaded. Back
views are the least consistent frames (hair and headwear drift), as the card
warns. `lora_scale` 0.5 to 1.0 is safe; at 1.5 the sprites smear.

## 3c. Pack an existing sprite sheet

Given `actor.png` with three columns and two rows, make each output
frame 48×48 pixels and align the feet to the bottom. Supply the input
grid as columns by rows. Leave `mirror_mode` at its default to keep
one frame per cell.

```bash
curl -fsS "$MUSE/v1/images/spritesheet" -F image=@actor.png \
  -F grid=3x2 -F frame_size=48x48 -F align=bottom \
  -F response_format=zip -o actor.zip
unzip -l actor.zip
```

The ZIP includes `atlas.png`, each individual frame under `cells/` and a
`layout.json` file. Set `response_format=png` for just the sheet.

## 4. Import

- **Godot 4.** Drop `grass.tres` and `grass_blob47.png` into the project, then
  use the TileSet in a TileMapLayer. It is set up with a terrain set (match
  corners and sides), so paint with the Terrains tab.
- **Tiled.** Map > Add External Tileset, choose `grass.tsx`. It defines a
  wang set over the blob-47 sheet; pick it in the Terrain Sets view.
- **RPG Maker MZ.** `grass_a2.png` is the A2 layout (2x3 tiles). In the
  Database, Tilesets tab, load it into an A2 slot (A2 ground autotile)
  and paint with the Map Editor as usual. Use `tile_size=48` for MZ.

## Through MCP

Use `muse_pixelize_image` for palette cleanup, `muse_autotile` for tilesets
and `muse_bake_spritesheet` for `POST /v1/images/spritesheet`. Supply
`image_path` for a sprite sheet, or the corresponding `image_url`.
Autotile accepts `a2_path` or the `fill_path` and `base_path` inputs.
Its MCP default is `response_format=zip` so the tileset files keep
their references to `<name>_blob47.png`. Unzip the saved bundle together.

## Notes

- The pull probe checks that the probe image (and the reference edit, on
  klein) is neither flat nor noise (std of luminance >= 2, lag-1
  autocorrelation >= 0.5), so a LoRA that only draws noise at its default
  `lora_scale` fails the pull and is left disabled. The message reports
  both numbers; fix the scale (for example `lora_scale_factor`) and run
  `muse models probe <id>` then `muse models enable <id>`.
- A klein LoRA that has not been probed (for example a non-curated `hf://`
  pull with `--no-probe`) is sized from its base's estimate, not from the
  0.33 GB adapter: the probe measurement (or `memory_gb`) of the catalog
  entry its base names, by muse id or, for a raw `hf://` pull, by the
  base's Hub repo (`flux2-klein-4b` carries
  `black-forest-labs/FLUX.2-klein-4B`). If that base has no `memory_gb`
  and no probe measurement, or is not pulled, the LoRA is sized from its
  own adapter weights and starts under-sized until probed: use the curated
  id or let the pull probe run, which measures the real base+adapter peak
  (later loads self-heal the estimate upward).
- Input side is capped by `limits.pixelart_max_input_side` (default 4096), and
  so is the pixelize preview's long side (art size x `preview_scale`): both are
  413 `input_too_large`, checked before the preview is allocated.
- `scripts/bench/pixel_compare.py --server $MUSE --cases scripts/bench/pixel_cases.yaml
  --out /tmp/pixel` renders a contact sheet (raw vs pixelized, and a random
  16x12 map painted from the blob tiles) for judging a model or palette.
  `scripts/bench/pixel_walk_cases.yaml` does the same for four walk sheets.
