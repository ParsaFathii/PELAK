# Configuration reference

Everything Pelak does is driven by one validated settings object
(`pelak.config.schemas.PelakSettings`, Pydantic). Unknown keys are rejected,
so a typo fails fast instead of silently doing nothing.

## Precedence

Lowest → highest:

1. Field defaults (baked into the schema below)
2. A base profile YAML — `default`, `cpu` or `gpu`, bundled with the package
3. Your YAML file (`PelakEngine.from_config("my.yaml")`, or the shorthand
   names `default` / `cpu` / `gpu`)
4. Programmatic overrides (nested dict or `load_settings(..., detector={...})`)

The bundled profiles live in [`configs/`](../configs) (repo) and ship inside
the package at `pelak/configs/`:

| Profile | When |
| --- | --- |
| `default` | balanced quality/speed on CPU |
| `cpu` | slower machines — smaller inputs, more frame skipping |
| `gpu` | YOLO backend with your own weights (`weights_path` is yours to fill) |

## Sections and keys

### `detector`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `classical` | `classical` (bundled) or `yolo` (optional extra) |
| `weights_path` | — | local weights file, YOLO backend only |
| `weights_sha256` | — | expected checksum for the weights file |
| `confidence_threshold` | `0.30` | detection floor in [0, 1] |
| `iou_threshold` | `0.45` | NMS overlap threshold |
| `image_size` | `960` | inference input size in px |
| `max_detections` | `16` | candidates kept per frame |
| `device` | `auto` | passed to the YOLO backend |
| `half_precision` | `false` | FP16 inference, GPU only |
| `min_plate_height_px` | `18` | geometry filter floor |
| `aspect_ratio_range` | `(2.2, 6.5)` | accepted plate width/height ratio |

### `preprocessing`

| Key | Default | Meaning |
| --- | --- | --- |
| `grayscale` | `true` | convert before detection |
| `illumination_correction` | `false` | measured to hurt template OCR strokes — off by default |
| `denoise` | `false` | |
| `sharpen` | `false` | enabled by the `quality` performance mode |
| `resize_height_px` | `96` | working resolution |
| `perspective_correction` | `true` | warp to the canonical 602×128 crop |
| `max_geometry_angle_deg` | `45.0` | reject implausible quads beyond this |

### `ocr`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `template` | `template` (bundled) or `tesseract` (optional extra) |
| `character_confidence_floor` | `0.35` | below this a slot is marked uncertain |
| `min_characters` / `max_characters` | `4` / `12` | plate length sanity window |
| `tesseract_config` | `--psm 7` | tesseract page-segmentation flags |

### `tracking`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | video mode: IoU matching + temporal majority voting |
| `iou_match_threshold` | `0.30` | frame-to-frame association |
| `max_lost_frames` | `15` | track survives this many misses |
| `min_observations` | `2` | frames before a track is confirmed |
| `keep_history` | `false` | retain per-frame observations |

### `video`

| Key | Default | Meaning |
| --- | --- | --- |
| `sample_stride` | `2` | process every Nth frame |
| `redetect_interval` | `8` | force full re-detection every N frames |
| `max_frames` | `0` | `0` = no limit |
| `output_annotated` | `false` | write annotated frames |
| `max_side_px` | `1280` | downscale larger frames before processing |

### `performance`

| Key | Default | Meaning |
| --- | --- | --- |
| `mode` | `balanced` | `quality`, `balanced` or `speed` |

Modes only touch keys you did not set yourself:

- `quality` — `image_size ≥ 1280`, `sample_stride = 1`, `sharpen = true`
- `speed` — `image_size ≤ 640`, `sample_stride ≥ 3`, `denoise = false`

### `logging`

| Key | Default | Meaning |
| --- | --- | --- |
| `level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` / `CRITICAL` |
| `file_path` | — | also log to a file |
| `rich_console` | `true` | formatted console output |

## Verifying your own file

```bash
python -c "from pelak.config.settings import load_settings; print(load_settings('my.yaml'))"
```

Invalid values, or keys that don't exist, raise `ConfigurationError` with the
offending field named.
