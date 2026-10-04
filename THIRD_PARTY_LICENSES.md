# Third-party licenses

Pelak's original code is MIT-licensed (see [LICENSE](LICENSE)). The
dependencies below remain subject to **their own licenses**; this file
documents compatibility and gives attribution.

## Runtime dependencies

| Package | License | Notes |
|---------|---------|-------|
| numpy | BSD-3-Clause | |
| opencv-python-headless | Apache-2.0 | |
| pydantic | MIT | |
| PyYAML | MIT | |
| Pillow | MIT-CMU-II (HPND variant) | |
| typer | MIT | |
| rich | MIT | |
| arabic-reshaper | MIT | |
| python-bidi | Apache-2.0 | |

## Optional extras

| Package | License | Notes |
|---------|---------|-------|
| fastapi | MIT | `[api]` extra |
| uvicorn | BSD-3-Clause | `[api]` extra |
| python-multipart | Apache-2.0 | `[api]` extra |
| streamlit | Apache-2.0 | `[ui]` extra |
| ultralytics | **AGPL-3.0** | `[yolo]` extra — AGPL applies to your use of ultralytics; the Pelak core never imports it |
| pytesseract | Apache-2.0 | `[ocr-tesseract]` extra; the Tesseract engine itself is Apache-2.0 |

## Bundled assets

| Asset | License | Source |
|-------|---------|--------|
| Vazirmatn font (Regular/Bold) | SIL OFL 1.1 | https://github.com/rastikerdar/vazirmatn |

## Domain data

The Iranian plate letter set, province codes, and category colours were
compiled from the Persian Wikipedia article
[«پلاک خودرو در ایران»](https://fa.wikipedia.org/wiki/پلاک_خودرو_در_ایران)
(accessed 2026-10-04) — factual government numbering schemes, used for
engineering purposes. See `pelak/parsing/data/*.yaml` for the machine-readable
form with sources recorded.

## Important note on YOLO weights

Pelak ships **no** pretrained weights. If you register third-party ANPR
weights, verify their license permits your use before redistribution.
