# Models

**No pretrained weights ship with Pelak** — licensing of third-party ANPR
weights is usually unclear and bundling arbitrary downloads without
integrity pins is unsafe.

## Registering your own detector

Edit `pelak/models/registry.yaml`:

```yaml
models:
  my-plate-yolo:
    kind: detector
    description: "YOLOv8n trained on my Iranian plate dataset"
    license: "yours"
    url: "https://internal.example.com/my-plate-yolo.pt"   # optional
    sha256: "<sha256 of the file>"                          # required for download
    filename: my-plate-yolo.pt
    local_path: models/weights/my-plate-yolo.pt              # optional
```

Then:

```bash
pelak models list
pelak models verify my-plate-yolo
pelak models download my-plate-yolo     # pinned URL + checksum only
```

A SHA-256 for a local file via Python:

```bash
python -c "from pelak.models.manager import ModelManager; print(ModelManager().checksum('models/weights/my-plate-yolo.pt'))"
```

`downloads/` and `models/weights/*.pt` are gitignored — large binaries
never enter git history.
