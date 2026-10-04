# شروع سریع (فارسی)

## تولید داده‌ی نمونه و تست

```bash
pelak dataset generate-synthetic demo --count 4
pelak image demo/images/demo_0000.png --output out --annotated --csv
```

## ویدیو با ردیابی

```python
from pelak import PelakEngine

engine = PelakEngine.default()
result = engine.process_video("traffic.mp4")
for track in result.tracks:
    print(track.track_id, track.final_text, track.temporal_confidence)
```

## API و رابط وب

```bash
uvicorn api.main:app --reload     # سرویس REST در /docs
streamlit run web/app.py         # دموی وب با پشتیبانی راست‌به‌چپ
```

نکته: خروجی JSON همیشه یونیکد درست فارسی دارد (`ensure_ascii=false`).
