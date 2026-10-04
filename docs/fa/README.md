# پلاک‌یاب | Pelak

سیستم تشخیص پلاک خودروی ایران — تشخیص، اصلاح پرسپکتیو، OCR، تجزیه‌ی فرمت
پلاک، ردیابی و خروجی ساختاریافته.

## چرا این پروژه؟

پلاک ایرانی یک مسئله‌ی دامنه‌محور است، نه OCR عمومی:

- رقم‌های فارسی و حروفی که OCRهای عمومی ضعیف می‌خوانند
- گرامر مشخص: `[۲ رقم][حرف][۳ رقم][کد استان]`
- حروف اختصاصی هر دسته (ت تاکسی، ا دولتی، پ پلیس، …)
- کدهای استانی که بین چند استان مشترک‌اند (مثلاً ۳۸ هم تهران هم البرز)
- صفرِ فارسی که به شکل نقطه رندر می‌شود

## شروع سریع

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pelak doctor
pelak image samples/images/sample_0000.png --output out --annotated
```

## استفاده در پایتون

```python
from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("traffic.jpg")
for plate in result.results:
    print(plate.plate.to_persian(), plate.confidence.final)
```

## صداقت در اعداد

همه‌ی اعداد این پروژه اندازه‌گیری‌شده و قابل بازتولیدند:

```bash
pelak benchmark --config configs/benchmark.yaml
```

مستندات کامل انگلیسی: [`docs/`](../README.md) · راهنمای نصب فارسی:
[installation.md](installation.md)

نگهدارنده: [پارسا فتحی](https://github.com/ParsaFathii)
