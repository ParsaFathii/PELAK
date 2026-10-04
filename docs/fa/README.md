# پلاک‌یاب | Pelak

کتابخانه‌ی تشخیص پلاک خودروی ایران — تشخیص پلاک، اصلاح پرسپکتیو، OCR،
تجزیه‌ی فرمت، ردیابی در ویدیو و خروجی ساختاریافته.

## چرا پروژه‌ی خاصی برای پلاک ایران؟

چون پلاک ایرانی مسئله‌ی خودش را دارد:

- رقم‌های فارسی و حروفی که OCRهای عمومی یا نمی‌شناسند یا اشتباه می‌گیرند
  (۳ و ۴ خیلی راحت قاطی می‌شوند)
- قالب ثابت: `[۲ رقم][حرف][۳ رقم][کد استان]` — حرف وسط، نوع خودرو را
  مشخص می‌کند (ت تاکسی، ا دولتی، پ پلیس، …)
- کدهای استانی بعضاً بین چند استان مشترک‌اند؛ ۳۸ هم تهران است هم البرز
- صفرِ فارسی که روی پلاک به شکل یک نقطه رندر می‌شود
- نوار آبی سمت چپ و کادر استان سمت راست که باید در پردازش لحاظ شوند

## نصب و اجرا

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pelak doctor        # بررسی محیط
pelak image samples/images/sample_0000.png --output out --annotated
```

دموی تحت وب (استریم‌لیت):

```bash
pip install "pelak[ui]"
streamlit run web/app.py
```

## استفاده در پایتون

```python
from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("traffic.jpg")
for plate in result.results:
    print(plate.plate.to_persian(), plate.confidence.final)
```

## درباره‌ی اعداد دقت

اعداد بنچمارک این پروژه با دیتاست سینتتیک خود پروژه اندازه‌گیری شده و
قابل بازتولیدند:

```bash
python scripts/build_benchmark_dataset.py    # ۱۶۰ نمونه، ۴ شرایط، seed 2026
pelak benchmark --config configs/benchmark.yaml
```

فقط حواست باشد که چون فونت مولد و فونت OCR یکی است، اعداد مطلق خوش‌بینانه‌تر
از عکس‌های واقعی‌اند. برای تصمیم‌های عملیاتی، با داده‌ی خودت بسنج.

مستندات فنی کامل (انگلیسی): [architecture](../architecture.md) ·
[benchmarking](../benchmarking.md) · [dataset](../dataset.md) ·
[deployment](../deployment.md) · [development](../development.md)

نگهدارنده: [پارسا فتحی](https://github.com/ParsaFathii)
