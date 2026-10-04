# نصب (فارسی)

## پیش‌نیازها

- پایتون ۳.۱۰ تا ۳.۱۳
- ویندوز / لینوکس / مک
- بدون نیاز به GPU یا دانلود مدل

## مراحل نصب

```bash
git clone https://github.com/ParsaFathii/pelak.git
cd pelak
python -m venv .venv
source .venv/bin/activate       # ویندوز: .venv\Scripts\activate
pip install -e .
pelak doctor
```

## بسته‌های اختیاری

```bash
pip install "pelak[api]"              # سرویس REST
pip install "pelak[ui]"              # رابط وب (Streamlit)
pip install "pelak[yolo]"           # آداپتور YOLO (توجه: AGPL)
pip install "pelak[ocr-tesseract]"  # موتور OCR تسراکت
```

## بررسی سلامت

```bash
python scripts/verify_release.py
```

این دستور lint، تایپ‌چک، تست‌ها، بیلد پکیج و راه‌اندازی CLI را کامل
بررسی می‌کند.

## مشکلات رایج

به [troubleshooting.md](../getting-started/troubleshooting.md) مراجعه
کنید؛ اول `pelak doctor` را اجرا کنید.
