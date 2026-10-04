"""Pelak web demo — Streamlit application.

Run with:
    streamlit run web/app.py

Design notes: Persian-first labels with English secondary text, RTL
rendering for plate results, and an honest limitations notice. The UI
demonstrates engineering quality — no decorative fluff.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from pelak import PelakEngine, __version__
from pelak.exporters.serialization import frame_to_dict, video_to_dict

st.set_page_config(
    page_title="Pelak | پلاک‌یاب",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

FA_CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css');
html, body, [class*="css"]  { font-family: 'Vazirmatn', sans-serif; }
.big-plate { font-size: 2rem; font-weight: 700; direction: rtl; }
</style>
"""
st.markdown(FA_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="در حال آماده‌سازی موتور recogniser…")
def build_engine(config_name: str, confidence: float) -> PelakEngine:
    engine = PelakEngine.from_config(config_name)
    engine.settings.detector.confidence_threshold = confidence
    return engine


def sidebar_controls() -> dict:
    with st.sidebar:
        st.title("⚙️ تنظیمات | Settings")
        config_name = st.selectbox(
            "پیکربندی | Config",
            ["default", "cpu", "gpu"],
            help="Bundled configuration profile.",
        )
        confidence = st.slider(
            "آستانه اطمینان | Confidence floor",
            min_value=0.05,
            max_value=0.9,
            value=0.30,
            step=0.05,
        )
        st.divider()
        st.caption(f"**Pelak v{__version__}** — by Parsa Fathi")
        st.caption("⚠️ نتایج نمایشی است؛ برای کاربرد واقعی دقت را جداگانه بسنجید.")
    return {"config": config_name, "confidence": confidence}


def show_frame_result(result) -> None:
    for plate in result.results:
        ok = plate.validation.value == "valid"
        with st.container(border=True):
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.markdown(
                    f"<div class='big-plate'>{plate.plate.to_persian()}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"`{plate.plate.canonical()}`")
            with col2:
                st.metric("نوع | Type", plate.type.value)
                st.metric(
                    "اعتبارسنجی | Validation",
                    "✅ معتبر"
                    if ok
                    else "⚠️ نامشخص"
                    if plate.validation.value == "uncertain"
                    else "❌ نامعتبر",
                )
            with col3:
                st.metric("اطمینان | Confidence", f"{plate.confidence.final:.1%}")
                st.metric(
                    "کیفیت | Quality", f"{plate.quality.overall:.2f}" if plate.quality else "—"
                )

            chars = plate.ocr.get("characters", [])
            if chars:
                df = pd.DataFrame(chars)[["char", "confidence", "zone"]]
                st.bar_chart(df.set_index("char")["confidence"], height=140)
                with st.expander("جزئیات کاراکترها | Character details"):
                    st.dataframe(df, use_container_width=True, hide_index=True)

            provinces = "، ".join(plate.plate.province_names) or "—"
            st.caption(f"استان‌های محتمل | Provinces: **{provinces}**")


def tab_image(engine: PelakEngine) -> None:
    upload = st.file_uploader(
        "تصویر بارگذاری کنید | Upload image", type=["png", "jpg", "jpeg", "webp", "bmp"]
    )
    if upload is None:
        st.info("برای شروع یک تصویر شامل پلاک خودرو بارگذاری کنید.")
        return

    image = cv2.imdecode(
        __import__("numpy").frombuffer(upload.getvalue(), dtype="uint8"), cv2.IMREAD_COLOR
    )
    col_before, col_after = st.columns(2)
    with col_before:
        st.subheader("ورودی | Input")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

    with st.spinner("در حال پردازش…"):
        result = engine.predict_array(image, source=upload.name)

    with col_after:
        st.subheader("نتیجه | Result")
        if not result.results:
            st.warning("هیچ پلاکی شناسایی نشد | No plates detected.")
            st.caption(
                f"زمان پردازش: {result.timing_ms.get('total_ms', 0):.1f} ms · "
                f"device: {result.metadata.device}"
            )
            return
        from pelak.exporters.visual import annotate_frame

        annotated = annotate_frame(image, result)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

    show_frame_result(result)

    st.download_button(
        "⬇️ دانلود JSON | Download JSON",
        data=json.dumps(frame_to_dict(result), ensure_ascii=False, indent=2),
        file_name="pelak_result.json",
        mime="application/json",
    )
    st.caption(
        f"⏱ {result.timing_ms.get('total_ms', 0):.1f} ms · "
        f"تشخیص {result.timing_ms.get('detection_ms', 0):.1f} ms · "
        f"OCR {result.timing_ms.get('ocr_ms', 0):.1f} ms"
    )


def tab_video(engine: PelakEngine) -> None:
    upload = st.file_uploader("ویدیو بارگذاری کنید | Upload video", type=["mp4", "avi", "mov"])
    if upload is None:
        st.info("یک ویدیو (MP4/AVI) بارگذاری کنید تا ردیابی و تجمیع زمانی نمایش داده شود.")
        return

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(upload.getvalue())
        tmp_path = Path(tmp.name)

    with st.spinner("در حال پردازش ویدیو (ممکن است چند ثانیه طول بکشد)…"):
        engine.settings.video.max_frames = 240
        result = engine.process_video(tmp_path)
    tmp_path.unlink(missing_ok=True)

    st.metric(
        "فریم‌های پردازش‌شده | Frames",
        f"{result.frames_processed}/{result.frames_total}",
    )
    if result.tracks:
        rows = [
            {
                "ID": t.track_id,
                "فریم‌ها | Frames": f"{t.first_frame}–{t.last_frame}",
                "مشاهده‌ها | Obs.": t.observation_count,
                "پلاک | Plate": t.final_text,
                "اطمینان زمانی | Temporal": f"{t.temporal_confidence:.2f}",
            }
            for t in result.tracks
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("هیچ مسیر پایداری یافت نشد | No stable tracks found.")

    st.download_button(
        "⬇️ دانلود JSON | Download JSON",
        data=json.dumps(video_to_dict(result), ensure_ascii=False, indent=2),
        file_name="pelak_video_result.json",
        mime="application/json",
    )


def tab_webcam(engine: PelakEngine) -> None:
    st.info("📷 تصویری از وبکم بگیرید تا همان لحظه تحلیل شود.")
    photo = st.camera_input("وبکم | Webcam")
    if photo is None:
        return
    image = cv2.imdecode(
        __import__("numpy").frombuffer(photo.getvalue(), dtype="uint8"), cv2.IMREAD_COLOR
    )
    result = engine.predict_array(image, source="webcam")
    if result.results:
        from pelak.exporters.visual import annotate_frame

        st.image(
            cv2.cvtColor(annotate_frame(image, result), cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )
        show_frame_result(result)
    else:
        st.warning("پلاکی دیده نشد — نور، فاصله و زاویه را تنظیم کنید.")


def main() -> None:
    st.title("🚗 Pelak | پلاک‌یاب")
    st.caption("تشخیص پلاک خودروی ایران — Iranian license plate recognition")

    controls = sidebar_controls()
    engine = build_engine(controls["config"], controls["confidence"])

    tab1, tab2, tab3 = st.tabs(["🖼 تصویر | Image", "🎬 ویدیو | Video", "📷 وبکم | Webcam"])
    with tab1:
        tab_image(engine)
    with tab2:
        tab_video(engine)
    with tab3:
        tab_webcam(engine)


if __name__ == "__main__":
    main()
