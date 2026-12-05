"""Module XIII: Streamlit interactive UI for Vietnamese Speech Emotion Recognition."""

import tempfile
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from predict import load_model, predict_emotion
from src.config import CHECKPOINTS_DIR

st.set_page_config(page_title="Nhận diện cảm xúc giọng nói tiếng Việt", layout="wide")


@st.cache_resource
def get_cached_model():
    return load_model()


def main():
    st.title("Nhận diện cảm xúc giọng nói tiếng Việt")
    st.caption("Hybrid WavLM-base-plus + Acoustic BiLSTM-MLP (Angry · Happy · Sad · Neutral)")

    ssl_ckpt = CHECKPOINTS_DIR / "best_hybrid_ssl.pth"
    legacy_ckpt = CHECKPOINTS_DIR / "best_model.pth"
    if not ssl_ckpt.exists() and not legacy_ckpt.exists():
        st.error(f"Chưa tìm thấy checkpoint mô hình trong `{CHECKPOINTS_DIR}`. Hãy chạy `python train_ssl.py` hoặc `python train.py` trước.")
        return

    model_bundle = get_cached_model()

    uploaded = st.file_uploader("Tải lên file âm thanh (.wav)", type=["wav"])
    if uploaded is None:
        st.info("Vui lòng chọn một file `.wav` để phân tích cảm xúc và đặc trưng âm học.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)

    try:
        st.audio(str(tmp_path), format="audio/wav")
        with st.spinner("Đang tiền xử lý, trích xuất đặc trưng và dự đoán..."):
            result = predict_emotion(tmp_path, model_bundle=model_bundle)

        col_pred, col_metrics = st.columns([1.2, 1.0])
        with col_pred:
            st.subheader(f"Cảm xúc dự đoán: **{result['emotion']}**")
            probs = result["probabilities"]
            for label, prob in probs.items():
                st.write(f"**{label}** — {prob * 100:.1f}%")
                st.progress(float(prob))

        with col_metrics:
            st.subheader("Đặc trưng âm học")
            ac = result["acoustics"]
            c1, c2 = st.columns(2)
            c1.metric("Pitch F0 trung bình", f"{ac['f0_mean_hz']:.1f} Hz")
            c2.metric("RMS trung bình", f"{ac['rms_mean']:.4f}")
            c3, c4 = st.columns(2)
            c3.metric("Jitter (local)", f"{ac['jitter'] * 100:.2f}%")
            c4.metric("HNR trung bình", f"{ac['hnr_db']:.1f} dB")
            st.metric("Pause Ratio", f"{ac['pause_ratio'] * 100:.1f}%")

        st.divider()
        st.subheader("Biểu đồ phân tích tín hiệu tiếng nói")
        vis = result["visuals"]
        t_audio = np.arange(len(vis["y"])) / float(vis["sr"])

        fig, axes = plt.subplots(2, 2, figsize=(13, 7))

        axes[0, 0].plot(t_audio, vis["y"], linewidth=0.7)
        axes[0, 0].set_title("Waveform (16 kHz, Mono)")
        axes[0, 0].set_xlabel("Time (s)")
        axes[0, 0].set_ylabel("Amplitude")

        img = librosa.display.specshow(
            vis["mel"], sr=vis["sr"], hop_length=160, x_axis="time", y_axis="mel", ax=axes[0, 1]
        )
        axes[0, 1].set_title("Log-Mel Spectrogram (80 bins)")
        fig.colorbar(img, ax=axes[0, 1], format="%+2.0f dB")

        axes[1, 0].plot(vis["t_ref"], vis["f0_contour"], color="tab:orange", linewidth=1.4)
        axes[1, 0].set_title("Pitch F0 Contour (Hz)")
        axes[1, 0].set_xlabel("Time (s)")
        axes[1, 0].set_ylabel("F0 (Hz)")

        axes[1, 1].plot(vis["t_ref"], vis["rms_contour"], color="tab:green", linewidth=1.2)
        axes[1, 1].set_title("RMS Energy Contour")
        axes[1, 1].set_xlabel("Time (s)")
        axes[1, 1].set_ylabel("RMS")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
