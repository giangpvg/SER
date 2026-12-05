# Vietnamese Speech Emotion Recognition (Hybrid CNN-BiLSTM-Attention + Acoustic BiLSTM-MLP)

## Cấu trúc dự án

- `src/config.py`: Cấu hình đường dẫn, tham số âm thanh, nhãn cảm xúc và siêu tham số huấn luyện.
- `src/prepare_data.py`: Quét dữ liệu WAV (hỗ trợ cả PCM và IEEE Float 32-bit), loại bỏ rò rỉ dữ liệu qua `Group Split` theo `source_id`, sinh `data/metadata.csv`.
- `src/preprocessing.py`: Đọc âm thanh qua `soundfile`, chuẩn hóa Mono 16 kHz, loại DC offset, giới hạn thời lượng tối đa (`MAX_DURATION = 6.0s`).
- `src/features/`:
  - `mel_features.py`: Trích xuất Log-Mel-spectrogram `(80, T)`.
  - `temporal_features.py`: Trích xuất 13 đặc trưng theo khung thời gian (Pitch F0, RMS, ZCR, Spectral Centroid, Rolloff, Flux, Formant F1–F3 và 4 cờ hợp lệ) căn chỉnh theo lưới thời gian Librosa.
  - `global_features.py`: Trích xuất 12 đặc trưng toàn câu (Jitter, Shimmer, HNR lọc `-200 dB`, Pause Ratio, Log-F0 Mean/Std, Log-RMS Mean/Std và 4 cờ hợp lệ).
  - `normalization.py`: `MelScaler`, `TemporalScaler`, `GlobalScaler` fit trên tập `train`.
- `src/extract_features.py`: Trích xuất song song ra `.npz` và fit các bộ scaler.
- `src/dataset.py`: `SpeechEmotionDataset` (có SpecAugment khi train) và `collate_fn` (pad sau chuẩn hóa + tạo `mask`).
- `src/extract_ssl_features.py`: Trích xuất biểu diễn đa tầng từ `microsoft/wavlm-base-plus` (`layers [3, 6, 9, 11, 12]`, FP32 -> `float16 .npy`).
- `src/models/`: `cnn.py`, `bilstm.py`, `attention.py`, `branch1.py`, `mlp.py`, `branch2.py`, `hybrid_model.py`, `ssl_branch.py`, `hybrid_ssl_model.py`.
- `train.py`, `evaluate.py`, `train_ssl.py`, `evaluate_ssl.py`, `predict.py`, `app.py`.

## Quy trình chạy (Nâng cấp mạnh nhất với WavLM + Acoustic BiLSTM-MLP)

```bash
# 1. Trích xuất đặc trưng WavLM đa tầng (FP32 -> float16)
python -m src.extract_ssl_features --batch-size 16

# 2. Huấn luyện & đánh giá mô hình nâng cấp (WavLM + Acoustic BiLSTM-MLP)
python train_ssl.py --variant all --epochs 25 --batch-size 32
python evaluate_ssl.py
```

## Quy trình gốc (From-Scratch CNN-BiLSTM-Attention + Acoustic BiLSTM-MLP)

```bash
# 1. Tạo metadata sạch (Group Split chống data leakage)
python -m src.prepare_data

# 2. Trích xuất đặc trưng .npz & fit scaler trên tập train
python -m src.extract_features --workers 6

# 3. Huấn luyện mô hình đề xuất (Hybrid Full)
python train.py --model-type hybrid_full

# (Tuỳ chọn) Huấn luyện toàn bộ 7 mô hình so sánh (Mục XI.2)
python train.py --model-type all

# 4. Đánh giá trên tập Test (Original + Augmented + phân tích theo giới tính/vùng miền)
python evaluate.py
python evaluate.py --compare-all

# 5. Dự đoán một file WAV mới
python predict.py train/Female/mien_bac/Angry/Female_mien_bac_Angry_orig_0001.wav

# 6. Mở giao diện Streamlit
streamlit run app.py
```

> Lưu ý: Môi trường `.venv` trong thư mục dự án đã được cài sẵn `torch==1.13.1+cu116` để chạy trên GPU (`d:\data_audio\.venv\Scripts\python.exe`).
