# Dùng thử Hybrid + Emotion2Vec

Thư mục này là thử nghiệm tùy chọn, độc lập với các script hiện có. Hai mô hình giữ nguyên weights; chỉ chọn tỷ trọng kết hợp xác suất bằng validation:

```text
p_final = alpha * p_hybrid + (1 - alpha) * p_emotion2vec
```

Thứ tự xác suất luôn là **Angry, Happy, Sad, Neutral**. Phía Emotion2Vec dùng ensemble 4 lớp đã lưu ở vòng trước, không dùng 9 xác suất mặc định của pretrained model.

## Kết quả đã chạy

Run local ngày 2026-12-03 chọn **50% Hybrid + 50% Emotion2Vec** bằng validation. Không train lại mô hình.

| Mô hình | Validation accuracy | Test accuracy | Test Macro-F1 | Test UAR |
|---|---:|---:|---:|---:|
| Hybrid | 60,77% | 57,61% | 58,10% | 58,16% |
| Emotion2Vec ensemble | 57,87% | 56,80% | 56,91% | 56,94% |
| **Kết hợp 50/50** | **63,76%** | **61,57%** | **62,36%** | **62,10%** |

Test gồm 1.236 audio gốc. Kết hợp đúng **761 mẫu**, so với **712 mẫu** của Hybrid: tăng **3,96 điểm phần trăm**, thêm 49 mẫu đúng. Có 104 lỗi Hybrid được sửa, đồng thời phát sinh 55 lỗi mới. Hybrid tái chạy khớp điểm đã lưu trước đó. Đây là kết quả trên bộ test hiện tại, chưa xác nhận bằng tập mới.

Model dùng ngay ở `artifacts/trial_20261203/model/`. Xem [bảng kết quả](results/trial_20261203/summary.md) và [tìm kiếm tỷ trọng](results/trial_20261203/alpha_search.csv).

Kiểm tra thêm cách chạy từng file (batch size 1), giữ nguyên tỷ trọng 50/50 đã chọn: Hybrid **57,69%**, fusion **61,65%**. Fusion chỉ khác 1 nhãn test so với batch size 16, do cách padding của Hybrid. Không chọn lại tỷ trọng cho lượt kiểm tra này. Xem [kiểm tra từng file](results/trial_20261203/single_file_check.csv).

## Chạy thử

Chạy từ thư mục gốc SER:

```bash
python -m pip install -r hybrid_emotion2vec_fusion/requirements.txt
python -u -m hybrid_emotion2vec_fusion.run \
  --cache emotion2vec_artifacts.zip \
  --audio-root data \
  --hybrid-checkpoint checkpoints/best_model.pth \
  --scaler-dir checkpoints \
  --emotion-checkpoint emotion2vec_experiments/artifacts/refinement_20261203/soft_voting/model.joblib \
  --output-dir hybrid_emotion2vec_fusion/artifacts/my_trial \
  --workers 2 --batch-size 16 --device cpu
```

`--audio-root` nhận thư mục chứa `train/`, `test/` hoặc `train.zip`, `test.zip`. ZIP được đọc trực tiếp. Chỉ trích xuất feature và chạy Hybrid trên val/test, không chạy lại toàn bộ train. Cache embedding có thể là ZIP đã tải từ Colab hoặc thư mục `emotion2vec_baseline/artifacts/embeddings`.

Checkpoint Emotion2Vec cần `run_config.json` của run gốc và cùng phiên bản scikit-learn. Các model local hiện tại dùng **scikit-learn 1.9.0**. Thư viện trích xuất âm học cần `praat-parselmouth`; cài requirements ở trên để có đủ dependency. Runner không tải pretrained encoder vì dùng embedding đã cache.

Mỗi run cần output mới; không ghi đè checkpoint cũ. Feature Hybrid được cache trong chính thư mục run. Grid `alpha` cố định là 0, 0.1, ..., 1. Khi accuracy validation bằng nhau, ưu tiên Macro-F1 rồi ưu tiên tỷ trọng Hybrid lớn hơn. `alpha=1` giữ nguyên Hybrid; `alpha=0` chỉ dùng Emotion2Vec.

Tỷ trọng được ghi vào `selection_locked.json` trước khi xử lý test. Điểm test của các lần trước đã từng được xem nên kết quả này là thử nghiệm tiếp trên bộ dữ liệu hiện có.

## Đầu ra

Trong `hybrid_emotion2vec_fusion/artifacts/<run>/`:

- `alpha_search.csv`: điểm validation của 11 tỷ trọng.
- `comparison.csv`: Hybrid riêng, Emotion2Vec riêng và kết hợp.
- `hybrid/`, `emotion2vec/`, `fusion/`: dự đoán từng mẫu và metrics của val/test.
- `model/`: bản sao hai checkpoint, ba scaler gốc và `fusion.json` chứa tỷ trọng.
- `run_config.json`: hash checkpoint, scaler, source và phiên bản thư viện.
- `hybrid_features/`: cache Mel, temporal và global feature, không đưa vào Git.

Hybrid được chạy với batch size 16 như lượt đánh giá gốc. Kết quả tái chạy có thể khác số đã lưu trước đó nếu phiên bản thư viện trích xuất feature khác nhau; bảng so sánh luôn dùng Hybrid tái chạy trong cùng lượt làm mốc.

## Dự đoán file WAV mới

```bash
# Chỉ cần cài thêm nếu môi trường chưa có encoder FunASR.
python -m pip install -r emotion2vec_baseline/requirements.txt
python -m hybrid_emotion2vec_fusion.predict sample.wav \
  --model-dir hybrid_emotion2vec_fusion/artifacts/my_trial/model \
  --device cpu
```

Lần đầu có thể cần tải weights Emotion2Vec. Nếu chọn alpha=1, predictor chỉ chạy Hybrid và bỏ qua tải encoder. Trong chương trình dùng lâu dài, khởi tạo `FusionPredictor` một lần rồi gọi `.predict(path)` cho từng WAV để không tải lại model liên tục.

Không có thao tác fit scaler hoặc retrain hai mô hình khi dự đoán. Mỗi audio được xử lý mono 16 kHz, bỏ DC, center-crop tối đa 6 giây cho cả hai bên.

## Xem bảng kết quả gọn

```bash
python -m hybrid_emotion2vec_fusion.summarize \
  hybrid_emotion2vec_fusion/artifacts/my_trial \
  --output-dir hybrid_emotion2vec_fusion/results/my_trial
```

## Kiểm tra và gỡ bỏ

```bash
python -m pytest hybrid_emotion2vec_fusion/tests -q
```

Toàn bộ file mới nằm trong `hybrid_emotion2vec_fusion/`; script, checkpoint và scaler gốc không bị sửa. Để gỡ, revert commit riêng của thử nghiệm hoặc xóa thư mục này. `git revert` không xóa các artifact bị ignore; có thể xóa thư mục artifact của thử nghiệm sau khi đã lưu thứ cần giữ.
