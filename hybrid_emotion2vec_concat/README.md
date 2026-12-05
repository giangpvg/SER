# Concat Hybrid + Emotion2Vec, train một MLP chung

Thử cách ghép **đặc trưng trước classifier**, thay cho trung bình xác suất.
Code nằm riêng trong thư mục này; không sửa mô hình Hybrid hay thử nghiệm fusion cũ.

## Kết quả đã chạy

Chạy thực tế trên CPU với cache Emotion2Vec xuất từ Colab. Cả hai cách dùng cùng
1.239 mẫu validation và 1.236 mẫu test, Hybrid trích từng WAV (batch=1).

| Cách kết hợp | Val accuracy | Test accuracy | Test Macro-F1 | Test UAR |
|---|---:|---:|---:|---:|
| Fusion xác suất 50/50 cũ | 63,84% | **61,65%** | **62,46%** | **62,21%** |
| Concat + MLP chung | **65,62%** | 61,17% | 61,73% | 61,57% |

Concat chưa tốt hơn: đúng 756/1.236 mẫu, kém fusion 6 mẫu (-0,49 điểm phần trăm).
Nó sửa được 120 lỗi của fusion nhưng tạo 126 lỗi mới. Hiện nên tiếp tục dùng
fusion xác suất. Không thay cấu hình sau khi xem test.

Cấu hình được chọn trên validation: P=128, train 5.820 mẫu gốc, weight decay=0.001,
checkpoint epoch 33. Vector `128 + 128 → concat 256 → MLP 128 → 4 lớp`.
Đây là một lượt seed 42, chưa kiểm chứng độ ổn định qua nhiều seed.
Chi tiết: [báo cáo](results/trial_20261203/summary.md),
[bảng so sánh](results/trial_20261203/comparison.csv),
[8 cấu hình](results/trial_20261203/validation_search.csv).

## Kiến trúc

- Hybrid Full đã train: lấy `LayerNorm(spectral)` 128D và `LayerNorm(acoustic)` 160D,
  ghép thành vector **288D**, bỏ classifier cũ.
- Emotion2Vec Plus Large: vector utterance **1024D** từ cache đã trích trước đó.
- Mỗi vector được chuẩn hóa bằng mean/std học trên train, rồi qua
  `Linear → LayerNorm → ReLU → Dropout(0.3)` về cùng kích thước P.
- `concat([hybrid_projection, emotion_projection])` tạo vector 2P chiều.
- Một classifier chung: `Linear(2P, P) → ReLU → Dropout(0.3) → Linear(P, 4)`.

Hai backbone đóng băng, chỉ train projection và classifier. Đây vẫn là hai bộ
trích xuất khi chạy một WAV; chỉ có **một đầu phân loại**. Không cần classifier
Emotion2Vec sáu model của thí nghiệm trước.

## Chạy lại

Chạy từ thư mục gốc repository. Cần checkpoint Hybrid/scaler gốc, cache Emotion2Vec
và WAV hoặc `train.zip`/`test.zip` có đường dẫn khớp metadata.

```bash
python -m pip install -r hybrid_emotion2vec_concat/requirements.txt
python -u -m hybrid_emotion2vec_concat.run \
  --cache emotion2vec_artifacts.zip \
  --audio-root /content/SER/data \
  --output-dir hybrid_emotion2vec_concat/artifacts/my_run
```

Nếu dùng cache thư mục, thay `--cache` bằng thư mục có `config.json`,
`metadata.csv` và `vectors/`. Output phải là thư mục mới để tránh ghi đè.

Tùy chọn tiết kiệm thời gian nếu đã chạy fusion trước:

```bash
python -u -m hybrid_emotion2vec_concat.run \
  --audio-root /tmp/ser_fusion_audio \
  --reuse-features hybrid_emotion2vec_fusion/artifacts/trial_20261203/hybrid_features \
  --output-dir hybrid_emotion2vec_concat/artifacts/trial_20261203
```

`--reuse-features` chỉ đọc lại đặc trưng âm học sau khi kiểm tra cấu hình và mã
trích xuất. Đặc trưng train mới và vector 288D được lưu trong output mới.
Mặc định chạy CPU, hai worker trích âm học. Bản thử thực tế sử dụng
`PYTHONPATH=/tmp/ser_fusion_deps` vì Praat được cài riêng vào thư mục tạm này.

## Chọn model

Thử 8 cấu hình định trước: train mẫu gốc hoặc toàn bộ train; P=64/128;
AdamW weight decay=0.001/0.01. Mỗi cấu hình dùng seed 42, LR=0.001,
batch 256, label smoothing=0.05, tối đa 80 epoch, early stopping sau 12 epoch.
Chọn theo validation accuracy, hòa thì Macro-F1, rồi cấu hình/epoch xuất hiện trước.
Không fit scaler trên validation/test, không train lại với train+validation.

Ghi `selection_locked.json` và export checkpoint trước khi đọc vector hoặc trích
đặc trưng test. Chỉ đánh giá model đã chọn trên test. Test từng được xem trong
các thử nghiệm trước, nên số liệu này là so sánh thử nghiệm thực dụng.

Hybrid được trích từng WAV với batch=1 để khớp khi triển khai một file.
Điều này tránh thay đổi padding theo các WAV khác trong batch của CNN cũ.
MLP có thể train và dự đoán theo batch vì đầu vào đã là vector cố định.

## Output và dự đoán

- `validation_search.csv`: 8 cấu hình và điểm validation tốt nhất.
- `candidate_*_history.csv`: loss train và điểm validation từng epoch.
- `features/`: đặc trưng âm học mới, cặp vector và manifest từng split.
- `model/`: Hybrid, ba scaler, `head.pth`, `concat.json` để triển khai.
- `val/`, `test/`: accuracy, Macro-F1, UAR, confusion matrix, báo cáo từng lớp,
  giới tính/vùng miền và dự đoán từng mẫu.

```bash
# Cài thêm FunASR để trích Emotion2Vec cho WAV mới.
python -m pip install -r emotion2vec_baseline/requirements.txt
python -m hybrid_emotion2vec_concat.predict example.wav \
  --model-dir hybrid_emotion2vec_concat/artifacts/trial_20261203/model

# Nếu có artifacts của fusion cũ, so sánh cùng vector Hybrid batch=1.
python -m hybrid_emotion2vec_concat.compare \
  hybrid_emotion2vec_concat/artifacts/trial_20261203 \
  hybrid_emotion2vec_fusion/artifacts/trial_20261203

# Xuất báo cáo nhỏ, có thể lưu vào Git.
python -m hybrid_emotion2vec_concat.summarize \
  hybrid_emotion2vec_concat/artifacts/trial_20261203 \
  hybrid_emotion2vec_concat/results/trial_20261203

python -m pytest -q hybrid_emotion2vec_concat/tests
```

Checkpoint/vector/WAV được bỏ qua bởi Git; code và báo cáo nhỏ được commit.
Hoàn tác commit chỉ xóa phần đã theo dõi; artifacts đã tạo vẫn ở trên máy.

Đã qua 22 test của concat, fusion và bộ classifier cũ. Kiểm tra WAV thật xác nhận
vector Hybrid và checkpoint MLP xuất ra khớp cache. Encoder Emotion2Vec trong
kiểm tra wrapper được thay bằng vector thật tương ứng từ cache; không chạy lại
backbone Emotion2Vec cục bộ. MLP dự đoán từng vector và theo batch trên toàn bộ
test không đổi nhãn nào. File `single_file_check.json` ghi sai số số học.
