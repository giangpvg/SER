# Transformer ghép hai nhánh Hybrid + Emotion2Vec

Thay đầu concat MLP bằng Transformer nhỏ trên ba token `[CLS, Hybrid, Emotion2Vec]`.
Đây là attention giữa hai nguồn đặc trưng; các token không phải các mốc thời gian.
Hai backbone đóng băng. Train mới projection, token CLS, embedding nhận diện nguồn,
Transformer Encoder và classifier bốn lớp.

## Kết quả đã chạy

Đã train thật trên máy local bằng cache xuất từ Colab; thử đủ 8 cấu hình.
So sánh cùng 1.236 mẫu test và Hybrid trích từng WAV (batch=1):

| Model | Val accuracy | Test accuracy | Test Macro-F1 | Test UAR |
|---|---:|---:|---:|---:|
| Fusion xác suất 50/50 cũ | 63,84% | **61,65%** | **62,46%** | **62,21%** |
| Concat + MLP | **65,62%** | 61,17% | 61,73% | 61,57% |
| Transformer hai nhánh | 64,41% | 60,28% | 61,15% | 61,98% |

Transformer chưa cải thiện accuracy/Macro-F1 so với MLP và fusion. UAR cao hơn
MLP một chút, vẫn thấp hơn fusion. Hiện nên giữ fusion xác suất để sử dụng.
Transformer đúng 745/1.236 mẫu, kém fusion 17 mẫu (-1,38 điểm phần trăm).
Nó sửa 79 lỗi của fusion nhưng tạo 96 lỗi mới. Không chỉnh cấu hình sau khi xem test.

Chọn `candidate_02` trên validation: train 5.820 mẫu gốc, D=64, 2 lớp, 4 heads,
151.940 tham số head. Checkpoint tốt nhất epoch 14, early stopping ở epoch 44.
8 cấu hình thực tế chạy 36–67 epoch, tổng cộng 388 epoch; giới hạn tối đa là 150
mỗi cấu hình, với scheduler và patience=30. Đây mới là một seed 42.

[Báo cáo](results/trial_20261203/summary.md) ·
[8 cấu hình](results/trial_20261203/validation_search.csv) ·
[Lịch sử model được chọn](results/trial_20261203/candidate_02_history.csv).

Đã qua 27 test hồi quy. Hash source giữ nguyên từ lúc bắt đầu train; checkpoint
export tái tạo đúng xác suất đã lưu. Kiểm tra từng vector và theo batch trên test
không đổi nhãn. Wrapper WAV được kiểm tra với Hybrid thật, Transformer thật và
vector Emotion2Vec thật tương ứng từ cache; không chạy lại encoder Emotion2Vec
cục bộ. Chi tiết trong `single_file_check.json` và `verification.json` của báo cáo.

## Kiến trúc

- Hybrid 288D và Emotion2Vec 1024D: chuẩn hóa riêng bằng mean/std từ train.
- Mỗi nhánh qua `Linear → LayerNorm` về D=64 hoặc 128.
- Ghép CLS học được và hai token, cộng embedding nhận diện ba loại token.
- Transformer Encoder 1 hoặc 2 lớp, 4 heads, pre-LayerNorm, GELU,
  feed-forward 2D, dropout 0.3; các lớp khởi tạo độc lập.
- Lấy token CLS sau LayerNorm → Dropout → Linear(D, 4).

Không chia vector thành các bước thời gian giả. Nếu muốn học thời gian bằng LSTM
hoặc Transformer thì cần trích lại Emotion2Vec dạng frame; thử nghiệm này dùng cache cũ.

## Chạy

Từ thư mục gốc repository, cần các file đặc trưng của concat đã chạy:
`features/{train,val,test}.npz`, manifest JSON tương ứng, `run_config.json`,
và thư mục `model/` chứa Hybrid cùng ba scaler. Cần cache Emotion2Vec gốc để xác
minh metadata/config. Không cần đọc WAV hoặc tải lại backbone để train head.

```bash
python -m pip install -r hybrid_emotion2vec_transformer/requirements.txt
python -u -m hybrid_emotion2vec_transformer.run \
  --cache emotion2vec_artifacts.zip \
  --feature-run hybrid_emotion2vec_concat/artifacts/trial_20261203 \
  --output-dir hybrid_emotion2vec_transformer/artifacts/trial_20261203
```

Output phải là thư mục mới. Nếu chưa có cặp vector, chạy
`python -m hybrid_emotion2vec_concat.run --help` theo hướng dẫn concat để tạo trước.
Các file artifacts không nằm trong Git, cần giữ hoặc chuyển chúng nếu chạy trên Colab.

## Quy trình chọn

8 cấu hình định trước: train mẫu gốc hoặc toàn bộ train × D=64/128 × 1/2 lớp.
Seed 42, AdamW LR=3e-4, weight decay=0.01, label smoothing=0.05, batch=256.
Tối đa 150 epoch, early stopping patience=30. ReduceLROnPlateau theo val accuracy:
factor=0.5, patience=5, LR tối thiểu 3e-6. Khôi phục checkpoint có val accuracy
cao nhất, hòa thì Macro-F1, rồi epoch/cấu hình xuất hiện trước.

Không dùng validation/test để fit scaler, không train lại bằng train+val. Ghi
`selection_locked.json` và export model trước khi mở `test.npz`. Metadata/ID/nhãn,
chiều vector, hash backbone/scaler đều được xác minh. Test từng được xem trước đó;
kết quả mang tính thử nghiệm thực dụng. Cả head và lịch train thay đổi so với MLP
cũ, nên so sánh này chưa tách riêng ảnh hưởng của kiến trúc.

## Đánh giá, dự đoán, lưu báo cáo

```bash
python -m hybrid_emotion2vec_transformer.compare \
  hybrid_emotion2vec_transformer/artifacts/trial_20261203 \
  hybrid_emotion2vec_concat/artifacts/trial_20261203 \
  hybrid_emotion2vec_fusion/artifacts/trial_20261203

python -m hybrid_emotion2vec_transformer.summarize \
  hybrid_emotion2vec_transformer/artifacts/trial_20261203 \
  hybrid_emotion2vec_transformer/results/trial_20261203

# Chỉ cần FunASR khi dự đoán WAV mới.
python -m pip install -r emotion2vec_baseline/requirements.txt
python -m hybrid_emotion2vec_transformer.predict example.wav \
  --model-dir hybrid_emotion2vec_transformer/artifacts/trial_20261203/model

python -m pytest -q hybrid_emotion2vec_transformer/tests
```

`model/` chứa `head.pth`, Hybrid, scaler và `transformer.json` có hash checkpoint.
Mỗi epoch có loss, learning rate, accuracy, Macro-F1, UAR trong
`candidate_*_history.csv`. Báo cáo nhỏ được theo dõi bởi Git, model/vector được bỏ qua.
Code dùng lại các tiện ích của concat/fusion trong repository; không sửa chúng.
Hoàn tác commit không xóa artifacts đã tạo trên máy.
