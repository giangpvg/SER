# Transformer ghép hai nhánh

Train thật trên vector cố định; hai backbone đóng băng.

| Split | Model | Accuracy | Macro-F1 | UAR |
|---|---|---:|---:|---:|
| val | soft_fusion | 63.84% | 64.66% | 64.43% |
| val | concat_mlp | 65.62% | 65.91% | 65.35% |
| val | branch_transformer | 64.41% | 65.12% | 65.66% |
| test | soft_fusion | 61.65% | 62.46% | 62.21% |
| test | concat_mlp | 61.17% | 61.73% | 61.57% |
| test | branch_transformer | 60.28% | 61.15% | 61.98% |

Chọn cấu hình và epoch bằng validation; khóa checkpoint trước khi đọc test.
Test đã được xem ở các thử nghiệm trước; một seed 42, chưa kiểm tra độ ổn định nhiều seed.
Lượt này thay cả kiến trúc head và lịch learning rate so với concat MLP cũ.
Emotion2Vec sử dụng cache xuất từ Colab; không chạy lại backbone cục bộ.

Output model cục bộ: `hybrid_emotion2vec_transformer/artifacts/trial_20261203/model`.
