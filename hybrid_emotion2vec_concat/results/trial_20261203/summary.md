# Kết quả concat Hybrid + Emotion2Vec

Hai backbone được đóng băng; chỉ train hai projection và một MLP chung.

| Split | Accuracy | Macro-F1 | UAR |
|---|---:|---:|---:|
| val | 65.62% | 65.91% | 65.35% |
| test | 61.17% | 61.73% | 61.57% |

So với fusion xác suất 50/50, cùng Hybrid batch=1:

| Cách | Test accuracy | Macro-F1 | UAR |
|---|---:|---:|---:|
| Fusion xác suất | 61.65% | 62.46% | 62.21% |
| Concat + MLP | 61.17% | 61.73% | 61.57% |

Chênh lệch concat so với fusion: -0.49 điểm phần trăm.
Nên giữ fusion xác suất nếu ưu tiên kết quả test của lượt thử này.

Chọn cấu hình/epoch bằng validation, khóa model trước khi đọc vector test.
Test đã được xem trong các thử nghiệm trước; đây là kết quả thử nghiệm thực dụng.

Lượt này dùng seed 42, chưa kiểm tra nhiều seed. Không thay cấu hình sau khi xem test.
WAV wrapper được kiểm tra bằng Hybrid thật và vector Emotion2Vec thật từ cache; encoder Emotion2Vec không chạy lại cục bộ.

Model và cache cục bộ: `hybrid_emotion2vec_concat/artifacts/trial_20261203/model`.
Không lưu checkpoint/vector/WAV vào Git.
