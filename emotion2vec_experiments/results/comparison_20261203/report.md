# Kết quả thí nghiệm Emotion2Vec

Chạy bằng Python 3.14.6, scikit-learn 1.9.0; encoder và embedding giữ nguyên. Đây là run local trên cache đã xuất từ Colab.

Phương pháp được chọn bằng validation: **soft_voting**. Validation accuracy **57.55%**; test accuracy **56.55%**, Macro-F1 **56.63%**, UAR **56.54%**.

| Cách | Validation accuracy | Test accuracy | Test Macro-F1 | Test UAR |
|---|---:|---:|---:|---:|
| soft_voting | 57.55% | 56.55% | 56.63% | 56.54% |
| logistic_tuned | 55.53% | 55.66% | 55.83% | 56.02% |
| knn_cosine | 55.29% | 55.50% | 54.96% | 54.88% |
| extra_trees | 55.21% | 54.05% | 54.14% | 54.01% |
| mlp | 54.16% | 55.02% | 55.54% | 56.09% |
| svm_rbf | 53.27% | 53.24% | 52.65% | 52.42% |

Baseline đã lưu: test accuracy 51.78%. Chênh lệch của phương pháp khuyến nghị: +4.77 điểm phần trăm. Baseline gốc chạy scikit-learn 1.6.1; run này ghi phiên bản ở trên. Cấu hình encoder và metadata digest đã được đối chiếu bằng nhau.

## Cấu hình được chọn

- logistic_tuned: `originals_standard_weight=None_C=1.0`
- knn_cosine: `originals_k=63_weights=distance`
- svm_rbf: `originals_C=1.0_gamma=scale`
- extra_trees: `originals_leaf=1_weight=balanced`
- mlp: `originals_hidden=(256, 64)_alpha=1.0`
- soft_voting: `logistic_tuned+extra_trees`

Các phương pháp dùng cùng train/val/test. Toàn bộ lựa chọn được khóa trước khi nạp test. Không refit bằng train+val. Không chọn lại theo thứ hạng test. Test đã từng được xem trong baseline, nên đây không phải xác nhận trên một tập mới độc lập.

![So sánh accuracy và confusion matrix](comparison.png)

Checkpoint, embedding predictions và báo cáo đầy đủ: `/home/fw2025/Documents/SER/emotion2vec_experiments/artifacts/comparison_20261203`. Thư mục báo cáo gọn này không chứa checkpoint hoặc dự đoán từng mẫu.
