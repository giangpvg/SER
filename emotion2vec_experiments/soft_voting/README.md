# soft_voting

Soft voting: chọn tổ hợp trung bình xác suất bằng validation, checkpoint giữ các mô hình thành phần.

Code nằm trong `model.py`; xem [hướng dẫn chung](../README.md) về split, dữ liệu và output.

Chạy runner với ít nhất hai cách hỗ trợ xác suất, ví dụ `--methods logistic_tuned knn_cosine mlp`. Runner tự tìm soft voting sau khi chọn từng head.
