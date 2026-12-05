# mlp

MLP: head (128,) hoặc (256,64), regularization và early stopping trên val có sẵn.

Code nằm trong `model.py`; xem [hướng dẫn chung](../README.md) về split, dữ liệu và output.

Chạy từ thư mục gốc SER:

```bash
python -u -m emotion2vec_experiments.run --methods mlp --cache emotion2vec_artifacts.zip
```
