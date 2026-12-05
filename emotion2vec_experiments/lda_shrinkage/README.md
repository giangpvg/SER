# lda_shrinkage

LDA regularization: 12 cấu hình shrinkage, scaler chỉ fit trên train.

Code trong `model.py`. Cả toàn bộ train và train chỉ có file gốc đều được thử.

```bash
python -u -m emotion2vec_experiments.run --methods lda_shrinkage --cache emotion2vec_artifacts.zip
```

Xem [hướng dẫn chung](../README.md) để chạy tiếp cùng các checkpoint đã chọn ở run trước.
