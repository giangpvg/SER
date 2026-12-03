# hist_boosting

Histogram Gradient Boosting: 8 cấu hình, chọn 128/256 chiều bằng ANOVA chỉ trên train. Không tự chia validation ngẫu nhiên.

Code trong `model.py`. Cả toàn bộ train và train chỉ có file gốc đều được thử.

```bash
python -u -m emotion2vec_experiments.run --methods hist_boosting --cache emotion2vec_artifacts.zip
```

Xem [hướng dẫn chung](../README.md) để chạy tiếp cùng các checkpoint đã chọn ở run trước.
