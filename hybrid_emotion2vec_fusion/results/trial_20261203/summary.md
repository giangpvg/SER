# Kết quả kết hợp Hybrid và Emotion2Vec

Tỷ trọng được chọn bằng validation: **50% Hybrid + 50% Emotion2Vec**.

| Mô hình | Validation accuracy | Test accuracy | Test Macro-F1 | Test UAR |
|---|---:|---:|---:|---:|
| hybrid | 60.77% | 57.61% | 58.10% | 58.16% |
| emotion2vec | 57.87% | 56.80% | 56.91% | 56.94% |
| fusion | 63.76% | 61.57% | 62.36% | 62.10% |

Chênh lệch accuracy test so với Hybrid chạy trong cùng lượt: **+3.96 điểm phần trăm**.

Không train lại hai mô hình hoặc fit lại scaler. Grid tỷ trọng gồm 11 giá trị 0, 0.1, ..., 1; chọn bằng accuracy validation, hòa thì Macro-F1 rồi ưu tiên Hybrid. Các mẫu của hai mô hình dùng cùng thứ tự từ snapshot metadata. Tỷ trọng được khóa trước khi chạy test. Test đã được xem trước đó nên đây là kết quả thăm dò trên dữ liệu hiện có.

## Dùng mô hình đã kết hợp

```bash
python -m hybrid_emotion2vec_fusion.predict sample.wav \
  --model-dir hybrid_emotion2vec_fusion/artifacts/trial_20261203/model --device cpu
```

Lần dự đoán WAV mới cần FunASR và weights Emotion2Vec; có thể dùng cache Hugging Face đã tải trước. Giữ nguyên thứ tự bốn nhãn Angry, Happy, Sad, Neutral. Nếu dùng GPU, thay cpu bằng cuda:0.

Code và kết quả thử nghiệm nằm riêng trong `hybrid_emotion2vec_fusion/`. Xóa thư mục hoặc revert commit của thử nghiệm để gỡ; các checkpoint/scaler gốc không bị ghi đè.

Fusion đúng 761/1.236 mẫu; Hybrid đúng 712. Có 104 lỗi Hybrid được sửa và 55 lỗi mới phát sinh, tăng ròng 49 mẫu đúng.

Đã qua 8 test riêng của fusion. Kiểm tra WAV predictor dùng Hybrid thật và embedding Emotion2Vec đã cache tương ứng; không tải hoặc chạy lại pretrained encoder trong phép smoke này. Hash model/scaler được đối chiếu với bản gốc.

Kiểm tra cách chạy từng file, giữ nguyên alpha=0.5: test accuracy Hybrid 57,69%, fusion 61,65%. Fusion chỉ khác 1 nhãn test so với batch 16 do padding. Không chọn lại tỷ trọng từ lượt kiểm tra này.
