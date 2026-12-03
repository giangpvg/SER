# Thử các bộ phân loại trên embedding Emotion2Vec

Mục tiêu: cải thiện **accuracy** so với Logistic Regression mặc định mà không cần trích xuất lại audio. Các phương pháp dùng cùng encoder đóng băng, embedding 1.024 chiều và split gốc trong cache.

**Vòng tiếp theo:** đã thử 32 cấu hình mới và 87 tổ hợp ensemble, dùng lại các head cũ. Ensemble 6 head được chọn bằng validation đạt **57,87% validation accuracy**, **56,80% test accuracy**, **56,91% Macro-F1**, **56,94% UAR**. So với vòng đầu, test chỉ tăng **0,24 điểm phần trăm**, tức đúng thêm 3 mẫu (699 → 702/1.236). Mức tăng nhỏ này chưa cho thấy cải thiện ổn định và vẫn thấp hơn Hybrid Full 57,61%. Xem [báo cáo vòng 2](results/refinement_20261203/report.md). Cả hai vòng chạy local trên cache xuất từ Colab; không phải các lần đánh giá trên test mới độc lập.

Run local ngày 2026-12-03 đã hoàn tất 87 cấu hình/tổ hợp. Phương pháp được chọn bằng validation là **soft voting Logistic Regression + Extra Trees**: validation accuracy **57,55%**, test accuracy **56,55%**, Macro-F1 **56,63%**, UAR **56,54%**. Accuracy tăng **4,77 điểm phần trăm** so với baseline đã lưu, nhưng chưa vượt Hybrid Full **57,61%**. Xem [báo cáo và kết quả từng cách](results/comparison_20261203/report.md). Môi trường thực nghiệm và baseline có phiên bản scikit-learn khác nhau; báo cáo ghi rõ phiên bản.

| Thư mục | Giả thuyết kiểm tra | Số cấu hình |
|---|---|---:|
| `logistic_tuned/` | Chuẩn hóa, trọng số lớp, regularization và augmentation | 32 |
| `knn_cosine/` | Các mẫu gần nhau trong không gian embedding có cùng cảm xúc | 16 |
| `svm_rbf/` | Ranh giới phi tuyến tốt hơn ranh giới tuyến tính | 12 |
| `extra_trees/` | Tổ hợp nhiều cây khai thác tương tác giữa các chiều | 8 |
| `mlp/` | Head neural network học thêm biểu diễn phi tuyến | 8 |
| `lda_shrinkage/` | Regularization ma trận hiệp phương sai của embedding | 12 |
| `pca_svm/` | Giảm nhiễu và decorrelate bằng PCA whitening trước SVM | 12 |
| `hist_boosting/` | Boosting trên các chiều được chọn bằng ANOVA của train | 8 |
| `soft_voting/` | Trung bình xác suất của các head bổ sung cho nhau | 11 ở vòng 1; tối đa 87 khi dùng đủ 6 head xác suất và tỷ trọng |

Mỗi phương pháp cơ sở thử cả toàn bộ train và chỉ các file gốc của train. Lọc augmentation không đổi source group hoặc nhãn của val/test. `C`, gamma, số láng giềng, kiến trúc MLP và cách kết hợp đều được chọn bằng **validation accuracy**, hòa thì dùng Macro-F1. Không có bảo đảm phương pháp mới sẽ tăng accuracy.

## Chạy từ thư mục gốc SER

```bash
python -m pip install -r emotion2vec_experiments/requirements.txt
python -u -m emotion2vec_experiments.run --cache emotion2vec_artifacts.zip
```

Hoặc dùng cache đã trích xuất trên Colab, không cần ZIP:

```bash
python -u -m emotion2vec_experiments.run \
  --cache /content/SER/emotion2vec_baseline/artifacts/embeddings
```

Chạy riêng một cách:

```bash
python -u -m emotion2vec_experiments.run --methods svm_rbf \
  --cache emotion2vec_artifacts.zip \
  --output-dir emotion2vec_experiments/artifacts/svm_run_01
```

`--methods` cũng nhận nhiều tên. Runner chỉ tạo soft voting khi có ít nhất hai phương pháp hỗ trợ xác suất. SVM không bật probability để tránh CV nội bộ tự chia các biến thể cùng source; SVM vẫn có đầy đủ dự đoán nhãn và metrics. MLP dừng sớm trên **val có sẵn**, không tự chia ngẫu nhiên các dòng train.

## Chạy vòng tiếp theo và dùng lại checkpoint

```bash
python -u -m emotion2vec_experiments.run \
  --cache emotion2vec_artifacts.zip \
  --methods lda_shrinkage pca_svm hist_boosting \
  --base-run emotion2vec_experiments/artifacts/comparison_20261203 \
  --weighted-voting \
  --output-dir emotion2vec_experiments/artifacts/refinement_20261203
```

Vòng này fit 32 cấu hình mới, dùng lại 5 head đã chọn của run trước, rồi xét 87 tổ hợp trung bình xác suất. Tỷ trọng 25/75 và 75/25 được thử cho từng cặp, ngoài trung bình đều. Các phép biến đổi PCA, ANOVA và scaler đều chỉ fit trên train. Boosting tắt early stopping nội bộ để không tự chia ngẫu nhiên các dòng cùng nguồn.

`--base-run` chỉ nhận checkpoint tin cậy do bạn tạo. Runner kiểm tra cấu hình encoder, hash embedding train/val và phiên bản scikit-learn trước khi tải lại. Sau khi tải, nó kiểm tra lại điểm validation. Các mô hình được tái sử dụng không fit lại; `run_config.json` phân biệt `methods` mới và `reused_methods`. File tìm kiếm validation của các mô hình cũ được sao chép kèm nguồn run, không tính là cấu hình vừa huấn luyện.

Phần **Vòng 2** ở cuối notebook có cell chạy tương ứng. Vì điểm test cũ đã được xem trước khi thiết kế vòng này, đây là thí nghiệm tiếp tục mang tính thăm dò. Việc khóa tham số trước lượt đánh giá test mới không biến test cũ thành một tập kiểm chứng độc lập.

Mặc định kết quả nằm tại `emotion2vec_experiments/artifacts/run_<timestamp>/`. Mỗi lần chạy cần thư mục output mới, không ghi đè checkpoint cũ. Runner in tiến độ cho từng cấu hình và lưu `validation_search.csv` sau mỗi cấu hình. Sweep chạy CPU, giới hạn BLAS 2 luồng và cây/k-NN 2 jobs; không cần GPU hay tải lại encoder.

## Kết quả lưu ở đâu

Trong mỗi run:

- `run_config.json`: phiên bản thư viện, seed, hash code, hash embedding train/val và cấu hình encoder.
- `selection_locked.json`: khóa các cấu hình và phương pháp khuyến nghị **trước khi nạp embedding test**.
- `comparison.csv`: bảng so sánh, sắp xếp theo validation. Cột `recommended_by_validation` chỉ đúng cho một phương pháp.
- `<method>/model.joblib`: checkpoint gồm classifier và cấu hình encoder sau khi run hoàn tất.
- `<method>/selection.json`, `validation_search.csv`: cấu hình được chọn và toàn bộ tìm kiếm validation.
- `<method>/val/`, `<method>/test/`: metrics, confusion matrix, classification report, predictions, subgroup metrics nếu metadata có giới tính/vùng miền.
- `mlp/epoch_history.csv`: lịch sử của cấu hình MLP được chọn và các epoch đã chạy, checkpoint ở epoch có validation tốt nhất.

Mỗi cách được đánh giá test một lần sau khi **toàn bộ** tìm kiếm validation đã hoàn tất. Không refit trên train+val. Sau khi xem test, không tiếp tục dùng test để điều chỉnh grid hoặc quyết định phương pháp cuối. Báo cáo điểm test của nhiều cách là mô tả thực nghiệm; phương pháp khuyến nghị vẫn lấy từ validation. Test hiện có đã từng được xem trong baseline, vì vậy xác nhận độc lập cuối cùng cần tập dữ liệu mới chưa từng dùng để lựa chọn.

Checkpoint được tạo bởi scikit-learn: dùng cùng phiên bản ghi trong `run_config.json` khi tải lại. Chỉ tải `joblib` do bạn tin cậy tạo ra.

## Dự đoán WAV mới

```bash
python -m emotion2vec_experiments.predict sample.wav \
  --checkpoint emotion2vec_experiments/artifacts/<run>/<method>/model.joblib \
  --device cpu
```

Lệnh này cần dependencies encoder trong `emotion2vec_baseline/requirements.txt`. SVM chỉ in nhãn; các cách còn lại in thêm xác suất bốn lớp.

## Notebook và kiểm tra

Phần **Thử các head khác trên embedding đã có** được thêm cuối `SER.ipynb`. Các cell `%%writefile` tự tạo đầy đủ package trên Colab, nên không cần chờ source mới được push lên GitHub. Phần notebook cũ được giữ nguyên. Chạy phần thí nghiệm sau khi đã có cache embedding; không cần chạy lại bước tải audio hoặc encoder.

```bash
python -m pytest emotion2vec_experiments/tests emotion2vec_baseline/tests -q
```

Các kiểm tra bao gồm ZIP/folder tương đương, lọc augmentation, scaler MLP chỉ fit train, checkpoint theo validation và khóa lựa chọn trước khi đọc test.

Để xuất báo cáo gọn và hình so sánh sau khi chạy xong (cần `matplotlib`):

```bash
python -m emotion2vec_experiments.summarize \
  emotion2vec_experiments/artifacts/<run> \
  --output-dir emotion2vec_experiments/results/<run> \
  --baseline-zip emotion2vec_artifacts.zip
```

Không cần `--baseline-zip` nếu chỉ muốn xem các phương pháp mới. Báo cáo gọn không chứa checkpoint hoặc dự đoán từng mẫu; bản đầy đủ vẫn nằm trong `artifacts/<run>`.

Tham khảo API: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).
