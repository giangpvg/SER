# Emotion2Vec baseline cho SER tiếng Việt

Baseline độc lập trong thư mục này: **WAV → Emotion2Vec đóng băng → embedding toàn câu → StandardScaler → Logistic Regression 4 lớp**.

Mục tiêu là so sánh biểu diễn pretrained với mô hình Hybrid hiện tại. Bộ phân loại được huấn luyện bằng nhãn người dùng trong `data/metadata.csv`; không dùng 9 xác suất cảm xúc của Emotion2Vec làm embedding hoặc làm nhãn huấn luyện.

Thứ tự nhãn dùng chung với `src/config.py`: **Angry=0, Happy=1, Sad=2, Neutral=3**. Đây là baseline tuyến tính; chưa fine-tune encoder và chưa tích hợp SentiV hay nhánh transcript.

## Cài đặt

Chạy tất cả lệnh từ thư mục gốc dự án, Python 3.10 trở lên. Nên dùng môi trường riêng cho baseline vì FunASR có thêm dependencies:

```bash
python -m venv emotion2vec_baseline/.venv
source emotion2vec_baseline/.venv/bin/activate
python -m pip install -r emotion2vec_baseline/requirements.txt
```

Trên Windows, kích hoạt bằng `emotion2vec_baseline\.venv\Scripts\activate`.

Nếu dùng GPU, cài cặp `torch`/`torchaudio` tương thích với CUDA trước, theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/). Không trộn phiên bản hai thư viện này. Mặc định code chạy CPU; thêm `--device cuda:0` cho trích xuất và dự đoán khi có GPU.

Model mặc định là [`emotion2vec/emotion2vec_plus_large`](https://huggingface.co/emotion2vec/emotion2vec_plus_large), tải từ Hugging Face qua FunASR ở lần chạy đầu. Có thể đổi `--model-id` khi trích xuất, ví dụ `emotion2vec/emotion2vec_plus_base`, với một `--cache-dir` riêng. Cần mạng và dung lượng đĩa để tải pretrained weights. Tham khảo [API chính thức](https://github.com/ddlBoJack/emotion2vec#inference-with-checkpoints) và điều kiện sử dụng checkpoint trên model card.

## 1. Dữ liệu và kiểm tra trước khi chạy

Dùng nguyên split của `data/metadata.csv`; không tự chia lại. Các cột bắt buộc: `sample_id`, `filepath`, `source_id`, `split`, `emotion`, `label`. Có `gender`, `region` thì đánh giá thêm theo nhóm. Nếu chưa có metadata, chuẩn bị dữ liệu theo hướng dẫn dự án rồi chạy `python -m src.prepare_data`.

`filepath` phải tương đối với `--audio-root` (mặc định là gốc dự án). Hỗ trợ cả:

- Các WAV trong `train/` và `test/`, hoặc `data/train/` và `data/test/`.
- `data/train.zip` và `data/test.zip`, chứa đường dẫn như `train/Female/.../sample.wav` và `test/Male/.../sample.wav`.

Code đọc trực tiếp ZIP, không cần giải nén và không tự sửa metadata. Nếu có cả WAV và ZIP thì ưu tiên WAV; nếu cả `train/` và `data/train/` có cùng file thì ưu tiên `train/` (tương tự với `test/`). Nếu dữ liệu ở nơi khác, truyền `--audio-root <audio_root>`; ZIP cũng có thể nằm ngay trong `<audio_root>`.

```bash
python -m emotion2vec_baseline.extract --check-only
```

Lệnh này kiểm tra metadata, trùng khóa, nhãn, nguồn bị trùng qua các tập và sự tồn tại của từng WAV. Nó chưa tải encoder và chưa kiểm tra nội dung âm thanh. Chia theo `source_id` không bảo đảm độc lập người nói khi không có `speaker_id`.

### Đường dẫn trên Colab và lỗi thiếu `config.json`

Ví dụ audio ở `/content/SER/data/train/Female/...`, trong khi metadata ghi `train/Female/...`, thì `--audio-root` là **`/content/SER/data`**, thư mục cha của `train/` và `test/`. Bản code hiện tại cũng tự tìm bố cục này khi dùng audio root mặc định `/content/SER`.

Chạy từ `/content/SER`. Trong một cell Colab, dùng `subprocess.run(..., check=True)` để dừng ngay nếu bước trước thất bại:

```python
%cd /content/SER
import subprocess
import sys

audio_root = "/content/SER/data"
subprocess.run([
    sys.executable, "-m", "emotion2vec_baseline.extract",
    "--audio-root", audio_root, "--check-only",
], check=True)
subprocess.run([
    sys.executable, "-m", "emotion2vec_baseline.extract",
    "--audio-root", audio_root, "--device", "cpu",
], check=True)  # Dùng cuda:0 nếu runtime có GPU tương thích.
subprocess.run([sys.executable, "-m", "emotion2vec_baseline.train"], check=True)
subprocess.run([sys.executable, "-m", "emotion2vec_baseline.evaluate"], check=True)
```

Nếu `extract` báo thiếu WAV, hãy kiểm tra đường dẫn được in ra và tải/mount đủ dữ liệu mà metadata tham chiếu, bao gồm file augmentation `aug_*.wav`. Repository chỉ có metadata, không chứa audio. Không xóa dòng metadata hay tạo `config.json` thủ công để vượt lỗi: cần trích xuất thành công trước khi train/evaluate. `--check-only` không tạo cache. Lỗi thiếu `artifacts/embeddings/config.json` sau lỗi WAV là hệ quả của bước trích xuất chưa khởi tạo cache.

## 2. Trích xuất embedding

```bash
python -m emotion2vec_baseline.extract --device cpu
```

Mặc định trích xuất `train`, `val`, `test`. Âm thanh được đưa về mono 16 kHz, loại DC và center-crop tối đa 6 giây như pipeline hiện tại. Các file ngắn được giữ nguyên, không pad chung batch; mỗi lần encoder nhận một mẫu. Dữ liệu rỗng, không hữu hạn hoặc quá ngắn sẽ gây lỗi thay vì bị bỏ qua âm thầm.

Muốn kiểm tra tải model và một vài file trước:

```bash
python -m emotion2vec_baseline.extract --limit 4 --cache-dir emotion2vec_baseline/artifacts/smoke
```

Cache smoke chỉ có vài mẫu, không dùng để huấn luyện/đánh giá toàn bộ.

Embedding được cache theo từng `sample_id`, có thể tiếp tục sau khi ngắt bằng cách chạy lại đúng lệnh. Config và snapshot metadata được lưu cùng cache. Khi đổi model, thời lượng hoặc tập mẫu, dùng thư mục cache mới. Khi thay nội dung WAV mà giữ nguyên metadata/config, dùng `--overwrite` để trích xuất lại toàn bộ cache.

Muốn đánh giá cả dữ liệu tăng cường, cần trích xuất vào cache khác và dùng cache đó xuyên suốt train/evaluate:

```bash
python -m emotion2vec_baseline.extract --splits train val test test_aug --cache-dir emotion2vec_baseline/artifacts/with_aug
```

## 3. Huấn luyện bộ phân loại

```bash
python -m emotion2vec_baseline.train
```

Scaler và Logistic Regression chỉ fit trên `train`. Code thử `C ∈ {0.01, 0.1, 1, 10}`, chọn bằng **Macro-F1 validation**, rồi lưu pipeline tốt nhất. Khi bằng điểm, ưu tiên C nhỏ hơn. Không đọc embedding test, không fit lại trên train+val. Cả train và val phải đủ bốn nhãn.

```bash
python -m emotion2vec_baseline.train --c-values 0.01 0.1 1 --max-iter 2000
```

Trích xuất encoder là bước tốn tài nguyên chính; huấn luyện head chạy trên CPU. Bộ phân loại `lbfgs` này không có khởi tạo ngẫu nhiên, nên chạy nhiều seed cho riêng head không phải thí nghiệm độc lập. Muốn khảo sát độ ổn định cần các group split hợp lệ khác nhau, đồng thời giữ cùng split giữa các mô hình so sánh.

## 4. Đánh giá và dự đoán

```bash
python -m emotion2vec_baseline.evaluate
python -m emotion2vec_baseline.predict <audio.wav>
```

`predict` tự dùng model và cấu hình tiền xử lý đã lưu cùng classifier. Kết quả là nhãn và xác suất cho bốn cảm xúc theo đúng thứ tự của dự án.

```bash
python -m emotion2vec_baseline.evaluate --split val
```

Các tùy chọn dùng thư mục riêng:

```bash
python -m emotion2vec_baseline.train --cache-dir <cache_dir> --output-dir <run_dir>
python -m emotion2vec_baseline.evaluate --cache-dir <cache_dir> --checkpoint <run_dir>/classifier.joblib
python -m emotion2vec_baseline.predict <audio.wav> --checkpoint <run_dir>/classifier.joblib
```

## Đầu ra

Tất cả đầu ra mặc định nằm trong `emotion2vec_baseline/artifacts/`, đã được bỏ qua bởi Git:

- `embeddings/`: snapshot metadata, config và các vector `.npz`.
- `linear/classifier.joblib`: scaler, classifier và cấu hình encoder.
- `linear/validation_search.csv`, `linear/training_summary.json`: chọn C và kết quả train sạch.
- `linear/test/metrics.csv`: Accuracy, Macro-F1, UAR, precision/recall macro.
- `linear/test/confusion_matrix.csv`, `classification_report.json`, `predictions.csv`.
- `linear/test/subgroup_metrics.csv`: kết quả theo giới tính/vùng miền nếu có metadata.

So sánh với `results/metrics.csv` của Hybrid trên cùng tập `test` gốc. Các metrics dùng đủ bốn lớp; nhóm nhỏ thiếu lớp vẫn giữ định nghĩa này. Không có bảo đảm accuracy sẽ tăng chỉ nhờ pretrained encoder.

## Kiểm tra offline

```bash
python -m pip install pytest
python -m pytest emotion2vec_baseline/tests -q
```

Tests kiểm tra rò rỉ group, scaler chỉ fit train, train không đọc test, đọc ZIP, resample/crop, tiếp tục cache, hợp đồng `feats` của FunASR và vòng train → evaluate → predict với embedding tổng hợp. Tests offline không tải Emotion2Vec và không đo hiệu năng SER thực tế. Dùng lệnh smoke ở trên để kiểm tra pretrained encoder với môi trường của bạn.

## Lịch sử triển khai

- 2026-12-02: thêm baseline đóng băng Emotion2Vec, head tuyến tính bốn lớp, CLI đầy đủ và hỗ trợ WAV/ZIP. Đã qua 13 tests offline, lint và kiểm tra đủ 10.067 đường dẫn train/val/test trong dữ liệu hiện tại. Môi trường kiểm tra chưa có FunASR; chưa chạy checkpoint Emotion2Vec thật hoặc huấn luyện trên embedding thật.
