# **KẾ HOẠCH TRIỂN KHAI MÔ HÌNH NHẬN DIỆN CẢM XÚC TIẾNG NÓI TIẾNG VIỆT**

Dựa trên kiến trúc trong ảnh, mình đề xuất xây dựng mô hình **Hybrid CNN-BiLSTM-Attention kết hợp BiLSTM-MLP** bằng Python và PyTorch.

Trong đó:

- **Nhánh 1:** Học đặc trưng thời gian – tần số từ Mel-spectrogram thông qua CNN, BiLSTM và Attention.
- **Nhánh 2:** Học đặc trưng âm học, ngữ âm và ngữ điệu thông qua hai luồng BiLSTM và MLP.
- **Feature Fusion:** Kết hợp vector đặc trưng của hai nhánh.
- **Classification:** Phân loại bốn cảm xúc Angry, Happy, Sad, Neutral.

Mình sẽ lựa chọn Mel-spectrogram cho phiên bản đầu tiên của Nhánh 1, thay vì sử dụng đồng thời Mel-spectrogram và MFCC, để thuận tiện cho việc xây dựng và kiểm tra mô hình.

# **I. Thiết kế tổng thể hệ thống**

**Module 1: Đọc và quản lý dữ liệu**

WAV · Gender · Region · Emotion

**Module 2: Tiền xử lý tín hiệu**

Mono · 16 kHz · Kiểm tra chất lượng

**NHÁNH 1**

**Module 3**

Log-Mel-spectrogram

80 × T

**Module 4: CNN**

T × 128

**Module 5: BiLSTM**

T × 128

**Module 6: Attention**

Vector 128D

**NHÁNH 2**

**Module 7**

Đặc trưng âm học và ngữ điệu

**Module 8: Chuẩn hóa**

Chuỗi thời gian + Vector thống kê

**BiLSTM**

Module 9

128D

**MLP**

Module 10

32D

**Concatenate**

Vector 160D

**Module 11: Feature Fusion**

# **288 chiều**

128D + 160D

**Module 12: Fully Connected + Softmax**

288 → 128 → 64 → 4

**Angry**

**Happy**

**Sad**

**Neutral**

Các kích thước 128, 32, 160 và 288 chiều là cấu hình cụ thể mình đề xuất để bạn có thể bắt đầu code ngay. Sau khi thực nghiệm, có thể điều chỉnh để cải thiện kết quả.

# **II. Tổ chức cấu trúc thư mục Source Code**

Bạn nên chia code theo từng chức năng, không nên viết toàn bộ mô hình trong một notebook duy nhất.

```
Speech_Emotion_Recognition/
│
├── data/
│   ├── raw/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   ├── processed/
│   ├── features/
│   │   ├── mel/
│   │   ├── temporal/
│   │   └── global/
│   └── metadata.csv
│
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_audio_preprocessing.ipynb
│   ├── 03_mel_features.ipynb
│   ├── 04_acoustic_features.ipynb
│   └── 05_experiments.ipynb
│
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── dataset.py
│   │
│   ├── features/
│   │   ├── mel_features.py
│   │   ├── temporal_features.py
│   │   ├── global_features.py
│   │   └── normalization.py
│   │
│   └── models/
│       ├── cnn.py
│       ├── bilstm.py
│       ├── attention.py
│       ├── mlp.py
│       ├── branch1.py
│       ├── branch2.py
│       └── hybrid_model.py
│
├── checkpoints/
│   ├── best_model.pth
│   └── scaler.pkl
│
├── results/
│   ├── figures/
│   ├── metrics.csv
│   └── confusion_matrix.png
│
├── train.py
├── evaluate.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

### **Thư viện cần sử dụng**

```
pip install torch torchaudio librosa soundfile
pip install praat-parselmouth numpy pandas scipy
pip install scikit-learn matplotlib seaborn tqdm joblib
pip install streamlit
```

| Thư viện          | Mục đích                                                        |
| ------------------- | ------------------------------------------------------------------ |
| Librosa             | Trích xuất Mel-spectrogram, MFCC, RMS, ZCR và đặc trưng phổ |
| SoundFile           | Đọc và ghi file WAV                                             |
| Praat-Parselmouth   | Pitch, Jitter, Shimmer, HNR, Formant                               |
| PyTorch             | Xây dựng và huấn luyện mô hình Deep Learning                |
| Scikit-learn        | Chuẩn hóa dữ liệu, đánh giá mô hình                       |
| Matplotlib, Seaborn | Trực quan hóa dữ liệu và kết quả                            |
| Streamlit           | Xây dựng giao diện dự đoán                                   |

# **III. Kế hoạch chi tiết từng Module**

## **Module 1. Thu thập, quản lý và khảo sát dữ liệu**

**File code:** `prepare_data.py`

### **1.1. Đầu vào**

Bộ dữ liệu tiếng nói tiếng Việt hiện có sẵn trong `d:\data_audio` với cấu trúc thư mục gốc:

```
data/raw/ (d:\data_audio\)
├── train/
│   ├── Female/
│   │   ├── mien_bac/
│   │   │   ├── Angry/
│   │   │   ├── Happy/
│   │   │   ├── Sad/
│   │   │   └── Neutral/
│   │   ├── mien_trung/
│   │   └── mien_nam/
│   └── Male/
│       ├── mien_bac/
│       ├── mien_trung/
│       └── mien_nam/
└── test/
    ├── Female/ ...
    └── Male/ ...
```

Thống kê thực tế trên toàn bộ dữ liệu hiện có (`train` + `test`):

| Thuộc tính                    | Số lượng      | Ghi chú                                                                        |
| ------------------------------- | ---------------- | ------------------------------------------------------------------------------- |
| Tổng file WAV                  | 10.800           | 100% 16.000 Hz, 1 kênh (Mono)                                                  |
| Thư mục `train/` hiện tại | 8.640            | 6.655 file gốc (`orig`) + 1.985 file tăng cường (`aug_`)                |
| Thư mục `test/` hiện tại  | 2.160            | 1.640 file gốc (`orig`) + 520 file tăng cường (`aug_`)                  |
| Định dạng mã hóa WAV       | 10.800           | 9.283 PCM 16-bit, 89 PCM 24-bit, **1.428 IEEE Float 32-bit**              |
| Angry / Happy / Sad / Neutral   | 2.700 mỗi lớp  | Cân bằng tuyệt đối giữa 4 cảm xúc                                       |
| Male / Female                   | 5.400 mỗi giới | Cân bằng giới tính                                                          |
| Bắc / Trung / Nam              | 3.600 mỗi miền | Cân bằng vùng miền                                                          |
| Thời lượng (Duration)        | 0,93s – 24,70s  | Median: 3,41s · P95: 5,00s · P99: 5,57s (`91` file > 6s, `14` file > 10s) |

### **1.2. Công việc cần code**

- Duyệt toàn bộ cả hai thư mục `train/` và `test/` bằng `pathlib` + `soundfile` (**không dùng module `wave` chuẩn** vì `wave` lỗi `unknown format: 3` với 1.428 file IEEE Float 32-bit).
- Parse tên file để trích xuất `gender`, `region`, `emotion`, `augmented`, `aug_type` và `source_id` chuẩn hóa (lưu ý biến thể tên như `pit1_noise15` và `pit_1_noise15`).
- Kiểm tra sample rate, số kênh, thời lượng và phát hiện file lỗi/rỗng/ngoại lệ thời lượng (`> 6–8s`).
- Tạo file `metadata.csv` và **chia lại `train / val / test` theo `source_id` (Group Split)** để loại bỏ rò rỉ dữ liệu mà không cần di chuyển file gốc trên đĩa.
- Kiểm tra xem có thể suy ra `speaker_id` từ chuỗi ID hay không (nếu không có `speaker_id`, ghi nhận rõ giới hạn đánh giá theo utterance-group trong báo cáo).
- Trực quan hóa phân bố dữ liệu theo lớp, giới tính, vùng miền và thời lượng.

### **1.3. Mã hóa nhãn**

```python
LABEL_MAP = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
    "Neutral": 3,
}
```

### **1.4. Đầu ra**

File `metadata.csv` có cấu trúc như sau:

| filename                                         | gender | region     | emotion | label | augmented | source_id                  | split |
| ------------------------------------------------ | ------ | ---------- | ------- | ----- | --------- | -------------------------- | ----- |
| Female_mien_bac_Happy_orig_0001.wav              | Female | mien_bac   | Happy   | 1     | False     | Female_mien_bac_Happy_0001 | train |
| Male_mien_trung_Angry_orig_0031.wav              | Male   | mien_trung | Angry   | 0     | False     | Male_mien_trung_Angry_0031 | val   |
| aug_Female_mien_bac_Angry_speed_09_0136_0136.wav | Female | mien_bac   | Angry   | 0     | True      | Female_mien_bac_Angry_0136 | train |

Bổ sung đầy đủ các cột `filepath`, `aug_type`, `duration`, `sample_rate`, `channels`, `subtype` và `speaker_id` (nếu xác định được).

### **1.5. Các hàm cần xây dựng**

```python
def scan_dataset(root_dir):
    pass

def parse_filename_metadata(file_path):
    pass

def get_audio_info(file_path):
    pass

def create_metadata(root_dir):
    pass

def split_dataset_by_source(metadata, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    pass

def plot_distribution(metadata):
    pass
```

**Lưu ý cực kỳ quan trọng (Sửa lỗi Data Leakage):**
Qua kiểm tra thực tế trên `d:\data_audio\train` và `d:\data_audio\test`, hiện đang có **568 khóa nguồn (`source_id`) bị trùng chéo giữa hai thư mục** (gồm **299 file `aug_`** trong `test` có bản gốc `orig` nằm ở `train`, và **269 file `aug_`** trong `train` có bản gốc `orig` nằm ở `test`). Nếu dùng nguyên 2 thư mục này để train/test, mô hình sẽ bị rò rỉ dữ liệu và cho kết quả ảo.

**Giải pháp bắt buộc:**

1. Gom toàn bộ 10.800 file vào `metadata.csv` và nhóm theo `source_id` (`(gender, region, emotion, id)`).
2. Dùng `StratifiedGroupKFold` / group split (tỷ lệ đề xuất `70% – 15% – 15%` theo nhóm nguồn, cân bằng theo `emotion × region × gender`) để **tuyệt đối không cho phép `orig` và các bản `aug_` của cùng một câu nằm ở hai tập khác nhau**.
3. Tập `val` và kết quả đánh giá chính trên `test` **chỉ sử dụng các file gốc (`augmented == False`)**; các file `aug_` thuộc nhóm `test` được tách riêng thành `test_aug` để đánh giá độ bền vững ở Mục XI.5.

## **Module 2. Tiền xử lý tín hiệu âm thanh**

**File code:** `preprocessing.py`

Minh họa dạng sóng trước và sau tiền xử lý, không phải tín hiệu đo từ dataset.

### **2.1. Mục đích**

Đưa các file âm thanh về cùng điều kiện kỹ thuật để cả hai nhánh có thể sử dụng chung một tín hiệu đầu vào.

### **2.2. Các bước xử lý**

| Bước                   | Phương pháp                                 | Mục đích                                                |
| ------------------------ | ---------------------------------------------- | ---------------------------------------------------------- |
| Đọc âm thanh          | `soundfile.read` (hỗ trợ IEEE Float)       | Chuyển WAV (PCM 16/24-bit & Float 32-bit) thành float32  |
| Chuyển Mono             | Trung bình các kênh nếu cần               | Đồng nhất 1 kênh                                       |
| Resampling               | 16.000 Hz (`librosa.resample` nếu cần)     | Đồng nhất tần số lấy mẫu                            |
| Kiểm tra biên độ     | NaN, Inf, clipping, tín hiệu im lặng        | Phát hiện dữ liệu bất thường                        |
| Loại DC Offset          | Trừ giá trị trung bình                     | Loại thành phần một chiều                             |
| Giới hạn thời lượng | Cắt/lấy cửa sổ tối đa (`MAX_DURATION`) | Tránh file ngoại lệ 24,7s làm phình padding cả batch |
| Lọc nhiễu              | Chỉ áp dụng khi thực sự cần thiết       | Hạn chế ảnh hưởng tạp âm                            |
| Padding                  | Thực hiện khi tạo batch (sau chuẩn hóa)   | Đồng nhất kích thước đầu vào                      |

### **2.3. Thông số đề xuất**

| Tham số       | Giá trị                                 |
| -------------- | ----------------------------------------- |
| Sample Rate    | 16.000 Hz                                 |
| Frame Length   | 25 ms = 400 mẫu                          |
| Hop Length     | 10 ms = 160 mẫu                          |
| FFT Size       | 512                                       |
| Audio Channels | 1                                         |
| Data Type      | float32                                   |
| Max Duration   | 6,0 giây (`96.000` mẫu, `T ≤ 601`) |

Vì 99% file trong bộ dữ liệu có thời lượng `≤ 5,57` giây (`91` file `> 6s`, `34` file `> 8s`, `14` file `> 10s`, tối đa `24,704s`), đặt ngưỡng `MAX_DURATION = 6.0` giây (hoặc `8.0` giây sau khi khảo sát các file dài) để tránh một file quá dài kéo cả batch phải pad tới `~2.471` khung: khi train có thể lấy random crop `6,0s` (ưu tiên đoạn có năng lượng tiếng nói), khi val/test dùng center crop hoặc trượt cửa sổ gộp xác suất.

Ví dụ, file âm thanh dài 3,5 giây có 56.000 mẫu tín hiệu. Khi trích xuất đặc trưng với bước dịch 10 ms và `center=True`, thu được khoảng 351 khung thời gian.

### **2.4. Các hàm cần xây dựng**

```python
def load_audio(file_path, sr=16000):
    pass

def remove_dc_offset(y):
    pass

def check_audio_quality(y, sr):
    pass

def limit_duration(y, sr=16000, max_duration=6.0, mode="center"):
    pass

def preprocess_audio(file_path, max_duration=6.0, mode="center"):
    pass
```

### **2.5. Đầu ra**

```python
y.shape = (56000,)  # ví dụ file 3,5s; tối đa 96000 mẫu nếu max_duration=6.0s
sr = 16000
```

Đây là tín hiệu dùng chung cho Nhánh 1 và Nhánh 2.

**Lưu ý:** Không nên chuẩn hóa peak hoặc RMS của từng file một cách tùy tiện vì Nhánh 2 sử dụng Energy làm đặc trưng cảm xúc. Tuy nhiên, do bộ dữ liệu hiện tại có sẵn augmentation tăng/giảm âm lượng (`gain_dn3db`, `gain_up3db`), giá trị `Log-RMS Mean` tuyệt đối sẽ biến động theo gain; cần chú trọng hơn vào độ biến thiên năng lượng (`Log-RMS Std`, delta RMS) trong phân tích đặc trưng.

# **IV. Xây dựng Nhánh 1 – CNN-BiLSTM-Attention**

## **Module 3. Trích xuất Log-Mel-spectrogram**

**File code:** `features/mel_features.py`

[Preprocessing the Audio Dataset - GeeksforGeeks](https://images.openai.com/static-rsc-4/RJlRUvS_SqbHdYk4PkTp-s310BhTUkSZ8Vm7w-s267aEMAbG2AY9IAwptBY2dEZ8WXlmFUrekj4V1RAQOMaYAgz09od1tGFX_1I7buXJLyS4cc5sw0tDQp_cz_lINs3CzYhcowcOxEkD5rHz4Fk_zFwXqwACw-JLgRW6BAEDvIE?purpose=inline)

### **3.1. Mục đích**

Chuyển tín hiệu âm thanh một chiều thành ma trận hai chiều biểu diễn sự phân bố năng lượng theo thời gian và tần số.

### **3.2. Quy trình xử lý**

**Tín hiệu âm thanh (Waveform)**

**Chia khung + Hàm cửa sổ Hann**

**STFT**

Biến đổi Fourier thời gian ngắn

**Power Spectrogram**

**Mel Filter Bank**

**Log-Mel-spectrogram**

80 × T

### **3.3. Thông số trích xuất**

| Thông số  | Giá trị |
| ----------- | --------- |
| Sample Rate | 16000     |
| n_fft       | 512       |
| win_length  | 400       |
| hop_length  | 160       |
| n_mels      | 80        |
| fmin        | 0 Hz      |
| fmax        | 8000 Hz   |
| Window      | Hann      |
| center      | True      |

### **3.4. Code lõi**

```python
import librosa
import numpy as np


def extract_mel(y, sr=16000):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=80,
        fmin=0,
        fmax=8000,
        power=2.0,
        center=True,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    return log_mel.astype(np.float32)
```

### **3.5. Đầu ra, chuẩn hóa và SpecAugment**

Với file WAV dài 3,5 giây:

```python
mel.shape = (80, 351)
```

Khi đưa vào CNN, thêm chiều channel và batch:

```python
mel.shape = (B, 1, 80, T)
```

Trong đó `B` là batch size, `T` là số khung thời gian.

- **Quy tắc chuẩn hóa (`mel_scaler.pkl`):** Tính `mean` và `std` **riêng cho từng Mel bin (`shape = (80, 1)`)** chỉ trên các khung thật (không tính padding) của **tập `train`**. Luôn **chuẩn hóa trước rồi mới zero-pad `0.0`** khi tạo batch để phần padding không bị lệch phân phối và không kéo sai thống kê.
- **SpecAugment khi train:** Vì dữ liệu được lưu sẵn ra `.npz`, nên áp dụng `torchaudio.transforms.FrequencyMasking` và `TimeMasking` trực tiếp trên tensor `mel` trong `Dataset`/`train` (chỉ bật khi `training=True`, không mask vào phần padding hoặc mask lại sau) để giảm overfitting.

## **Module 4. CNN – Trích xuất đặc trưng phổ âm**

**File code:** `models/cnn.py`

### **4.1. Nhiệm vụ**

CNN học các mẫu đặc trưng cục bộ trong Log-Mel-spectrogram như cấu trúc phổ, vùng năng lượng mạnh và các biến đổi phổ liên quan đến phát âm.

### **4.2. Thiết kế kiến trúc**

Giảm kích thước trục tần số nhưng giữ nguyên trục thời gian T.

| Layer             | Cấu hình                 | Output Shape       |
| ----------------- | -------------------------- | ------------------ |
| Input             | Log-Mel                    | B × 1 × 80 × T  |
| Conv2D 1          | 16 filters, kernel 3×3    | B × 16 × 80 × T |
| ReLU + MaxPool    | Pool (2,1)                 | B × 16 × 40 × T |
| Conv2D 2          | 32 filters, kernel 3×3    | B × 32 × 40 × T |
| ReLU + MaxPool    | Pool (2,1)                 | B × 32 × 20 × T |
| Conv2D 3          | 64 filters, kernel 3×3    | B × 64 × 20 × T |
| ReLU + MaxPool    | Pool (2,1)                 | B × 64 × 10 × T |
| Reshape           | Gộp channel và frequency | B × T × 640      |
| Linear Projection | 640 → 128                 | B × T × 128      |

Các lớp Conv2D sử dụng stride 1 và padding 1. Có thể bổ sung `BatchNorm2d` sau mỗi `Conv2d` (trước `ReLU`) để ổn định hội tụ.

**Điểm quan trọng:**

1. Chọn MaxPooling `(2,1)` để giảm chiều tần số, không làm giảm số bước thời gian. Nhờ đó, BiLSTM phía sau vẫn nhận được thông tin diễn biến của tiếng nói theo thời gian.
2. Vì `Conv2d` với `kernel=3×3, padding=1` sẽ trượt qua ranh giới giữa khung thật cuối cùng và vùng padding, cần **nhân lại `mask`** sau khi Reshape/Projection (`cnn_output = cnn_output * mask.unsqueeze(-1)`) trước khi đưa sang BiLSTM.

### **4.3. Đầu ra CNN**

```python
cnn_output.shape = (B, T, 128)
```

## **Module 5. BiLSTM – Học đặc trưng thời gian**

**File code:** `models/bilstm.py`

### **5.1. Mục đích**

CNN học đặc trưng phổ tại các vùng cục bộ, còn BiLSTM học mối quan hệ giữa những vùng đó trong toàn bộ câu nói.

BiLSTM học chuỗi đặc trưng theo chiều thuận và chiều ngược.

### **5.2. Cấu hình đề xuất**

```python
self.bilstm = nn.LSTM(
    input_size=128,
    hidden_size=64,
    num_layers=1,
    batch_first=True,
    bidirectional=True,
)
```

| Tham số         | Giá trị |
| ---------------- | --------- |
| Input size       | 128       |
| Hidden size      | 64        |
| Number of layers | 1         |
| Bidirectional    | True      |
| Output size      | 128       |

Do BiLSTM xử lý cả hai chiều:

\\[ D\_{output}=64\times2=128 \\]

### **5.3. Đầu vào và đầu ra**

```python
# Đầu vào: (B, T, 128)
# Đầu ra: (B, T, 128)
```

Khi các file có độ dài khác nhau, sử dụng `pack_padded_sequence(..., enforce_sorted=False)` và `pad_packed_sequence(..., total_length=T)` để BiLSTM không học từ các khung padding và giữ đúng chiều `T` của batch.

## **Module 6. Attention – Tập trung vào đoạn tiếng nói quan trọng**

**File code:** `models/attention.py`

### **6.1. Mục đích**

Không phải tất cả thời điểm trong câu nói đều chứa lượng thông tin cảm xúc giống nhau. Attention học trọng số để tổng hợp những khung thời gian có ích cho nhiệm vụ phân loại.

Ví dụ minh họa trọng số Attention, không phải kết quả huấn luyện thực tế.

### **6.2. Công thức**

Tính điểm Attention:

\\[ e_t=v^T\tanh(Wh_t+b) \\]

Chuẩn hóa trọng số:

\\[ \alpha_t=\frac{\exp(e_t)} {\sum\_{j=1}^{T}\exp(e_j)} \\]

Tạo vector tổng hợp:

\\[ z_1=\sum\_{t=1}^{T}\alpha_t h_t \\]

Trong đó \\(h_t\\) là vector đầu ra BiLSTM tại thời điểm \\(t\\), còn \\(\alpha_t\\) là trọng số Attention.

### **6.3. Code lõi**

```python
import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x, mask=None):
        scores = self.score(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return context, weights
```

`mask` là tensor Boolean, với `True` biểu thị khung âm thanh hợp lệ. Những khung padding không được tham gia Attention.

### **6.4. Đầu ra cuối cùng của Nhánh 1**

Branch 1 – Spectral Feature Embedding

# **128 chiều**

Tensor shape: (B, 128)

Nhánh 1 hoàn chỉnh:

```
Log-Mel-spectrogram
        ↓
       CNN
        ↓
     BiLSTM
        ↓
    Attention
        ↓
 Vector 128 chiều
```

# **V. Xây dựng Nhánh 2 – Đặc trưng âm học, ngữ âm và ngữ điệu**

Đây là nhánh quan trọng nhất để thể hiện kiến thức chuyên môn của môn **Xử lý âm thanh tiếng nói**. Thay vì để Deep Learning tự học toàn bộ thông tin từ ảnh phổ, nhánh này chủ động trích xuất những đại lượng có ý nghĩa về mặt âm học.

## **Module 7. Trích xuất đặc trưng âm học**

**File code:**

```
features/temporal_features.py
features/global_features.py
```

### **7.1. Phân chia các nhóm đặc trưng**

| Nhóm                 | Đặc trưng      | Đơn vị              | Công cụ        | Mạng xử lý   |
| --------------------- | ----------------- | ---------------------- | ---------------- | --------------- |
| Cao độ              | Pitch F0          | Hz                     | Parselmouth      | BiLSTM          |
| Năng lượng         | RMS               | Biên độ RMS         | Librosa          | BiLSTM          |
| Dao động tín hiệu | ZCR               | Tỷ lệ                | Librosa          | BiLSTM          |
| Âm sắc              | Spectral Centroid | Hz                     | Librosa          | BiLSTM          |
| Âm sắc              | Spectral Rolloff  | Hz                     | Librosa          | BiLSTM          |
| Biến thiên phổ     | Spectral Flux     | Tùy cách chuẩn hóa | Librosa, NumPy   | BiLSTM          |
| Cấu âm              | Formant F1        | Hz                     | Parselmouth      | BiLSTM          |
| Cấu âm              | Formant F2        | Hz                     | Parselmouth      | BiLSTM          |
| Cấu âm              | Formant F3        | Hz                     | Parselmouth      | BiLSTM          |
| Chất lượng giọng  | Jitter            | Tỷ lệ hoặc %        | Parselmouth      | MLP             |
| Chất lượng giọng  | Shimmer           | Tỷ lệ hoặc %        | Parselmouth      | MLP             |
| Chất lượng giọng  | HNR               | dB                     | Parselmouth      | MLP             |
| Nhịp điệu          | Pause Ratio       | Tỷ lệ hoặc %        | VAD              | MLP             |
| Nhịp điệu          | Speech Rate       | Âm tiết/giây        | ASR + Transcript | MLP (mở rộng) |

### **7.2. Luồng A – Đặc trưng theo thời gian**

Trích xuất chín đặc trưng âm học theo thời gian, sau đó bổ sung bốn cột chỉ báo hợp lệ.

**Pitch F0**

Hz

**RMS Energy**

Amplitude

**Zero Crossing Rate**

Ratio

**Spectral Centroid**

Hz

0 giây ───────────────────────── 3,5 giâyĐường đặc trưng giả định minh họa dạng dữ liệu theo thời gian.

Các đặc trưng được căn chỉnh về cùng mốc thời gian của Librosa (`t_ref = librosa.frames_to_time(np.arange(T), sr=16000, hop_length=160)`), cách nhau 10 ms. Vì Praat tính khung theo độ dài cửa sổ tối thiểu (nên số khung trả về **ít hơn `T` của Librosa** và lệch mốc đầu/cuối), bắt buộc phải **lấy mẫu/ánh xạ trực tiếp theo `t_ref`** bằng `pitch.get_value_at_time(t)` và `formant.get_value_at_time(k, t)` (trả về `NaN` nếu ngoài miền đo hoặc khung vô thanh) thay vì ghép trực tiếp mảng. Nhờ đó `temporal_features.shape[0]` luôn khớp chính xác bằng `T = mel.shape[1]`.

#### **A. Pitch – Tần số cơ bản**

Sử dụng Praat-Parselmouth:

```python
sound = parselmouth.Sound(y, sampling_frequency=16000)
pitch = sound.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=600)

# Lấy mẫu theo đúng lưới thời gian t_ref của Librosa
f0 = np.array([pitch.get_value_at_time(float(t)) for t in t_ref], dtype=np.float32)
voiced_flag = (~np.isnan(f0) & (f0 > 0)).astype(np.float32)
f0 = np.where(voiced_flag > 0, f0, 0.0).astype(np.float32)
```

Thông số 60–600 Hz là khoảng tìm kiếm ban đầu cho dataset gồm cả nam và nữ; cần kiểm tra các trường hợp sai quãng tám hoặc không xác định được F0 (đặc biệt trên các file `noise_15db`, `pit1_noise15`).

Khung vô thanh hoặc ngoài vùng cửa sổ Praat trả về `NaN` (chuyển thành `0.0` trước khi chuẩn hóa) kèm `voiced_flag = 0`. Không nội suy F0 xuyên qua toàn bộ đoạn vô thanh.

#### **B. RMS Energy**

Công thức:

\\[ RMS_t=\sqrt{\frac{1}{N} \sum\_{n=1}^{N}x_t[n]^2} \\]

Code:

```python
rms = librosa.feature.rms(
    y=y, frame_length=400, hop_length=160, center=True
)[0]
```

Có thể sử dụng log-RMS để giảm độ chênh lệch giữa các giá trị.

#### **C. Zero Crossing Rate**

```python
zcr = librosa.feature.zero_crossing_rate(
    y, frame_length=400, hop_length=160, center=True
)[0]
```

ZCR mô tả mức độ đổi dấu của tín hiệu trong từng khung.

#### **D. Spectral Centroid**

```python
centroid = librosa.feature.spectral_centroid(
    y=y, sr=16000, n_fft=512, win_length=400, hop_length=160
)[0]
```

Đặc trưng này mô tả trọng tâm phổ tần số.

#### **E. Spectral Rolloff**

```python
rolloff = librosa.feature.spectral_rolloff(
    y=y, sr=16000, n_fft=512, win_length=400, hop_length=160, roll_percent=0.85
)[0]
```

Xác định vị trí tần số mà bên dưới nó chứa 85% tổng độ lớn phổ theo cách tính mặc định của Librosa.

#### **F. Spectral Flux**

Tính sự thay đổi giữa phổ của hai khung liên tiếp:

\\[ Flux_t=\sqrt{ \sum_k(\hat S\_{k,t}-\hat S\_{k,t-1})^2} \\]

Trong đó \\(\hat S\\) là phổ độ lớn được chuẩn hóa theo từng khung.

```python
S = np.abs(librosa.stft(y, n_fft=512, win_length=400, hop_length=160))
S = S / (S.sum(axis=0, keepdims=True) + 1e-8)
flux = np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))
flux = np.insert(flux, 0, 0.0)
```

#### **G. Formant F1, F2, F3**

Dùng phương pháp Burg trong Praat để ước lượng các tần số cộng hưởng.

```python
formant = sound.to_formant_burg(
    time_step=0.01,
    max_number_of_formants=5,
    maximum_formant=5500,
    window_length=0.025,
)

# Lấy giá trị F1, F2, F3 tại từng mốc t_ref và tạo cờ hợp lệ
f1 = np.array([formant.get_value_at_time(1, float(t)) for t in t_ref], dtype=np.float32)
f2 = np.array([formant.get_value_at_time(2, float(t)) for t in t_ref], dtype=np.float32)
f3 = np.array([formant.get_value_at_time(3, float(t)) for t in t_ref], dtype=np.float32)
```

Giá trị `maximum_formant=5500` phù hợp giọng nữ, còn giọng nam thường dùng `5000` Hz (có thể kiểm tra thực nghiệm theo giới tính hoặc giữ một cấu hình thống nhất vì lúc dự đoán file mới chưa biết giới tính). Formant chủ yếu nên được khai thác trên những đoạn hữu thanh (`voiced_flag == 1`), kiểm tra `NaN` để gán `f1_valid`, `f2_valid`, `f3_valid` tương ứng.

### **7.3. Ma trận đầu ra của Luồng A**

Ví dụ ba khung thời gian sau khi trích xuất:

| Frame | F0  | RMS  | ZCR  | Centroid | Rolloff | Flux | F1  | F2   | F3   |
| ----- | --- | ---- | ---- | -------- | ------- | ---- | --- | ---- | ---- |
| 1     | 180 | 0.08 | 0.05 | 1500     | 3200    | 0.00 | 500 | 1450 | 2500 |
| 2     | 195 | 0.11 | 0.07 | 1700     | 3500    | 0.12 | 520 | 1500 | 2550 |
| 3     | 210 | 0.14 | 0.09 | 1850     | 3900    | 0.16 | 550 | 1600 | 2600 |

Đây là ví dụ giả định về dữ liệu đầu ra.

Ngoài chín cột trên, thêm bốn cột:

- `voiced_flag`
- `f1_valid`
- `f2_valid`
- `f3_valid`

Mục đích là giúp mạng nhận biết giá trị nào thực sự được đo và giá trị nào không xác định được.

Với file dài 3,5 giây:

```
temporal_features.shape = (351, 13)
```

Đây là đầu vào của BiLSTM thuộc Nhánh 2.

### **7.4. Luồng B – Đặc trưng tổng hợp toàn câu**

Luồng này mô tả các đặc điểm chung của chất lượng giọng và nhịp điệu trong một file âm thanh.

#### **A. Jitter**

Jitter đo mức biến thiên chu kỳ dao động giữa các chu kỳ dây thanh liên tiếp.

\\[ Jitter\_{local}= \frac{ \frac{1}{N-1}\sum\_{i=1}^{N-1}|T_i-T\_{i+1}| }{ \frac{1}{N}\sum\_{i=1}^{N}T_i } \\]

#### **B. Shimmer**

Shimmer đo mức biến thiên biên độ giữa các chu kỳ.

\\[ Shimmer\_{local}= \frac{ \frac{1}{N-1}\sum\_{i=1}^{N-1}|A_i-A\_{i+1}| }{ \frac{1}{N}\sum\_{i=1}^{N}A_i } \\]

#### **C. HNR**

\\[ HNR=10\log\_{10} \left(\frac{P\_{harmonic}}{P\_{noise}}\right) \\]

Trong đó \\(P\_{harmonic}\\) là công suất thành phần hài và \\(P\_{noise}\\) là công suất thành phần nhiễu.

Code lõi trích xuất ba đại lượng:

```python
import numpy as np
import parselmouth
from parselmouth.praat import call

sound = parselmouth.Sound(y, sampling_frequency=16000)
point_process = call(sound, "To PointProcess (periodic, cc)", 60, 600)

jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
shimmer = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

harmonicity = sound.to_harmonicity_cc(time_step=0.01, minimum_pitch=60, silence_threshold=0.1, periods_per_window=1.0)
hnr_values = harmonicity.values[0]
# Lọc bỏ khung vô thanh/im lặng (Praat gán mặc định -200 dB hoặc NaN)
valid_hnr = hnr_values[np.isfinite(hnr_values) & (hnr_values > -200.0)]
hnr_mean = float(np.mean(valid_hnr)) if len(valid_hnr) > 0 else 0.0
hnr_valid = 1.0 if len(valid_hnr) > 0 else 0.0
```

**Lưu ý quan trọng:**

- Trong Praat, các khung im lặng hoặc vô thanh của `Harmonicity` được gán giá trị **`-200 dB`** (hoặc `NaN`). Bắt buộc phải lọc điều kiện `hnr_values > -200.0` trước khi tính trung bình, nếu không `HNR mean` sẽ bị kéo tụt sai hoàn toàn.
- Khi kiểm tra `jitter` hoặc `shimmer`, nếu trả về `NaN` (do câu quá ngắn hoặc không tìm thấy chu kỳ tuần hoàn ổn định), cần đặt giá trị `0.0` và gán cờ `jitter_valid = 0` / `shimmer_valid = 0`.
- Trên các file tăng cường có nhiễu nền (`noise_15db`, `pit1_noise15`), cần kiểm tra tỷ lệ `*_valid` và phân bố nhiễu của Jitter/Shimmer/HNR/Pause Ratio trong notebook `04_acoustic_features.ipynb`.

#### **D. Pause Ratio – Tỷ lệ khoảng ngắt**

\\[ PauseRatio= \frac{T\_{pause}}{T\_{total}} \\]

Ví dụ, file nói dài 5 giây, có tổng thời lượng khoảng ngắt bên trong câu là 0,8 giây thì:

\\[ PauseRatio=\frac{0.8}{5}=0.16 \\]

Tức 16% thời lượng.

Đề xuất sử dụng Voice Activity Detection (VAD), xác định các khoảng ngắt bên trong phát ngôn. Có thể thử ngưỡng khoảng ngắt tối thiểu 150 ms rồi điều chỉnh dựa trên dữ liệu thực tế.

#### **E. Speech Rate – Tốc độ nói**

\\[ SpeechRate= \frac{\text{Số âm tiết}}{\text{Thời lượng phát ngôn}} \\]

Do dataset hiện tại không có transcript, mình đề xuất **chưa sử dụng Speech Rate trong phiên bản đầu tiên**.

Sau khi mô hình hoạt động ổn định, có thể bổ sung Whisper hoặc công cụ ASR tiếng Việt để phiên âm và ước lượng số âm tiết.

### **7.5. Vector đặc trưng tổng hợp đề xuất**

| STT | Tên đặc trưng | Ví dụ |
| --- | ----------------- | ------- |
| 1   | Jitter            | 0.012   |
| 2   | Shimmer           | 0.035   |
| 3   | HNR mean          | 18.5    |
| 4   | Pause Ratio       | 0.16    |
| 5   | Log-F0 Mean       | 5.25    |
| 6   | Log-F0 Std        | 0.18    |
| 7   | Log-RMS Mean      | -2.53   |
| 8   | Log-RMS Std       | 0.41    |
| 9   | Jitter valid      | 1       |
| 10  | Shimmer valid     | 1       |
| 11  | HNR valid         | 1       |
| 12  | F0 valid          | 1       |

Số liệu trong bảng là ví dụ minh họa, trong đó log sử dụng logarithm tự nhiên.

Như vậy:

```
global_features.shape = (12,)
```

### **7.6. Các hàm cần xây dựng**

```python
def extract_pitch(y, sr, t_ref):
    pass

def extract_rms(y, sr):
    pass

def extract_zcr(y, sr):
    pass

def extract_spectral_features(y, sr):
    pass

def extract_formants(y, sr, t_ref):
    pass

def extract_voice_quality(y, sr):
    pass

def extract_pause_ratio(y, sr):
    pass

def extract_temporal_features(y, sr, t_ref):
    pass

def extract_global_features(y, sr, temporal_features):
    pass
```

Kết quả cuối cùng của Module 7:

```python
temporal_features  # (T, 13)
global_features    # (12,)
```

## **Module 8. Chuẩn hóa đặc trưng**

**File code:** `features/normalization.py`

### **8.1. Vấn đề**

Các đặc trưng có đơn vị và thang đo rất khác nhau.

**Trước khi chuẩn hóa**

Pitch

200

RMS

0.08

Jitter

0.02

Centroid

1500

Formant F3

2500

**Standardization**

\\[ x'=\frac{x-\mu}{\sigma} \\]

Chuẩn hóa riêng từng đặc trưng theo trung bình và độ lệch chuẩn của tập train.

### **8.2. Công việc cần code**

- Tính `mean` và `std` cho từng đặc trưng liên tục trên **tập `train`**.
- Loại các vị trí padding và các phép đo không hợp lệ (`*_valid == 0`, `voiced_flag == 0` với F0/Formant) khỏi quá trình tính thống kê.
- Chuẩn hóa **trước khi zero-pad** ở bước tạo batch cho cả `train`, `val`, `test` bằng cùng bộ thông số.
- Giữ nguyên các cột chỉ báo hợp lệ `0/1` (không chuẩn hóa).
- Đặt giá trị không hợp lệ về `0.0` **sau khi chuẩn hóa** (đồng thời giữ nguyên cột mask `0` tương ứng) để nhất quán với phần zero-padding.
- Lưu bộ chuẩn hóa bằng `joblib`.

Nên có ba bộ chuẩn hóa độc lập:

```
mel_scaler.pkl       # mean/std theo 80 Mel bins: shape (80, 1)
temporal_scaler.pkl  # mean/std cho 9 đặc trưng liên tục theo khung
global_scaler.pkl    # mean/std cho 8 đặc trưng liên tục toàn câu
```

### **8.3. Đầu ra**

```python
temporal_features.shape = (T, 13)
global_features.shape = (12,)
```

Kích thước không đổi, chỉ thay đổi giá trị số.

## **Module 9. BiLSTM của Nhánh 2**

**File code:** `models/branch2.py`

### **9.1. Mục đích**

Học sự thay đổi của các đặc trưng âm học và ngữ điệu theo thời gian.

Ví dụ, hai câu nói có cùng Pitch trung bình nhưng đường biến thiên ngữ điệu trái ngược nhau:

Cả hai chuỗi có F0 trung bình 200 Hz nhưng diễn biến theo thời gian khác nhau.

BiLSTM có thể khai thác sự khác biệt này, trong khi MLP chỉ nhận các thống kê trung bình sẽ không phân biệt trực tiếp được.

### **9.2. Cấu hình mạng**

```python
self.temporal_bilstm = nn.LSTM(
    input_size=13,
    hidden_size=64,
    num_layers=1,
    batch_first=True,
    bidirectional=True,
)
```

| Layer               | Input         | Output        |
| ------------------- | ------------- | ------------- |
| BiLSTM              | B × T × 13  | B × T × 128 |
| Masked Mean Pooling | B × T × 128 | B × 128      |
| Dropout             | B × 128      | B × 128      |

Sử dụng `pack_padded_sequence` / `pad_packed_sequence` trước Masked Mean Pooling để tổng hợp các hidden state hợp lệ thành một vector cố định.

\\[ z\_{temporal}= \frac{\sum\_{t=1}^{T}m_t h_t} {\sum\_{t=1}^{T}m_t} \\]

Trong đó \\(m_t\\) là mask phân biệt khung âm thanh thật và khung padding.

### **9.3. Đầu ra**

```python
temporal_embedding.shape = (B, 128)
```

## **Module 10. MLP của Nhánh 2**

**File code:** `models/mlp.py`

### **10.1. Mục đích**

Học mối quan hệ phi tuyến giữa Jitter, Shimmer, HNR, Pause Ratio và các đặc trưng thống kê toàn câu.

### **10.2. Kiến trúc**

Sơ đồ minh họa các lớp MLP, không hiển thị toàn bộ nơ-ron.

```python
self.global_mlp = nn.Sequential(
    nn.Linear(12, 64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 32),
    nn.ReLU(),
)
```

### **10.3. Đầu ra**

```python
global_embedding.shape = (B, 32)
```

### **10.4. Kết hợp hai luồng bên trong Nhánh 2**

```python
branch2_output = torch.cat([temporal_embedding, global_embedding], dim=1)
```

**BiLSTM**

# **128D**

**MLP**

# **32D**

# **Vector Nhánh 2: 160D**

Đây là vector biểu diễn đặc trưng âm học và ngữ điệu để đưa sang khối Feature Fusion.

# **VI. Kết hợp hai nhánh và phân loại cảm xúc**

## **Module 11. Feature Fusion**

**File code:** `models/hybrid_model.py`

### **11.1. Mục đích**

Kết hợp thông tin học được từ ảnh phổ của Nhánh 1 với thông tin âm học, ngữ âm và ngữ điệu từ Nhánh 2.

Ở phiên bản đầu tiên, sử dụng phương pháp **Early Feature Concatenation ở cấp vector biểu diễn**, tức hợp nhất đặc trưng trước bộ phân loại chung.

**Nhánh 1**

# **128D**

Đặc trưng phổ

**Nhánh 2**

# **160D**

Đặc trưng âm học và ngữ điệu

**128**

**160**

# **288 chiều**

Vector đặc trưng hợp nhất

### **11.2. Code**

```python
# Chuẩn hóa từng nhánh trước khi nối để tránh Nhánh 1 lấn át Nhánh 2
b1_norm = self.norm_branch1(branch1_output)
b2_norm = self.norm_branch2(branch2_output)
fusion = torch.cat([b1_norm, b2_norm], dim=1)
```

### **11.3. Đầu ra**

```python
branch1_output.shape = (B, 128)
branch2_output.shape = (B, 160)
fusion.shape = (B, 288)
```

**Điểm quan trọng (Cân bằng 2 nhánh):** Vì Nhánh 1 (CNN + BiLSTM) có số tham số và biên độ đặc trưng lớn hơn Nhánh 2, việc đặt `nn.LayerNorm(128)` cho Nhánh 1 và `nn.LayerNorm(160)` cho Nhánh 2 **trước khi `torch.cat`** giúp cân bằng thang đo và gradient giữa hai nhánh.

## **Module 12. Fully Connected + Softmax**

**File code:** `models/hybrid_model.py`

### **12.1. Kiến trúc bộ phân loại**

| Layer                    | Input Size | Output Size |
| ------------------------ | ---------- | ----------- |
| Per-branch LayerNorm     | 128 / 160  | 128 / 160   |
| Concatenate              | 128 + 160  | 288         |
| Fully Connected 1        | 288        | 128         |
| ReLU                     | 128        | 128         |
| Dropout                  | 128        | 128         |
| Fully Connected 2        | 128        | 64          |
| ReLU                     | 64         | 64          |
| Dropout                  | 64         | 64          |
| Fully Connected 3        | 64         | 4           |
| Softmax (khi dự đoán) | 4          | 4           |

### **12.2. Code**

```python
self.norm_branch1 = nn.LayerNorm(128)
self.norm_branch2 = nn.LayerNorm(160)
self.classifier = nn.Sequential(
    nn.Linear(288, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 4),
)
```

Khi dự đoán:

```python
probabilities = torch.softmax(logits, dim=1)
prediction = torch.argmax(probabilities, dim=1)
```

### **12.3. Ví dụ kết quả dự đoán**

**File âm thanh tiếng Việt**

example.wav · 3,5 giây · 16 kHz

Cảm xúc dự đoán

# **Angry – Tức giận**

Angry

85%

Happy

8%

Sad

5%

Neutral

2%

Kết quả giả định để minh họa giao diện đầu ra.

**Lưu ý khi code PyTorch:** Không đặt Softmax trong đầu ra mô hình khi huấn luyện bằng `CrossEntropyLoss`, vì hàm loss này đã xử lý LogSoftmax bên trong. Chỉ sử dụng Softmax khi cần lấy phân bố xác suất dự đoán.

# **VII. Tổng hợp kích thước đầu vào và đầu ra của toàn bộ kiến trúc**

Đây là bảng bạn nên sử dụng để kiểm tra kích thước tensor trong quá trình lập trình, tránh lỗi khi kết nối các module.

Giả sử `batch_size = 16` và các file trong batch có độ dài sau padding tương ứng 351 khung.

| Module               | Input Shape           | Output Shape          |
| -------------------- | --------------------- | --------------------- |
| Audio Input          | WAV                   | 56000 mẫu (ví dụ)  |
| Preprocessing        | WAV                   | 56000 mẫu (ví dụ)  |
| Log-Mel              | 56000                 | 80 × 351             |
| CNN Input            | 16 × 1 × 80 × 351  | —                    |
| CNN Block 1          | 16 × 1 × 80 × 351  | 16 × 16 × 40 × 351 |
| CNN Block 2          | 16 × 16 × 40 × 351 | 16 × 32 × 20 × 351 |
| CNN Block 3          | 16 × 32 × 20 × 351 | 16 × 64 × 10 × 351 |
| Reshape              | 16 × 64 × 10 × 351 | 16 × 351 × 640      |
| Projection           | 16 × 351 × 640      | 16 × 351 × 128      |
| BiLSTM Nhánh 1      | 16 × 351 × 128      | 16 × 351 × 128      |
| Attention            | 16 × 351 × 128      | 16 × 128             |
| Temporal Features    | Audio                 | 16 × 351 × 13       |
| Global Features      | Audio                 | 16 × 12              |
| BiLSTM Nhánh 2      | 16 × 351 × 13       | 16 × 351 × 128      |
| Masked Mean Pooling  | 16 × 351 × 128      | 16 × 128             |
| MLP Nhánh 2         | 16 × 12              | 16 × 32              |
| Nhánh 2 Concatenate | 128 + 32              | 16 × 160             |
| Feature Fusion       | 128 + 160             | 16 × 288             |
| FC1                  | 16 × 288             | 16 × 128             |
| FC2                  | 16 × 128             | 16 × 64              |
| FC3                  | 16 × 64              | 16 × 4               |
| Softmax              | 16 × 4               | 16 × 4               |

# **VIII. Xây dựng Dataset và DataLoader**

**File code:** `dataset.py`

## **1. Lưu đặc trưng đã trích xuất**

Không nên trích xuất lại Mel-spectrogram, Pitch, Jitter, Shimmer và Formant ở mỗi epoch vì sẽ mất rất nhiều thời gian.

Nên trích xuất trước một lần và lưu ra file `.npy` hoặc `.npz`.

```
data/features/
├── sample_0001.npz
├── sample_0002.npz
├── sample_0003.npz
└── ...
```

Mỗi file `.npz` chứa:

```python
np.savez_compressed(
    output_path,
    mel=mel_features,
    temporal=temporal_features,
    global_feat=global_features,
    label=label,
)
```

Cần sử dụng ID duy nhất cho mỗi file để tránh trùng tên giữa các thư mục giới tính, vùng miền và cảm xúc.

## **2. Xây dựng Dataset**

```python
class SpeechEmotionDataset(Dataset):
    def __init__(self, metadata, scalers=None, augment=False):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass
```

Mỗi mẫu được trả về theo cấu trúc (đã chuẩn hóa trước khi pad, áp dụng SpecAugment trên `mel` nếu `augment=True`):

```python
sample = {
    "mel": mel_tensor,
    "temporal": temporal_tensor,
    "global_feat": global_tensor,
    "length": length,
    "label": label,
}
```

## **3. Xây dựng Collate Function**

```python
def collate_fn(batch):
    pass
```

Nhiệm vụ:

- Tìm file có số khung lớn nhất trong batch.
- Padding các file ngắn hơn bằng `0.0` (sau khi đã chuẩn hóa).
- Tạo `mask` Boolean (`(B, T_max)`) để phân biệt khung thật (`True`) và padding (`False`).
- Lưu độ dài thực tế từng chuỗi (`lengths`).
- Ghép các đặc trưng và nhãn thành batch.

## **4. Xây dựng DataLoader**

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    collate_fn=collate_fn,
)
val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    collate_fn=collate_fn,
)
```

Cần kiểm tra mask và kích thước chuỗi trước khi đưa vào mạng.

# **IX. Xây dựng mô hình Hybrid hoàn chỉnh**

**File code:** `models/hybrid_model.py`

Đây là khung code để kết nối các module sau khi bạn đã xây dựng từng nhánh.

```python
import torch
import torch.nn as nn


class HybridSER(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        # Nhánh 1: CNN + BiLSTM + Attention
        self.branch1 = SpectralBranch()
        # Nhánh 2: BiLSTM + MLP
        self.branch2 = AcousticBranch()
        # Chuẩn hóa từng nhánh trước khi ghép
        self.norm_branch1 = nn.LayerNorm(128)
        self.norm_branch2 = nn.LayerNorm(160)
        # Bộ phân loại chung
        self.classifier = nn.Sequential(
            nn.Linear(288, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, mel, temporal, global_feat, lengths, mask):
        z1 = self.norm_branch1(self.branch1(mel, lengths, mask))
        z2 = self.norm_branch2(self.branch2(temporal, global_feat, lengths, mask))
        fusion = torch.cat([z1, z2], dim=1)
        logits = self.classifier(fusion)
        return logits
```

`SpectralBranch` và `AcousticBranch` là hai class cần xây dựng từ các module đã thiết kế ở trên. Đây là code khung định hướng triển khai, chưa phải source code hoàn chỉnh có thể chạy độc lập.

# **X. Module huấn luyện mô hình**

**File code:** `train.py`

## **1. Cấu hình huấn luyện**

| Hyperparameter    | Giá trị đề xuất |
| ----------------- | -------------------- |
| Batch size        | 16                   |
| Epochs            | 50                   |
| Optimizer         | AdamW                |
| Learning Rate     | 0.0001               |
| Weight Decay      | 0.0001               |
| Loss Function     | CrossEntropyLoss     |
| Dropout           | 0.3                  |
| Early Stopping    | Patience = 10        |
| Scheduler         | ReduceLROnPlateau    |
| Gradient Clipping | 1.0                  |
| Random Seed       | 42                   |
| Model Selection   | Validation Macro-F1  |

## **2. Quy trình Training**

**Khởi tạo mô hình**

**Đọc Batch dữ liệu**

Mel · Temporal Features · Global Features · Label

**Forward Propagation**

**Tính CrossEntropyLoss**

**Backward + Optimizer Step**

**Validation**

Accuracy · Macro-F1 · Loss

**Tiếp tục Epoch**

Nếu chưa dừng sớm

**Lưu Best Model**

Khi Macro-F1 cải thiện

## **3. Các hàm cần xây dựng**

```python
def train_one_epoch(model, loader, optimizer, criterion, device):
    pass

def validate(model, loader, criterion, device):
    pass

def save_checkpoint(model, optimizer, epoch, path):
    pass

def train_model():
    pass
```

## **4. Kết quả cần lưu**

```
checkpoints/
├── best_model.pth
├── temporal_scaler.pkl
├── global_scaler.pkl
└── mel_scaler.pkl

results/
├── training_history.csv
├── loss_curve.png
├── accuracy_curve.png
└── f1_curve.png
```

Ngoài trọng số mô hình, cần lưu cấu hình trích xuất đặc trưng và thứ tự các cột đầu vào để khi dự đoán file mới có thể tái tạo đúng quy trình.

# **XI. Module đánh giá và thực nghiệm**

**File code:** `evaluate.py`

## **1. Các chỉ số đánh giá**

| Chỉ số         | Mục đích                                      |
| ---------------- | ------------------------------------------------ |
| Accuracy         | Tỷ lệ dự đoán đúng                        |
| Precision        | Độ chính xác của dự đoán theo từng lớp |
| Recall           | Khả năng nhận diện đúng từng lớp         |
| Macro-F1         | Đánh giá cân bằng giữa bốn cảm xúc      |
| UAR              | Trung bình Recall của các cảm xúc           |
| Confusion Matrix | Xác định những cảm xúc bị nhầm lẫn      |

## **2. Thiết kế thực nghiệm so sánh**

Đây là phần rất quan trọng để chứng minh lý do sử dụng kiến trúc hai nhánh.

| Mô hình         | Nhánh 1                       | Nhánh 2               | Mục đích                              |
| ----------------- | ------------------------------ | ---------------------- | ---------------------------------------- |
| Model 1           | CNN                            | Không                 | Baseline phổ âm                        |
| Model 2           | CNN-BiLSTM                     | Không                 | Đánh giá thông tin thời gian        |
| Model 3           | CNN-BiLSTM-Attention           | Không                 | Đánh giá Attention                    |
| Model 4           | Không                         | BiLSTM + MLP           | Đánh giá riêng đặc trưng âm học |
| Model 5           | CNN-BiLSTM-Attention           | MLP                    | Đánh giá đặc trưng tổng hợp      |
| Model 6           | CNN-BiLSTM-Attention           | BiLSTM                 | Đánh giá đặc trưng theo thời gian |
| **Model 7** | **CNN-BiLSTM-Attention** | **BiLSTM + MLP** | **Mô hình đề xuất**           |

Ở Model 5, MLP nên nhận cả thống kê Mean/Std của các đặc trưng theo khung và đặc trưng toàn câu. Như vậy việc so sánh MLP với BiLSTM + MLP sẽ công bằng hơn, vì cả hai cùng tiếp cận các nhóm thông tin âm học tương tự.

Giữ nguyên tập dữ liệu, quy trình chia tập và điều kiện huấn luyện giữa các mô hình. Nếu có thể, chạy ba random seed và báo cáo trung bình, độ lệch chuẩn.

## **3. Bảng kết quả cần hoàn thành**

| Mô hình                       | Accuracy | Precision (Macro) | Recall (Macro) | Macro-F1 |
| ------------------------------- | -------- | ----------------- | -------------- | -------- |
| CNN                             | —       | —                | —             | —       |
| CNN-BiLSTM                      | —       | —                | —             | —       |
| CNN-BiLSTM-Attention            | —       | —                | —             | —       |
| BiLSTM + MLP                    | —       | —                | —             | —       |
| Hybrid (MLP)                    | —       | —                | —             | —       |
| Hybrid (BiLSTM)                 | —       | —                | —             | —       |
| **Hybrid (BiLSTM + MLP)** | —       | —                | —             | —       |

## **4. Phân tích đặc trưng (Ablation Study)**

| Thí nghiệm | Đặc trưng bị loại bỏ   | Mục đích                            |
| ------------ | ---------------------------- | -------------------------------------- |
| Full Model   | Không                       | Mốc so sánh                          |
| Experiment A | Pitch                        | Đánh giá vai trò cao độ          |
| Experiment B | RMS                          | Đánh giá vai trò năng lượng     |
| Experiment C | Centroid, Rolloff, Flux, ZCR | Đánh giá vai trò đặc trưng phổ |
| Experiment D | Jitter, Shimmer, HNR         | Đánh giá chất lượng giọng       |
| Experiment E | F1, F2, F3                   | Đánh giá vai trò cấu âm          |
| Experiment F | Pause Ratio                  | Đánh giá vai trò nhịp điệu      |

Mỗi cấu hình cần huấn luyện lại sau khi loại bỏ nhóm đặc trưng tương ứng. Nếu chỉ xóa đặc trưng lúc dự đoán thì đó là kiểm tra độ nhạy, không hoàn toàn tương đương ablation study.

## **5. Phân tích riêng cho tiếng Việt**

Dataset của bạn có thông tin giới tính và vùng miền nên tận dụng để đánh giá mô hình.

| Thí nghiệm          | Mục đích                                                          |
| --------------------- | -------------------------------------------------------------------- |
| Male vs Female        | Kiểm tra ảnh hưởng khác biệt cao độ và chất giọng         |
| Bắc vs Trung vs Nam  | Kiểm tra ảnh hưởng đặc trưng vùng miền                      |
| Original vs Augmented | Kiểm tra độ bền vững với biến đổi tín hiệu                |
| Angry vs Happy        | Phân tích nhầm lẫn giữa các cảm xúc có mức kích hoạt cao |
| Sad vs Neutral        | Phân tích nhầm lẫn giữa những cảm xúc có biểu hiện nhẹ   |

Nên báo cáo kết quả trên file gốc làm kết quả chính, sau đó đánh giá riêng trên file augmentation. Giới tính và vùng miền được dùng để phân tích hiệu suất, không nhất thiết đưa vào làm đặc trưng dự đoán.

# **XII. Module dự đoán file âm thanh mới**

**File code:** `predict.py`

Quy trình:

```
File WAV mới
     ↓
Tiền xử lý âm thanh
     ↓
Trích xuất Log-Mel
     +
Trích xuất Temporal Features
     +
Trích xuất Global Features
     ↓
Load các Scaler đã lưu
     ↓
Chuẩn hóa đặc trưng
     ↓
Load best_model.pth
     ↓
Hybrid SER
     ↓
Softmax
     ↓
Cảm xúc dự đoán
```

Các hàm cần xây dựng:

```python
def load_model(model_path, device):
    pass

def prepare_input(file_path, scalers):
    pass

def predict_emotion(file_path):
    pass
```

# **XIII. Module xây dựng giao diện**

**File code:** `app.py`

Sử dụng Streamlit để xây dựng giao diện đơn giản.

## **Nhận diện cảm xúc giọng nói tiếng Việt**

Vietnamese Speech Emotion Recognition

**Tải lên file âm thanh**

Định dạng WAV

Tín hiệu âm thanh

Phân tích cảm xúc

Kết quả nhận diện (minh họa)

# **Happy – Vui vẻ**

Angry

7%

Happy

87%

Sad

2%

Neutral

4%

**Đặc trưng âm học**

Pitch trung bình

## **245 Hz**

RMS

## **0.12**

Jitter

## **1.2%**

HNR

## **19.5 dB**

Bản phác thảo giao diện với dữ liệu minh họa, chưa kết nối mô hình thực tế.

Giao diện nên hiển thị được cả kết quả dự đoán và các biểu đồ Waveform, Mel-spectrogram, Pitch contour, RMS để thể hiện tính chất của đề tài xử lý tiếng nói.

# **XIV. Thứ tự triển khai code thực tế**

Bạn **không nên code toàn bộ kiến trúc ngay từ đầu**. Hãy thực hiện từng giai đoạn, kiểm tra đầu ra của module trước rồi mới chuyển sang module tiếp theo.

## **Checklist triển khai dự án**

0/32 công việc hoàn thành

# **0%**

**Giai đoạn 1 – Dữ liệu**

0/5

Gom 10.800 file (`train` + `test`) và kiểm tra định dạng WAV (kể cả IEEE Float 32-bit)

Tạo `metadata.csv` và chia lại `train / val / test` theo `source_id` (chống leakage 568 khóa trùng)

Thống kê dữ liệu và khảo sát ngoại lệ thời lượng (`> 6–8s`, tối đa `24,7s`)

Kiểm tra phân bố `orig` vs `aug_` (kể cả `noise_15db` và `gain_±3db`)

Xây dựng tiền xử lý tín hiệu (`soundfile`, `MAX_DURATION`)

**Giai đoạn 2 – Trích xuất đặc trưng**

0/7

Trích xuất Log-Mel-spectrogram

Trích xuất Pitch, RMS, ZCR

Trích xuất Centroid, Rolloff, Flux

Trích xuất Formant F1, F2, F3

Trích xuất Jitter, Shimmer, HNR, Pause Ratio

Chuẩn hóa và lưu đặc trưng

Trực quan hóa đặc trưng theo cảm xúc

**Giai đoạn 3 – Nhánh 1**

0/5

Xây dựng CNN

Xây dựng BiLSTM

Xây dựng Attention

Ghép thành SpectralBranch

Huấn luyện và kiểm tra riêng Nhánh 1

**Giai đoạn 4 – Nhánh 2**

0/4

Xây dựng Temporal BiLSTM

Xây dựng Global MLP

Ghép thành AcousticBranch

Huấn luyện và kiểm tra riêng Nhánh 2

**Giai đoạn 5 – Hybrid Model**

0/5

Xây dựng Dataset và DataLoader dùng chung

Feature Fusion

Fully Connected Classifier

Huấn luyện mô hình hai nhánh

Lưu checkpoint tốt nhất

**Giai đoạn 6 – Thực nghiệm và sản phẩm**

0/6

So sánh các mô hình

Thực hiện Ablation Study

Phân tích lỗi theo vùng miền và giới tính

Xây dựng predict.py

Xây dựng giao diện Streamlit

Hoàn thiện báo cáo

&#x20;Sao chép checklist

## **XV. Kế hoạch thời gian dự kiến**

Tiến độ dự kiến trong 6 tuần, có thể điều chỉnh theo thời hạn nộp bài.

# **XVI. Chốt cấu hình mô hình chính thức**

| Thành phần                        | Phương pháp lựa chọn             |
| ----------------------------------- | ------------------------------------- |
| Ngôn ngữ lập trình              | Python                                |
| Framework                           | PyTorch                               |
| Đầu vào                          | WAV, 16 kHz, Mono                     |
| Frame Length                        | 25 ms                                 |
| Hop Length                          | 10 ms                                 |
| Nhánh 1 – Đặc trưng            | Log-Mel-spectrogram 80 bins           |
| Nhánh 1 – Mô hình               | CNN + BiLSTM + Attention              |
| Nhánh 1 – Đầu ra                | 128 chiều                            |
| Nhánh 2 – Đặc trưng thời gian | 9 đặc trưng + 4 chỉ báo hợp lệ |
| Nhánh 2 – Đặc trưng tổng hợp | Vector 12 chiều                      |
| Nhánh 2 – Mô hình               | BiLSTM + MLP                          |
| Nhánh 2 – Đầu ra                | 160 chiều                            |
| Feature Fusion                      | Concatenate                           |
| Fusion Output                       | 288 chiều                            |
| Classification                      | Fully Connected                       |
| Loss Function                       | CrossEntropyLoss                      |
| Số lớp                            | 4                                     |
| Giao diện                          | Streamlit                             |

**Theo mình, việc đầu tiên bạn cần code là Module 1, Module 2 và Module 7.** Đặc biệt, nên dành thời gian phân tích trực quan Pitch, RMS, Jitter, Shimmer, HNR và Formant của từng cảm xúc trên dữ liệu thực tế trước khi huấn luyện Deep Learning.

Nếu các đặc trưng trích xuất không chính xác hoặc không chứa thông tin hữu ích thì dù kiến trúc mạng phức tạp, kết quả cũng chưa chắc tốt.

Toàn bộ kế hoạch trên là thiết kế triển khai đề xuất đã được cập nhật theo cấu trúc dữ liệu thực tế trên `d:\data_audio` (10.800 file WAV ở cả `train` và `test`) và khắc phục các lỗ hổng kỹ thuật quan trọng (Group Split chống rò rỉ 568 khóa nguồn, đọc file IEEE Float bằng `soundfile`, xử lý ngoại lệ thời lượng tới 24,7s, căn chỉnh mốc thời gian Praat–Librosa, lọc giá trị `-200 dB` của HNR, chuẩn hóa trước khi pad, mask đầu ra CNN, SpecAugment và per-branch `LayerNorm`). Vấn đề còn tạm hoãn ở phiên bản đầu tiên là `Speech Rate` do chưa có transcript để tính đáng tin cậy.
