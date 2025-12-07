
# TÀI LIỆU KỸ THUẬT: CẬP NHẬT VÀ TỐI ƯU HÓA MÃ NGUỒN DOLOS PROJECT

**Ngày cập nhật:** 07/12/2025
**Môi trường triển khai:** Google Colab (T4 GPU), Python 3.10+, PyTorch 2.x

-----

## 1\. Tổng quan vấn đề (Problem Statement)

Mã nguồn gốc (Original Repository) của dự án DOLOS gặp nhiều vấn đề nghiêm trọng khi triển khai trên môi trường hiện đại (Google Colab 2025), bao gồm:

1.  **Lỗi tương thích thư viện:** Code cũ không chạy được với các phiên bản mới của `torchaudio`, `torchvision`, và `scikit-learn`.
2.  **Đường dẫn cứng (Hard-coded Paths):** Đường dẫn dữ liệu bị gán cố định vào máy cá nhân của tác giả cũ (`/home/xiaobao/...`).
3.  **Lỗi kiến trúc mô hình:** Sự thay đổi trong output của các mô hình Pre-trained (Wav2Vec2) gây lỗi trong quá trình forward pass.
4.  **Vấn đề bộ nhớ (OOM):** Cấu hình gốc (Batch size 16) gây tràn bộ nhớ (Out of Memory) trên GPU T4 (15GB VRAM).

-----

## 2\. Chi tiết các thay đổi (Changelog & Fixes)

Dưới đây là danh sách các file đã được sửa đổi và lý do kỹ thuật:

### A. Tầng dữ liệu (Data Layer) - `dataloader/audio_visual_dataset.py`

| Vấn đề | Giải pháp kỹ thuật |
| :--- | :--- |
| **Lỗi Backend Audio:** `torchaudio` trên Colab thiếu thư viện `torchcodec` mặc định, gây lỗi khi load file wav. | **Fix:** Thêm đoạn code ép buộc sử dụng backend `soundfile` (`torchaudio.set_audio_backend('soundfile')`) để đảm bảo tính ổn định trên mọi hệ điều hành. |
| **Lỗi Xử lý Nhãn (Labels):** Code cũ chỉ chấp nhận nhãn string chính xác tuyệt đối, gây lỗi `Exception: undefined label` nếu file CSV có khoảng trắng hoặc viết hoa (ví dụ: "Truth " hay "Lie"). | **Fix:** Viết lại logic parse label. Sử dụng `.strip().lower()` để chuẩn hóa chuỗi đầu vào. Chấp nhận đa dạng các biến thể nhãn: `['truth', '0', 't']` và `['deception', 'lie', '1', 'f']`. |

### B. Kiến trúc Mô hình (Model Architecture) - `models/`

| File | Vấn đề | Giải pháp kỹ thuật |
| :--- | :--- | :--- |
| **`adapter.py`** | **Lỗi Tuple Output:** Mô hình `Wav2Vec2` phiên bản mới trả về một `tuple` (gồm tensor và thông tin phụ) thay vì chỉ `tensor`. Khi đưa vào lớp `Dropout` tiếp theo, code bị crash (`TypeError`). | **Fix:** Thêm logic kiểm tra kiểu dữ liệu trong hàm `forward`. Nếu đầu ra là tuple, chỉ trích xuất phần tử đầu tiên (`x = x[0]`) trước khi xử lý tiếp. |

### C. Quy trình Huấn luyện (Training Pipeline) - `scripts/train_test.py`

| Vấn đề | Giải pháp kỹ thuật |
| :--- | :--- |
| **Lỗi tham số dòng lệnh (`argparse`):** Code không thể đọc tham số `--protocols` dưới dạng chuỗi danh sách (ví dụ: `"[['train.csv', 'test.csv']]"`) từ Bash script. | **Fix:** Import thư viện `ast`. Sử dụng `ast.literal_eval()` để chuyển đổi an toàn chuỗi string đầu vào thành đối tượng List Python. |
| **Lỗi Báo cáo (`classification_report`):** Khi tập test quá nhỏ hoặc mô hình dự đoán lệch hẳn về 1 lớp, hàm report của Scikit-learn bị crash do số lượng class không khớp. | **Fix:** Thêm tham số `labels=[0, 1]` vào hàm `classification_report` để ép buộc báo cáo luôn hiển thị đầy đủ 2 lớp Truth/Deception. |
| **Lỗi Biến (Scope Error):** Biến `loss_multi` chưa được khởi tạo trong trường hợp training đơn lẻ, gây lỗi `NameError`. | **Fix:** Khởi tạo tường minh `loss_multi = None` trước vòng lặp training. |

### D. Script Thực thi (Execution Script) - `scripts/train_fusion.sh`

  * **Dynamic Paths:** Loại bỏ toàn bộ đường dẫn cứng. Thay thế bằng biến đường dẫn trỏ tới thư mục hiện hành `/content/DOLOS_Dataset`.
  * **Tối ưu VRAM:** Giảm **Batch Size từ 16 xuống 4** (hoặc 6/8 tùy chỉnh) để khắc phục lỗi `CUDA out of memory` trên GPU T4 miễn phí của Colab.

-----

## 3\. Quy trình Xử lý Dữ liệu (Data Pipeline Strategy)

Để chạy được trên Colab với dữ liệu lưu trên Google Drive, team đã xây dựng một quy trình tự động hóa (Automated Setup Script):

1.  **Xử lý đa nguồn:** Script tự động tìm và giải nén 3 file zip riêng biệt (`audio_files.zip`, `face_frames.zip`, `DOLOS_Dataset.zip`) thay vì yêu cầu người dùng gộp tay.
2.  **Chống lồng thư mục (Anti-nesting):** Tự động phát hiện nếu dữ liệu bị giải nén lồng cấp (ví dụ: `audio_files/audio_files/...`) và di chuyển chúng ra thư mục gốc chuẩn.
3.  **Đồng bộ hóa (Data Syncing):** Tự động quét file Protocol CSV. Nếu phát hiện dòng dữ liệu nào trong CSV mà không có file âm thanh/hình ảnh tương ứng trên ổ cứng, script sẽ **tự động loại bỏ dòng đó**. Điều này ngăn chặn lỗi `RuntimeError: Failed to create AudioDecoder` giữa chừng khi train.

-----

## 4\. Hướng dẫn Triển khai cho Team (Quick Start)

Nhờ các sửa đổi trên, quy trình chạy dự án giờ đây chỉ còn 3 bước đơn giản:

**Bước 1:** Clone Repository đã sửa lỗi

```bash
git clone https://github.com/sangvominh/Audio-Visual-Deception-Detection-DOLOS-Dataset-and-Parameter-Efficient-Crossmodal-Learning.git
```

**Bước 2:** Cài đặt thư viện phụ thuộc

```bash
pip install soundfile torchcodec
```

**Bước 3:** Chạy Training

```bash
cd Audio-Visual-Deception-Detection-DOLOS-Dataset-and-Parameter-Efficient-Crossmodal-Learning/scripts
bash train_fusion.sh
```

*(Lưu ý: Dữ liệu cần được chuẩn bị tại `/content/DOLOS_Dataset` theo đúng cấu trúc trước khi chạy lệnh trên).*