# Báo cáo kiểm thử suy luận (Inference) – 400 video YouTube

- **Batch ID:** `20261212T153154Z`
- **Model URI:** `models:/m-c62f1199f11d49ef86543acc8d05c751`
- **Model ID:** `m-c62f1199f11d49ef86543acc8d05c751`
- **Source Run ID:** `36a42a441d7a472d802a621414522ae5`
- **Thời điểm bắt đầu (UTC):** `2026-12-12T15:31:54.773368+00:00`
- **Thời điểm kết thúc (UTC):** `2026-12-12T15:32:02.489046+00:00`

## 1. Mục tiêu và phạm vi

Đợt kiểm thử sử dụng 400 video đầu vào thuộc bốn danh mục Comedy, Entertainment, Gaming và Music. Mỗi danh mục có 100 video. Hệ thống gọi Prediction API theo bốn batch, mỗi batch 100 video, sử dụng Final Random Forest đã đăng ký trong MLflow.

## 2. Kết quả thực thi

| Chỉ tiêu | Kết quả |
|---|---:|
| Video đầu vào | 400 |
| Dự đoán thành công | 400 |
| Dự đoán thất bại | 0 |
| Lịch sử lưu thành công vào MinIO theo CSV | 400 |
| Dự đoán thành công nhưng chưa lưu lịch sử | 0 |
| Tổng thời gian thực thi batch (giây) | 7.716 |
| Thời gian trung bình suy ra trên mỗi dự đoán (ms) | 19.29

## 3. Phân bố nhãn dự đoán

| Nhãn | Số video | Tỷ lệ trên số dự đoán thành công |
|---|---:|---:|
| Low | 138 | 34.50% |
| Medium | 131 | 32.75% |
| High | 131 | 32.75% |

![Phân bố nhãn dự đoán](figures/prediction_distribution.png)

## 4. Kết quả theo danh mục

| Danh mục | Đầu vào | Thành công | Thất bại | Lưu MinIO | Low | Medium | High | Confidence TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Comedy | 100 | 100 | 0 | 100 | 41 | 25 | 34 | 0.5415 |
| Entertainment | 100 | 100 | 0 | 100 | 35 | 35 | 30 | 0.4656 |
| Gaming | 100 | 100 | 0 | 100 | 3 | 40 | 57 | 0.4931 |
| Music | 100 | 100 | 0 | 100 | 59 | 31 | 10 | 0.4772 |

![Phân bố dự đoán theo danh mục](figures/prediction_by_category.png)

![Confidence trung bình theo danh mục](figures/confidence_by_category.png)

## 5. Confidence

- **Trung bình:** 0.494334
- **Trung vị:** 0.444112
- **Nhỏ nhất:** 0.334931
- **Lớn nhất:** 0.993312

![Phân bố confidence](figures/confidence_distribution.png)

## 6. Kiểm tra tính nhất quán

- Số video ID duy nhất: 400.
- Số video ID trùng: 0.
- Số dòng có tổng xác suất ba lớp không xấp xỉ 1: 0.
- Model ID khớp model dự kiến: Có.
- Source Run ID khớp Final Model: Có.
- Kết quả kiểm tra tổng thể: **ĐẠT**.

## 7. Giới hạn diễn giải

Bộ dữ liệu đầu vào không có nhãn tương tác thực tế (ground truth) tại thời điểm kiểm thử. Vì vậy, đợt inference này không cung cấp cơ sở để tính Accuracy, Precision, Recall, F1-score hoặc kết luận độ chính xác trên 400 video. Các tỷ lệ Low/Medium/High mô tả đầu ra của mô hình trên chính bộ dữ liệu này. Confidence là xác suất mà mô hình gán cho lớp được dự đoán, không phải xác suất bảo đảm hiệu suất tương tác tương lai.

## 8. Dữ liệu và khả năng truy xuất

- **CSV chi tiết:** `predictions_400.csv`.
- **JSON tổng hợp:** `prediction_summary.json`.
- **Thông tin thực thi batch:** `batch_execution.json`.
- **MinIO bucket:** `youtube-lakehouse`.
- **Prefix lịch sử:** `bronze/prediction_requests/`.
- **Số lịch sử được ghi nhận trong CSV:** 400/400.

Lưu ý: số bản ghi trong CSV xác nhận API trả `history.saved=true`; kiểm tra MinIO độc lập là bằng chứng bổ sung ở cấp bucket/prefix. Không nên suy ra kiểm tra độc lập theo từng object từ số lượng tổng nếu chưa đối chiếu các object key cụ thể.

---
Báo cáo được tạo lại từ kết quả đã lưu. Script tạo báo cáo chỉ đọc CSV/JSON hiện có, không gọi Prediction API và không tạo thêm lịch sử dự đoán.
