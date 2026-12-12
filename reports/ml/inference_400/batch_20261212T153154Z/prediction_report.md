# Báo cáo kiểm thử Inference – 400 video YouTube

- Batch ID: `20261212T153154Z`
- Thời điểm bắt đầu (UTC): `2026-12-12T15:31:54.773368+00:00`
- Thời điểm kết thúc (UTC): `2026-12-12T15:32:02.489046+00:00`
- Model URI: `models:/m-c62f1199f11d49ef86543acc8d05c751`
- Expected source Run ID: `36a42a441d7a472d802a621414522ae5`

## Tổng quan

| Chỉ tiêu | Kết quả |
|---|---:|
| Video đầu vào | 400 |
| Dự đoán thành công | 400 |
| Dự đoán thất bại | 0 |
| Lịch sử lưu thành công vào MinIO | 400 |
| Dự đoán thành công nhưng chưa lưu lịch sử | 0 |
| Tổng thời gian xử lý (giây) | 7.716 |

## Phân bố nhãn dự đoán

| Nhãn | Số video | Tỷ lệ trên số dự đoán thành công |
|---|---:|---:|
| Low | 138 | 34.5% |
| Medium | 131 | 32.75% |
| High | 131 | 32.75% |

## Kết quả theo danh mục

| Danh mục | Đầu vào | Thành công | Thất bại | Đã lưu MinIO | Low | Medium | High | Confidence TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Comedy | 100 | 100 | 0 | 100 | 41 | 25 | 34 | 0.5415 |
| Entertainment | 100 | 100 | 0 | 100 | 35 | 35 | 30 | 0.4656 |
| Gaming | 100 | 100 | 0 | 100 | 3 | 40 | 57 | 0.4931 |
| Music | 100 | 100 | 0 | 100 | 59 | 31 | 10 | 0.4772 |

## Confidence

- Mean: 0.494334
- Median: 0.444112
- Min: 0.334931
- Max: 0.993312

## Diễn giải và giới hạn

This is an inference test on 400 input videos. The input files do not contain ground-truth engagement labels, so accuracy, precision, recall and F1 cannot be calculated from this test. Confidence is the model's predicted-class probability, not a guarantee of future video performance.

Đây là thống kê đầu ra của model trên bộ video đầu vào, không phải đánh giá độ chính xác trên tập test có nhãn. Không diễn giải tỷ lệ Low/Medium/High hoặc confidence thành xác suất video sẽ đạt hiệu suất tương tác thực tế.

## Batch execution

| Batch | File | Số dòng | HTTP | API succeeded | API failed | API saved | Thời gian (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | youtube_prediction_Comedy.csv | 100 | 200 | 100 | 0 | 100 | 2.719 |
| 2 | youtube_prediction_Entertainment.csv | 100 | 200 | 100 | 0 | 100 | 1.994 |
| 3 | youtube_prediction_Gaming.csv | 100 | 200 | 100 | 0 | 100 | 1.897 |
| 4 | youtube_prediction_Music.csv | 100 | 200 | 100 | 0 | 100 | 1.017 |
