# YouTube Data Lakehouse

Dự án xây dựng hệ thống Lakehouse phục vụ phân tích đặc trưng và đánh giá mức độ tương tác của video giải trí trên YouTube tại Việt Nam.

## 1. Mục tiêu

- Thu thập và xử lý dữ liệu YouTube từ các file CSV.
- Xây dựng kiến trúc Medallion gồm Bronze, Silver và Gold.
- Chuẩn hóa dữ liệu và xây dựng Star Schema.
- Huấn luyện mô hình Machine Learning đánh giá mức độ tương tác.
- Cung cấp Prediction API và phân tích lịch sử dự đoán.
- Trực quan hóa dữ liệu bằng Metabase.

## 2. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Data Processing | Apache Spark |
| Lakehouse | Delta Lake |
| Object Storage | MinIO |
| Orchestration | Apache Airflow |
| Metadata | Hive Metastore |
| SQL Engine | Trino |
| Visualization | Metabase |
| Database | PostgreSQL |
| Machine Learning | Random Forest |
| Experiment Tracking | MLflow |
| API | Python Prediction API |
| Containerization | Docker Compose |

## 3. Kiến trúc hệ thống

YouTube CSV → Apache Spark → Bronze → Silver → Gold.

Từ Gold Layer, dữ liệu được khai thác theo các nhánh:
- Trino kết nối Metabase để truy vấn và trực quan hóa.
- Random Forest thực hiện Machine Learning, MLflow theo dõi thí nghiệm.
- Prediction API cung cấp chức năng dự đoán.
- Lịch sử dự đoán được xử lý qua pipeline riêng.

MinIO lưu trữ dữ liệu Delta Lake. Airflow điều phối các pipeline.

## 4. Các tầng dữ liệu

### Bronze Layer
Nạp dữ liệu CSV gốc vào MinIO.

### Silver Layer
Làm sạch, chuẩn hóa kiểu dữ liệu, xử lý timestamp và kiểm tra chất lượng.

Các bảng chính:
- silver_youtube_videos
- silver_channels
- silver_categories

### Gold Layer
Xây dựng Star Schema gồm:
- dim_video
- dim_channel
- dim_category
- fact_video_daily

## 5. Machine Learning

Sử dụng Random Forest để phân loại mức độ tương tác video dựa trên các đặc trưng nội dung và metadata.

MLflow theo dõi quá trình huấn luyện và kết quả thực nghiệm.

Prediction API cung cấp chức năng dự đoán. Lịch sử dự đoán được xử lý bởi pipeline riêng.

## 6. Airflow DAGs

### youtube_lakehouse_pipeline
- pause_heavy_services
- bronze_csv_ingestion
- silver_csv_processing
- gold_star_schema
- restore_heavy_services
- train_random_forest_model

### youtube_prediction_history_pipeline
- ensure_main_pipeline_idle
- pause_prediction_services
- build_prediction_silver
- build_prediction_gold
- restore_prediction_services

## 7. Docker Compose Services

- minio
- minio-init
- postgres
- mlflow
- prediction-api
- hive-metastore
- trino
- airflow-init
- airflow-scheduler
- airflow-webserver
- metabase

## 8. Cấu trúc thư mục

- airflow/dags: các DAG điều phối.
- config/hive: cấu hình Hive Metastore.
- config/spark: cấu hình Spark.
- config/trino: cấu hình Trino.
- data/raw: dữ liệu YouTube gốc.
- docker: Dockerfile cho Airflow và Spark.
- ingestion_tool: công cụ thu thập dữ liệu.
- scripts/init: script khởi tạo hệ thống.
- src/api: Prediction API.
- src/ingestion/batch: Batch ingestion.
- src/lakehouse: xử lý Silver và Gold.
- src/ml: huấn luyện mô hình.

## 9. Cấu hình và khởi chạy

Tạo file môi trường từ mẫu: cp .env.example .env.

Cập nhật thông tin kết nối và mật khẩu trong .env.

Kiểm tra cấu hình:
docker compose -f docker-compose.yml -f compose.prediction.yml config --quiet

Khởi chạy:
docker compose -f docker-compose.yml -f compose.prediction.yml up -d

Kiểm tra dịch vụ:
docker compose -f docker-compose.yml -f compose.prediction.yml ps

## 10. Vận hành

Sử dụng giao diện Airflow để kiểm tra và kích hoạt:
- youtube_lakehouse_pipeline
- youtube_prediction_history_pipeline

Sử dụng Trino để truy vấn dữ liệu và Metabase để xây dựng dashboard.

## 11. Bảo mật

- Không commit file .env, mật khẩu hoặc thông tin xác thực.
- Không đưa log, checkpoint, cache và backup runtime lên GitHub.
- Không đưa dữ liệu kiểm thử không cần thiết lên repository.
- Kiểm tra .gitignore trước khi commit.

## 12. Trạng thái dự án

Dự án tích hợp Batch Data Pipeline, Bronze/Silver/Gold, Machine Learning, MLflow, Prediction API, xử lý lịch sử dự đoán, Trino và Metabase.
