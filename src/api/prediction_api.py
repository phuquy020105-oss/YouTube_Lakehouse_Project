
import os
import json
import uuid
import time
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import boto3
import mlflow
import mlflow.sklearn
import pandas as pd

from preprocessing import CLASS_NAMES, RAW_FEATURES, prepare_inference_features

from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ValidationError, field_validator


# ============================================================
# 1. CONFIGURATION
# ============================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000"
)

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/m-c62f1199f11d49ef86543acc8d05c751"
)

MINIO_ENDPOINT = os.getenv(
    "MLFLOW_S3_ENDPOINT_URL",
    "http://minio:9000"
)

MINIO_BUCKET = os.getenv("MINIO_BUCKET")

MODEL_LOAD_ATTEMPTS = int(
    os.getenv("MODEL_LOAD_ATTEMPTS", "18")
)

MODEL_LOAD_RETRY_SECONDS = int(
    os.getenv("MODEL_LOAD_RETRY_SECONDS", "10")
)

# Input schema is sourced from the same preprocessing module used in training.
MODEL_INPUT_COLUMNS = list(RAW_FEATURES)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("youtube-prediction-api")


# ============================================================
# 2. LOAD MODEL FROM MLFLOW
# ============================================================

def load_model_from_mlflow():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    last_error = None

    for attempt in range(1, MODEL_LOAD_ATTEMPTS + 1):

        try:

            logger.info(
                "Connecting to MLflow: %s",
                MLFLOW_TRACKING_URI
            )

            logger.info(
                "Loading model: %s",
                MODEL_URI
            )

            model_info = mlflow.models.get_model_info(
                MODEL_URI
            )

            model = mlflow.sklearn.load_model(
                MODEL_URI
            )

            if not hasattr(model, "predict_proba"):
                raise RuntimeError(
                    "Loaded model does not support predict_proba."
                )

            model_features = getattr(model, "feature_names_in_", None)
            if model_features is not None and list(model_features) != MODEL_INPUT_COLUMNS:
                raise RuntimeError(
                    "Loaded model input schema does not match the API preprocessing schema. "
                    f"Model expects {list(model_features)}, API provides {MODEL_INPUT_COLUMNS}."
                )

            logger.info("Model loaded successfully.")
            logger.info("Model URI: %s", MODEL_URI)

            logger.info(
                "Source Run ID: %s",
                getattr(model_info, "run_id", None)
            )

            return model, model_info

        except Exception as error:

            last_error = error

            logger.exception(
                "Model loading attempt %s/%s failed.",
                attempt,
                MODEL_LOAD_ATTEMPTS
            )

            if attempt < MODEL_LOAD_ATTEMPTS:
                time.sleep(MODEL_LOAD_RETRY_SECONDS)

    raise RuntimeError(
        f"Cannot load model from MLflow: {last_error}"
    ) from last_error


# ============================================================
# 3. CREATE MINIO CLIENT
# ============================================================

def create_minio_client():

    if not MINIO_BUCKET:
        raise RuntimeError(
            "MINIO_BUCKET environment variable is missing."
        )

    client = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv(
            "AWS_DEFAULT_REGION",
            "us-east-1"
        ),
        config=Config(
            s3={
                "addressing_style": "path"
            },
            retries={
                "max_attempts": 3,
                "mode": "standard"
            }
        )
    )

    return client


# ============================================================
# 4. APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting YouTube Prediction API...")

    # Load trained model from MLflow.
    model, model_info = load_model_from_mlflow()

    app.state.model = model
    app.state.model_info = model_info

    # Initialize MinIO storage.
    app.state.s3_client = None
    app.state.history_storage_ready = False

    try:

        s3_client = create_minio_client()

        s3_client.head_bucket(
            Bucket=MINIO_BUCKET
        )

        app.state.s3_client = s3_client
        app.state.history_storage_ready = True

        logger.info(
            "MinIO connected. Bucket: %s",
            MINIO_BUCKET
        )

    except Exception:

        logger.exception(
            "MinIO is unavailable. "
            "Prediction can still work, but history will not be saved."
        )

    logger.info("Prediction API is ready.")

    yield

    logger.info("Stopping YouTube Prediction API.")


# ============================================================
# 5. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="YouTube Engagement Prediction API",
    description=(
        "Predict YouTube video engagement tiers "
        "using Random Forest and MLflow. "
        "Prediction history is stored in MinIO."
    ),
    version="1.4.0",
    lifespan=lifespan
)


# ============================================================
# 6. REQUEST VALIDATION
# ============================================================

class PredictionRequest(BaseModel):

    title: str = Field(
        ...,
        min_length=1,
        max_length=1000
    )

    channel_title: str = Field(
        ...,
        min_length=1,
        max_length=300
    )

    category_name: str = Field(
        ...,
        min_length=1,
        max_length=100
    )

    published_at: datetime

    # Optional: allows prediction history to be joined to the source video.
    video_id: str | None = Field(
        default=None,
        min_length=11,
        max_length=11
    )

    @field_validator("video_id", mode="before")
    @classmethod
    def validate_video_id(cls, value):

        if value is None:
            return None

        value = str(value).strip()

        if not value:
            return None

        valid_characters = all(
            character.isascii()
            and (character.isalnum() or character in "_-")
            for character in value
        )

        if len(value) != 11 or not valid_characters:
            raise ValueError("video_id must be a valid 11-character YouTube video ID.")

        return value

    @field_validator(
        "title",
        "channel_title",
        "category_name"
    )
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError(
                "Text fields cannot be empty."
            )

        return value

    @field_validator("published_at")
    @classmethod
    def validate_published_at(cls, value):

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "published_at must include a timezone."
            )

        return value.astimezone(timezone.utc)


class BatchPredictionRequest(BaseModel):

    videos: list[dict] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="A batch containing between 1 and 100 video records."
    )


# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

def build_features(request: PredictionRequest):
    """Generate the exact V2 input schema used by model training."""
    raw_video = pd.DataFrame([{
        "title": request.title,
        "channel_title": request.channel_title,
        "category_name": request.category_name,
        "published_at": request.published_at,
    }])
    return prepare_inference_features(raw_video).loc[:, MODEL_INPUT_COLUMNS]



# ============================================================
# 8. SAVE PREDICTION HISTORY TO MINIO
# ============================================================

def save_prediction_history(record: dict):

    s3_client = app.state.s3_client

    if s3_client is None:
        raise RuntimeError(
            "MinIO client is not initialized."
        )

    predicted_time = datetime.fromisoformat(
        record["predicted_at"]
    )

    # Partition prediction history by prediction date.
    object_key = (
        "bronze/prediction_requests/"
        f"year={predicted_time.year}/"
        f"month={predicted_time.month:02d}/"
        f"day={predicted_time.day:02d}/"
        f"{record['prediction_id']}.json"
    )

    body = json.dumps(
        record,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ).encode("utf-8")

    s3_client.put_object(
        Bucket=MINIO_BUCKET,
        Key=object_key,
        Body=body,
        ContentType="application/json",
        Metadata={
            "prediction-id": record["prediction_id"],
            "model-id": record["model_id"],
        }
    )

    logger.info(
        "Prediction history saved: s3://%s/%s",
        MINIO_BUCKET,
        object_key
    )

    return object_key


# ============================================================
# 9. WEB INTERFACE
# ============================================================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>YouTube Engagement Predictor</title>

<style>
* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: Arial, sans-serif;
    background: #f4f6fb;
    color: #172033;
    min-height: 100vh;
}

.navbar {
    background: #111827;
    color: white;
    padding: 18px 7%;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.brand {
    font-size: 19px;
    font-weight: 750;
}

.brand span {
    color: #60a5fa;
}

.nav-status {
    color: #bbf7d0;
    font-size: 12px;
}

.container {
    max-width: 1100px;
    margin: 42px auto;
    padding: 0 20px;
}

.hero {
    margin-bottom: 30px;
}

.hero-tag {
    display: inline-block;
    background: #dbeafe;
    color: #1d4ed8;
    padding: 7px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: bold;
    margin-bottom: 14px;
}

.hero h1 {
    font-size: clamp(27px, 4vw, 38px);
    margin-bottom: 12px;
}

.hero p {
    color: #64748b;
    line-height: 1.7;
}

.main-grid {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 22px;
    align-items: start;
}

.card {
    background: white;
    padding: 27px;
    border: 1px solid #e5eaf2;
    border-radius: 16px;
    box-shadow: 0 5px 24px rgba(0,0,0,.04);
}

.card h2 {
    font-size: 19px;
    margin-bottom: 9px;
}

.description {
    color: #64748b;
    font-size: 13px;
    line-height: 1.6;
    margin-bottom: 23px;
}

.form-group {
    margin-bottom: 18px;
}

label {
    display: block;
    font-size: 13px;
    font-weight: 650;
    margin-bottom: 8px;
}

input, select {
    width: 100%;
    padding: 12px;
    border: 1px solid #dbe2ec;
    border-radius: 9px;
    background: white;
    color: #172033;
    font-size: 14px;
    outline: none;
}

input:focus, select:focus {
    border-color: #3b82f6;
}

.hint {
    font-size: 11px;
    color: #94a3b8;
    margin-top: 6px;
}

button {
    width: 100%;
    padding: 14px;
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: bold;
    font-size: 14px;
    cursor: pointer;
}

button:hover {
    background: #1d4ed8;
}

button:disabled {
    opacity: .6;
    cursor: not-allowed;
}

.side-card {
    background: #111827;
    color: white;
}

.side-card .description {
    color: #9ca3af;
}

.step {
    display: flex;
    gap: 13px;
    margin-top: 22px;
}

.step-number {
    min-width: 30px;
    height: 30px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    background: #1e3a8a;
    color: #bfdbfe;
    font-weight: bold;
}

.step-content strong {
    display: block;
    font-size: 13px;
    margin-bottom: 5px;
}

.step-content p {
    color: #9ca3af;
    font-size: 12px;
    line-height: 1.6;
}

.model-box {
    background: #1f2937;
    padding: 14px;
    border-radius: 9px;
    margin-top: 26px;
    overflow-wrap: anywhere;
}

.model-box small {
    display: block;
    color: #9ca3af;
    margin-bottom: 7px;
}

.model-box strong {
    color: #bfdbfe;
    font-size: 12px;
}

.result-card {
    display: none;
    background: white;
    padding: 25px;
    border: 1px solid #e5eaf2;
    border-radius: 16px;
    margin-top: 23px;
}

.result-card.visible {
    display: block;
}

.prediction-label {
    display: inline-block;
    padding: 12px 25px;
    border-radius: 10px;
    font-size: 26px;
    font-weight: bold;
    margin: 15px 0;
}

.label-low {
    background: #fee2e2;
    color: #b91c1c;
}

.label-medium {
    background: #fef3c7;
    color: #92400e;
}

.label-high {
    background: #dcfce7;
    color: #166534;
}

.confidence {
    color: #64748b;
    font-size: 13px;
    margin-bottom: 25px;
}

.probability-row {
    margin: 15px 0;
}

.probability-header {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    margin-bottom: 8px;
}

.bar {
    background: #e9edf3;
    height: 9px;
    border-radius: 20px;
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 20px;
}

.note {
    background: #f1f5f9;
    color: #64748b;
    padding: 13px;
    border-radius: 9px;
    margin-top: 20px;
    font-size: 12px;
    line-height: 1.6;
}

.history-status {
    margin-top: 12px;
    padding: 12px;
    border-radius: 9px;
    font-size: 12px;
    line-height: 1.6;
    overflow-wrap: anywhere;
}

.history-saved {
    background: #dcfce7;
    color: #166534;
}

.history-failed {
    background: #fee2e2;
    color: #991b1b;
}

.error {
    display: none;
    background: #fee2e2;
    color: #991b1b;
    padding: 12px;
    border-radius: 8px;
    margin-top: 15px;
    font-size: 13px;
    line-height: 1.5;
}

.error.visible {
    display: block;
}

.batch-card {
    margin-top: 23px;
}

.batch-card h2 {
    margin-bottom: 9px;
}

.batch-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    margin-top: 16px;
}

.batch-actions input {
    flex: 1 1 260px;
    min-width: 0;
}

.batch-actions button {
    width: auto;
    flex: 1 1 170px;
}

button.secondary {
    background: #e2e8f0;
    color: #172033;
}

button.secondary:hover {
    background: #cbd5e1;
}

.batch-hint {
    color: #64748b;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 10px;
}

.batch-progress {
    margin-top: 18px;
}

.progress-track {
    width: 100%;
    height: 10px;
    overflow: hidden;
    border-radius: 20px;
    background: #e2e8f0;
}

.progress-fill {
    width: 0;
    height: 100%;
    background: #2563eb;
    transition: width .2s ease;
}

.progress-text {
    margin-top: 8px;
    color: #475569;
    font-size: 12px;
}

.batch-results {
    margin-top: 22px;
}

.batch-summary {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 15px;
}

.summary-item {
    background: #f1f5f9;
    padding: 10px 13px;
    border-radius: 9px;
    color: #334155;
    font-size: 12px;
}

.batch-table-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}

.batch-table {
    width: 100%;
    min-width: 900px;
    border-collapse: collapse;
    font-size: 12px;
}

.batch-table th,
.batch-table td {
    padding: 11px 12px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
    vertical-align: top;
}

.batch-table th {
    background: #f8fafc;
    color: #475569;
    white-space: nowrap;
}

.batch-table td.video-title {
    min-width: 220px;
    max-width: 300px;
    overflow-wrap: anywhere;
}

.batch-table tr:last-child td {
    border-bottom: none;
}

.batch-tier {
    display: inline-block;
    border-radius: 6px;
    padding: 5px 8px;
    font-weight: bold;
}

.batch-tier.low {
    background: #fee2e2;
    color: #b91c1c;
}

.batch-tier.medium {
    background: #fef3c7;
    color: #92400e;
}

.batch-tier.high {
    background: #dcfce7;
    color: #166534;
}

.batch-success {
    color: #15803d;
    font-weight: 600;
}

.batch-failed {
    color: #b91c1c;
    font-weight: 600;
}

.batch-download {
    margin-top: 15px;
    max-width: 260px;
}

@media(max-width: 760px) {
    .batch-actions {
        flex-direction: column;
        align-items: stretch;
    }

    .batch-actions button {
        width: 100%;
    }
}

footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding: 32px;
}

footer a {
    color: #2563eb;
    text-decoration: none;
    margin: 0 7px;
}

@media(max-width: 760px) {
    .main-grid {
        grid-template-columns: 1fr;
    }

    .card {
        padding: 21px;
    }
}
</style>
</head>

<body>

<nav class="navbar">
    <div class="brand">YouTube<span>Insight</span></div>
    <div class="nav-status" id="api-status">● Checking API...</div>
</nav>

<main class="container">

    <section class="hero">
        <div class="hero-tag">MACHINE LEARNING APPLICATION</div>
        <h1>YouTube Engagement Predictor</h1>
        <p>
            Dự đoán mức độ tương tác tương đối của video
            YouTube bằng mô hình Random Forest được quản lý
            trên MLflow.
        </p>
    </section>

    <section class="main-grid">

        <div class="card">

            <h2>Thông tin video</h2>
            <p class="description">
                Nhập thông tin video cần dự đoán.
                Hệ thống sẽ tự tính các đặc trưng đầu vào.
            </p>

            <form id="prediction-form">

                <div class="form-group">
                    <label for="title">Tiêu đề video</label>
                    <input id="title"
                           type="text"
                           maxlength="1000"
                           placeholder="Nhập tiêu đề video..."
                           required>
                </div>

                <div class="form-group">
                    <label for="video-id">YouTube Video ID (không bắt buộc)</label>
                    <input id="video-id"
                           type="text"
                           maxlength="11"
                           placeholder="Ví dụ: JPva4NS--l4">
                    <div class="hint">
                        Nhập ID để liên kết lịch sử dự đoán với video gốc.
                    </div>
                </div>

                <div class="form-group">
                    <label for="channel">Tên kênh YouTube</label>
                    <input id="channel"
                           type="text"
                           maxlength="300"
                           placeholder="Nhập tên kênh..."
                           required>
                </div>

                <div class="form-group">
                    <label for="category">Thể loại video</label>
                    <select id="category" required>
                        <option value="Comedy">Comedy</option>
                        <option value="Entertainment">Entertainment</option>
                        <option value="Gaming">Gaming</option>
                        <option value="Music">Music</option>
                    </select>
                </div>

                <div class="form-group">
                    <label for="published">Thời gian đăng tải</label>
                    <input id="published"
                           type="datetime-local"
                           required>
                    <div class="hint">
                        Thời gian được chuyển sang UTC trước khi gửi API.
                    </div>
                </div>

                <button type="submit" id="predict-button">
                    Dự đoán mức độ tương tác
                </button>

                <div class="error" id="error-message"></div>

            </form>
        </div>


        <div class="card side-card">

            <h2>Cách hệ thống hoạt động</h2>
            <p class="description">
                Quy trình dự đoán sử dụng mô hình Random Forest
                đã được huấn luyện và lưu trữ trong MLflow.
            </p>

            <div class="step">
                <div class="step-number">01</div>
                <div class="step-content">
                    <strong>Nhập thông tin video</strong>
                    <p>Tiêu đề, kênh, thể loại và thời gian đăng.</p>
                </div>
            </div>

            <div class="step">
                <div class="step-number">02</div>
                <div class="step-content">
                    <strong>Xử lý đặc trưng</strong>
                    <p>Tự động tạo bộ đặc trưng văn bản, thời gian và metadata V2 dùng chung với lúc huấn luyện.</p>
                </div>
            </div>

            <div class="step">
                <div class="step-number">03</div>
                <div class="step-content">
                    <strong>Random Forest</strong>
                    <p>Dự đoán nhóm Low, Medium hoặc High.</p>
                </div>
            </div>

            <div class="step">
                <div class="step-number">04</div>
                <div class="step-content">
                    <strong>Lưu lịch sử</strong>
                    <p>Ghi nhận request và kết quả vào MinIO.</p>
                </div>
            </div>

            <div class="model-box">
                <small>MODEL</small>
                <strong>RandomForestClassifier</strong>
                <small style="margin-top:12px;">MODEL MANAGEMENT</small>
                <strong>MLflow 3.18.0</strong>
            </div>

        </div>

    </section>

    <section class="card batch-card">
        <h2>Dự đoán hàng loạt video</h2>
        <p class="description">
            Tải lên file CSV để dự đoán nhiều video trong một lần.
            Mỗi kết quả thành công sẽ được lưu riêng vào MinIO.
        </p>

        <div class="form-group">
            <label for="batch-file">Chọn file CSV</label>
            <input id="batch-file"
                   type="file"
                   accept=".csv,text/csv">
        </div>

        <div class="batch-actions">
            <button type="button"
                    class="secondary"
                    id="download-template-button">
                Tải CSV mẫu
            </button>
            <button type="button"
                    id="batch-predict-button"
                    disabled>
                Dự đoán hàng loạt
            </button>
        </div>

        <p class="batch-hint" id="batch-file-info">
            CSV cần có 4 cột bắt buộc: title, channel_title, category_name, published_at. video_id là tùy chọn.
            published_at phải có múi giờ, ví dụ 2026-11-20T10:30:00+07:00.
            Tối đa 100 video mỗi lượt.
        </p>

        <div class="batch-progress" id="batch-progress" hidden>
            <div class="progress-track">
                <div class="progress-fill" id="batch-progress-fill"></div>
            </div>
            <p class="progress-text" id="batch-progress-text"></p>
        </div>

        <div class="error" id="batch-error"></div>

        <div class="batch-results" id="batch-results" hidden>
            <h3 style="font-size:15px;margin-bottom:12px;">
                Kết quả dự đoán hàng loạt
            </h3>
            <div class="batch-summary" id="batch-summary"></div>

            <div class="batch-table-wrap">
                <table class="batch-table">
                    <thead>
                        <tr>
                            <th>Dòng</th>
                            <th>Video ID</th>
                            <th>Video</th>
                            <th>Kênh</th>
                            <th>Thể loại</th>
                            <th>Dự đoán</th>
                            <th>Confidence</th>
                            <th>Low</th>
                            <th>Medium</th>
                            <th>High</th>
                            <th>MinIO</th>
                        </tr>
                    </thead>
                    <tbody id="batch-results-body"></tbody>
                </table>
            </div>

            <button type="button"
                    class="secondary batch-download"
                    id="download-results-button">
                Tải kết quả CSV
            </button>
        </div>
    </section>


    <section class="result-card" id="result-card">

        <h2>Kết quả dự đoán</h2>

        <p style="color:#64748b;font-size:13px;margin-top:12px;">
            Mức độ tương tác dự đoán
        </p>

        <div>
            <span class="prediction-label" id="prediction-label"></span>
        </div>

        <div class="confidence" id="confidence"></div>

        <h3 style="font-size:14px;margin-bottom:15px;">
            Xác suất theo từng nhóm
        </h3>

        <div id="probabilities"></div>

        <div class="note" id="result-note"></div>

        <div class="history-status" id="history-status"></div>

    </section>

</main>

<footer>
    YouTube Lakehouse Project
    <br>
    <a href="/docs">API Documentation</a>
    <a href="/health">Health Check</a>
    <a href="/model-info">Model Information</a>
</footer>


<script>

const form = document.getElementById("prediction-form");

const button = document.getElementById("predict-button");

const errorBox = document.getElementById("error-message");

const resultCard = document.getElementById("result-card");

const datetimeInput = document.getElementById("published");


function setDefaultDateTime() {

    const now = new Date();

    now.setMinutes(
        now.getMinutes() - now.getTimezoneOffset()
    );

    datetimeInput.value = now.toISOString().slice(0, 16);

}


async function checkHealth() {

    const status = document.getElementById("api-status");

    try {

        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        const data = await response.json();

        status.textContent = (
            data.model_loaded &&
            data.history_storage_ready
        )
            ? "● API Online · History Storage Ready"
            : data.model_loaded
                ? "● API Online · History Storage Unavailable"
                : "● Model unavailable";

    } catch (error) {

        status.textContent = "● API Offline";

    }

}


function renderProbabilities(probabilities) {

    const container = document.getElementById("probabilities");

    container.replaceChildren();

    const definitions = [
        ["Low", "#ef4444"],
        ["Medium", "#eab308"],
        ["High", "#22c55e"]
    ];

    for (const [name, color] of definitions) {

        const value = Number(probabilities[name] || 0);

        const percent = value * 100;

        const row = document.createElement("div");

        row.className = "probability-row";

        const header = document.createElement("div");

        header.className = "probability-header";

        const label = document.createElement("strong");

        label.textContent = name;

        const percentage = document.createElement("span");

        percentage.textContent = percent.toFixed(2) + "%";

        header.appendChild(label);

        header.appendChild(percentage);

        const bar = document.createElement("div");

        bar.className = "bar";

        const fill = document.createElement("div");

        fill.className = "bar-fill";

        fill.style.width = Math.min(
            100,
            Math.max(0, percent)
        ) + "%";

        fill.style.background = color;

        bar.appendChild(fill);

        row.appendChild(header);

        row.appendChild(bar);

        container.appendChild(row);

    }

}


function renderResult(data) {

    const prediction = data.prediction;

    const label = document.getElementById("prediction-label");

    label.textContent = prediction;

    label.className = "prediction-label";

    const classStyles = {
        "Low": "label-low",
        "Medium": "label-medium",
        "High": "label-high"
    };

    if (!classStyles[prediction]) {
        throw new Error("Unknown prediction class.");
    }

    label.classList.add(classStyles[prediction]);

    document.getElementById("confidence").textContent =
        "Xác suất của nhóm được dự đoán: " +
        (data.confidence * 100).toFixed(2) + "%";

    renderProbabilities(data.class_probabilities);

    document.getElementById("result-note").textContent =
        data.note || "";

    const historyBox = document.getElementById("history-status");

    historyBox.replaceChildren();

    historyBox.className = "history-status";

    const history = data.history || {};

    if (history.saved) {

        historyBox.classList.add("history-saved");

        historyBox.textContent =
            "✓ Đã lưu lịch sử dự đoán vào MinIO. Prediction ID: " +
            data.prediction_id +
            " | Object: " +
            history.object_key;

    } else {

        historyBox.classList.add("history-failed");

        historyBox.textContent =
            "Dự đoán thành công nhưng chưa lưu được lịch sử vào MinIO. " +
            "Vui lòng kiểm tra kết nối và logs của API.";

    }

    resultCard.classList.add("visible");

    resultCard.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

}


form.addEventListener("submit", async function(event) {

    event.preventDefault();

    errorBox.classList.remove("visible");

    resultCard.classList.remove("visible");

    const title = document.getElementById("title").value.trim();

    const channel = document.getElementById("channel").value.trim();

    const category = document.getElementById("category").value;

    const localDate = datetimeInput.value;

    if (!title || !channel || !category || !localDate) {

        errorBox.textContent =
            "Vui lòng nhập đầy đủ thông tin video.";

        errorBox.classList.add("visible");

        return;

    }

    const publishedDate = new Date(localDate);

    if (Number.isNaN(publishedDate.getTime())) {

        errorBox.textContent =
            "Thời gian đăng video không hợp lệ.";

        errorBox.classList.add("visible");

        return;

    }

    const payload = {

        video_id: document.getElementById("video-id").value.trim() || null,

        title: title,

        channel_title: channel,

        category_name: category,

        published_at: publishedDate.toISOString()

    };

    button.disabled = true;

    button.textContent = "Đang phân tích video...";

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(payload)

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Prediction request failed."
            );

        }

        if (
            !data.success ||
            !data.class_probabilities
        ) {

            throw new Error("Invalid API response.");

        }

        renderResult(data);

    } catch (error) {

        errorBox.textContent =
            "Không thể dự đoán: " + error.message;

        errorBox.classList.add("visible");

    } finally {

        button.disabled = false;

        button.textContent =
            "Dự đoán mức độ tương tác";

    }

});


const batchFileInput = document.getElementById("batch-file");
const batchButton = document.getElementById("batch-predict-button");
const batchFileInfo = document.getElementById("batch-file-info");
const batchError = document.getElementById("batch-error");
const batchProgress = document.getElementById("batch-progress");
const batchProgressFill = document.getElementById("batch-progress-fill");
const batchProgressText = document.getElementById("batch-progress-text");
const batchResultsSection = document.getElementById("batch-results");
const batchResultsBody = document.getElementById("batch-results-body");
const batchSummary = document.getElementById("batch-summary");
const downloadResultsButton = document.getElementById("download-results-button");

let latestBatchResults = [];


function parseCsv(text) {

    const rows = [];
    let row = [];
    let field = "";
    let insideQuotes = false;

    for (let index = 0; index < text.length; index++) {

        const character = text[index];
        const nextCharacter = text[index + 1];

        if (insideQuotes) {

            if (character === '"' && nextCharacter === '"') {
                field += '"';
                index++;
            } else if (character === '"') {
                insideQuotes = false;
            } else {
                field += character;
            }

        } else if (character === '"') {

            insideQuotes = true;

        } else if (character === ",") {

            row.push(field);
            field = "";

        } else if (character === "\n" || character === "\r") {

            if (character === "\r" && nextCharacter === "\n") {
                index++;
            }

            row.push(field);
            rows.push(row);
            row = [];
            field = "";

        } else {

            field += character;

        }

    }

    if (field.length > 0 || row.length > 0) {
        row.push(field);
        rows.push(row);
    }

    return rows;
}


function normalizeCsvDate(value, rowNumber) {

    const rawValue = String(value || "").trim();

    if (!rawValue) {
        throw new Error("Dòng " + rowNumber + ": thiếu published_at.");
    }

    const hasTimezone = /(Z|[+-]\d{2}:?\d{2})$/i.test(rawValue);

    if (!hasTimezone) {
        throw new Error(
            "Dòng " + rowNumber +
            ": published_at phải có múi giờ, ví dụ +07:00 hoặc Z."
        );
    }

    const normalized = rawValue.includes("T")
        ? rawValue
        : rawValue.replace(" ", "T");

    const date = new Date(normalized);

    if (Number.isNaN(date.getTime())) {
        throw new Error(
            "Dòng " + rowNumber + ": published_at không đúng định dạng ngày giờ."
        );
    }

    return date.toISOString();
}


function csvRowsToVideos(csvText) {

    const rows = parseCsv(csvText.replace(/^\uFEFF/, ""));

    if (rows.length < 2) {
        throw new Error("File CSV không có dữ liệu video.");
    }

    const headers = rows[0].map(
        value => String(value || "").trim().toLowerCase().replace(/\s+/g, "_")
    );

    const aliases = {
        title: ["title", "video_title"],
        channel_title: ["channel_title", "channel_name", "channel"],
        category_name: ["category_name", "category"],
        published_at: ["published_at", "publishedat", "published_date", "publish_time"]
    };

    // video_id is optional so older CSV files continue to work.
    const videoIdColumnIndex = headers.findIndex(
        header => ["video_id", "youtube_video_id"].includes(header)
    );

    const columnIndexes = {};

    for (const [fieldName, fieldAliases] of Object.entries(aliases)) {

        columnIndexes[fieldName] = headers.findIndex(
            header => fieldAliases.includes(header)
        );

        if (columnIndexes[fieldName] < 0) {
            throw new Error(
                "Thiếu cột " + fieldName +
                ". Các cột bắt buộc: title, channel_title, category_name, published_at."
            );
        }

    }

    const videos = [];

    for (let index = 1; index < rows.length; index++) {

        const values = rows[index];

        if (values.every(value => !String(value || "").trim())) {
            continue;
        }

        const rowNumber = index + 1;

        const getValue = fieldName => {
            const columnIndex = columnIndexes[fieldName];
            return String(values[columnIndex] || "").trim();
        };

        const title = getValue("title");
        const channelTitle = getValue("channel_title");
        const categoryName = getValue("category_name");
        const publishedAt = getValue("published_at");
        const videoId = videoIdColumnIndex >= 0
            ? String(values[videoIdColumnIndex] || "").trim()
            : "";

        videos.push({
            _row_number: rowNumber,
            video_id: videoId || null,
            title: title,
            channel_title: channelTitle,
            category_name: categoryName,
            published_at: normalizeCsvDate(publishedAt, rowNumber)
        });

    }

    if (videos.length === 0) {
        throw new Error("Không tìm thấy dòng video hợp lệ trong CSV.");
    }

    if (videos.length > 100) {
        throw new Error(
            "File có " + videos.length +
            " video. Hiện tại giới hạn tối đa là 100 video mỗi lần."
        );
    }

    return videos;
}


function appendCsvCell(value) {

    const textValue = String(value ?? "");
    return '"' + textValue.replace(/"/g, '""') + '"';

}


function downloadCsvFile(filename, rows) {

    const csvContent = "\uFEFF" + rows.map(
        row => row.map(appendCsvCell).join(",")
    ).join("\r\n");

    const blob = new Blob(
        [csvContent],
        { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();

    URL.revokeObjectURL(url);

}


function updateBatchProgress(processed, total) {

    const percentage = total > 0
        ? Math.round((processed / total) * 100)
        : 0;

    batchProgressFill.style.width = percentage + "%";

    batchProgressText.textContent =
        "Đã xử lý " + processed + "/" + total + " video (" +
        percentage + "%).";

}


function renderBatchResults(results) {

    latestBatchResults = results.slice().sort(
        (first, second) => first.row_number - second.row_number
    );

    batchResultsBody.replaceChildren();

    let succeeded = 0;
    let failed = 0;
    let saved = 0;

    for (const item of latestBatchResults) {

        const row = document.createElement("tr");

        const addCell = (value, className = "") => {
            const cell = document.createElement("td");
            cell.textContent = value;
            if (className) {
                cell.className = className;
            }
            row.appendChild(cell);
            return cell;
        };

        addCell(String(item.row_number ?? ""));

        addCell(item.video_id || "-");

        addCell(item.title || "(Không có tiêu đề)", "video-title");
        addCell(item.channel_title || "");
        addCell(item.category_name || "");

        if (item.success) {

            succeeded++;

            const prediction = item.prediction || "";
            const tier = document.createElement("span");

            tier.className = "batch-tier " + prediction.toLowerCase();
            tier.textContent = prediction;

            const predictionCell = document.createElement("td");
            predictionCell.appendChild(tier);
            row.appendChild(predictionCell);

            addCell((Number(item.confidence) * 100).toFixed(2) + "%");

            const probabilities = item.class_probabilities || {};
            addCell((Number(probabilities.Low || 0) * 100).toFixed(2) + "%");
            addCell((Number(probabilities.Medium || 0) * 100).toFixed(2) + "%");
            addCell((Number(probabilities.High || 0) * 100).toFixed(2) + "%");

            const isSaved = Boolean(item.history && item.history.saved);

            if (isSaved) {
                saved++;
            }

            addCell(isSaved ? "Đã lưu" : "Chưa lưu");

        } else {

            failed++;

            addCell("Lỗi", "batch-failed");
            addCell("-");
            addCell("-");
            addCell("-");
            addCell("-");
            addCell("Lỗi: " + (item.error || "Không thể dự đoán."), "batch-failed");

        }

        batchResultsBody.appendChild(row);

    }

    const summaryItems = [
        ["Tổng số video", latestBatchResults.length],
        ["Dự đoán thành công", succeeded],
        ["Thất bại", failed],
        ["Đã lưu MinIO", saved]
    ];

    batchSummary.replaceChildren();

    for (const [label, value] of summaryItems) {

        const item = document.createElement("div");
        item.className = "summary-item";
        item.textContent = label + ": " + value;
        batchSummary.appendChild(item);

    }

    batchResultsSection.hidden = false;

}


function downloadBatchResults() {

    const rows = [
        [
            "row_number",
            "video_id",
            "title",
            "channel_title",
            "category_name",
            "prediction",
            "confidence",
            "prob_low",
            "prob_medium",
            "prob_high",
            "history_saved",
            "history_object_key",
            "error"
        ]
    ];

    for (const item of latestBatchResults) {

        const probabilities = item.class_probabilities || {};
        const history = item.history || {};

        rows.push([
            item.row_number ?? "",
            item.video_id || "",
            item.title || "",
            item.channel_title || "",
            item.category_name || "",
            item.prediction || "",
            item.confidence ?? "",
            probabilities.Low ?? "",
            probabilities.Medium ?? "",
            probabilities.High ?? "",
            history.saved ? "true" : "false",
            history.object_key || "",
            item.error || ""
        ]);

    }

    downloadCsvFile("youtube_batch_predictions.csv", rows);

}


batchFileInput.addEventListener("change", function() {

    const file = batchFileInput.files[0];

    batchButton.disabled = !file;
    batchError.classList.remove("visible");
    batchResultsSection.hidden = true;

    if (file) {
        batchFileInfo.textContent =
            "Đã chọn: " + file.name +
            " (" + (file.size / 1024).toFixed(1) + " KB). Tối đa 100 video mỗi lượt.";
    } else {
        batchFileInfo.textContent =
            "CSV cần có 4 cột bắt buộc: title, channel_title, category_name, published_at. video_id là tùy chọn. " +
            "published_at phải có múi giờ, ví dụ 2026-11-20T10:30:00+07:00. " +
            "Tối đa 100 video mỗi lượt.";
    }

});


document.getElementById("download-template-button").addEventListener(
    "click",
    function() {

        downloadCsvFile("youtube_prediction_template.csv", [
            ["video_id", "title", "channel_title", "category_name", "published_at"],
            [
                "JPva4NS--l4",
                "Thử thách 24h sinh tồn",
                "Kênh A",
                "Entertainment",
                "2026-11-20T10:30:00+07:00"
            ],
            [
                "aC0vDnsGq10",
                "MV ca nhạc mới",
                "Kênh B",
                "Music",
                "2026-11-21T19:00:00+07:00"
            ]
        ]);

    }
);


downloadResultsButton.addEventListener(
    "click",
    downloadBatchResults
);


batchButton.addEventListener("click", async function() {

    const file = batchFileInput.files[0];

    if (!file) {
        return;
    }

    batchButton.disabled = true;
    batchFileInput.disabled = true;
    batchError.classList.remove("visible");
    batchResultsSection.hidden = true;
    batchProgress.hidden = false;
    batchProgressFill.style.width = "0%";
    batchProgressText.textContent = "Đang đọc file CSV...";

    try {

        const csvText = await file.text();
        const videos = csvRowsToVideos(csvText);
        const allResults = [];
        const chunkSize = 20;

        batchProgressText.textContent =
            "Đã đọc " + videos.length +
            " video. Bắt đầu dự đoán...";

        for (let start = 0; start < videos.length; start += chunkSize) {

            const chunk = videos.slice(start, start + chunkSize);
            const response = await fetch("/predict/batch", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ videos: chunk })
            });

            let data;

            try {
                data = await response.json();
            } catch (error) {
                throw new Error("API trả về phản hồi không hợp lệ.");
            }

            if (!response.ok) {
                throw new Error(
                    data.detail || "Batch prediction request failed."
                );
            }

            if (!Array.isArray(data.results)) {
                throw new Error("API không trả về danh sách kết quả.");
            }

            allResults.push(...data.results);

            const processed = Math.min(
                start + chunk.length,
                videos.length
            );

            updateBatchProgress(processed, videos.length);

            batchProgressText.textContent =
                "Đã xử lý " + processed + "/" + videos.length +
                " video. Đang tiếp tục...";
        }

        renderBatchResults(allResults);

        const failedCount = allResults.filter(
            item => !item.success
        ).length;

        batchProgressText.textContent =
            "Hoàn tất: " + (allResults.length - failedCount) +
            " thành công, " + failedCount + " thất bại.";

    } catch (error) {

        batchError.textContent =
            "Không thể xử lý file CSV: " + error.message;

        batchError.classList.add("visible");

    } finally {

        batchButton.disabled = false;
        batchFileInput.disabled = false;
        batchButton.textContent = "Dự đoán hàng loạt";

    }

});


setDefaultDateTime();

checkHealth();

</script>

</body>
</html>
"""


# ============================================================
# 10. ROOT WEB INTERFACE
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse,
    tags=["Web Interface"]
)
def home():

    return HTMLResponse(
        content=HTML_PAGE
    )


# ============================================================
# 11. HEALTH CHECK
# ============================================================

@app.get(
    "/health",
    tags=["System"]
)
def health_check():

    model_loaded = (
        hasattr(app.state, "model")
        and app.state.model is not None
    )

    history_ready = getattr(
        app.state,
        "history_storage_ready",
        False
    )

    return {

        "status": "ok" if model_loaded else "unavailable",

        "model_loaded": model_loaded,

        "history_storage_ready": history_ready,

        "model_uri": MODEL_URI,

        "history_bucket": MINIO_BUCKET,

    }


# ============================================================
# 12. MODEL INFORMATION
# ============================================================

@app.get(
    "/model-info",
    tags=["Model"]
)
def model_info():

    model = app.state.model

    info = app.state.model_info

    return {

        "model_name": "youtube_engagement_tier_model",

        "model_uri": MODEL_URI,

        "model_id": MODEL_URI.split("/")[-1],

        "source_run_id": getattr(
            info,
            "run_id",
            None
        ),

        "model_type": "RandomForestClassifier",

        "classes": [
            str(item)
            for item in model.classes_
        ],

        "input_features": MODEL_INPUT_COLUMNS,

    }


# ============================================================
# 13. PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict",
    tags=["Prediction"]
)
def predict(request: PredictionRequest):

    model = app.state.model

    input_data = build_features(request)

    try:

        prediction = str(
            model.predict(input_data)[0]
        )

        probabilities_raw = model.predict_proba(
            input_data
        )[0]

        classes = [
            str(item)
            for item in model.classes_
        ]

        probabilities = {

            class_name: float(probability)

            for class_name, probability in zip(
                classes,
                probabilities_raw
            )

        }

        confidence = probabilities.get(
            prediction,
            0.0
        )

    except Exception as error:

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Model prediction failed."
        ) from error

    # --------------------------------------------------------
    # CREATE UNIQUE PREDICTION RECORD
    # --------------------------------------------------------

    prediction_id = str(uuid.uuid4())

    predicted_at = datetime.now(
        timezone.utc
    ).isoformat()

    history_record = {

        "prediction_id": prediction_id,

        "schema_version": 2,

        "video_id": request.video_id,

        "predicted_at": predicted_at,

        "title": request.title,

        "channel_title": request.channel_title,

        "category_name": request.category_name,

        "published_at": request.published_at.isoformat(),

        "predicted_tier": prediction,

        "confidence": confidence,

        "prob_low": probabilities.get("Low", 0.0),

        "prob_medium": probabilities.get("Medium", 0.0),

        "prob_high": probabilities.get("High", 0.0),

        "model_id": MODEL_URI.split("/")[-1],

        "source_run_id": getattr(
            app.state.model_info,
            "run_id",
            None
        ),

    }

    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    history_status = {

        "saved": False,

        "bucket": MINIO_BUCKET,

        "object_key": None,

        "message": None,

    }

    if app.state.history_storage_ready:

        try:

            object_key = save_prediction_history(
                history_record
            )

            history_status["saved"] = True

            history_status["object_key"] = object_key

            history_status["message"] = (
                "Prediction history saved successfully."
            )

        except Exception:

            logger.exception(
                "Prediction succeeded but history saving failed."
            )

            history_status["message"] = (
                "Prediction succeeded, but history could not be saved."
            )

    else:

        history_status["message"] = (
            "MinIO history storage is unavailable."
        )

    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    return {

        "success": True,

        "prediction_id": prediction_id,

        "predicted_at": predicted_at,

        "video": {

            "video_id": request.video_id,

            "title": request.title,

            "channel_title": request.channel_title,

            "category_name": request.category_name,

            "published_at_utc": request.published_at.isoformat(),

        },

        "prediction": prediction,

        "confidence": confidence,

        "class_probabilities": probabilities,

        "model": {

            "model_id": MODEL_URI.split("/")[-1],

            "source_run_id": getattr(
                app.state.model_info,
                "run_id",
                None
            ),

            "type": "RandomForestClassifier",

        },

        "history": history_status,

        "note": (
            "Low, Medium and High are relative engagement "
            "classes learned from the training dataset. "
            "Predicted probabilities are not guarantees "
            "of future video performance."
        ),

    }


# ============================================================
# 14. BATCH PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/predict/batch",
    tags=["Prediction"]
)
def predict_batch(request: BatchPredictionRequest):

    model = app.state.model
    total = len(request.videos)

    # Validate each row separately so one invalid video does not
    # prevent the remaining valid videos from being processed.
    valid_items = []
    results = [None] * total

    for index, raw_video in enumerate(request.videos):

        row_number = raw_video.get("_row_number", index + 2)

        try:
            video_request = PredictionRequest.model_validate({
                key: value
                for key, value in raw_video.items()
                if not key.startswith("_")
            })

            valid_items.append((
                index,
                row_number,
                video_request
            ))

        except ValidationError as error:

            error_message = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors()
            )

            results[index] = {
                "success": False,
                "row_number": row_number,
                "video_id": raw_video.get("video_id"),
                "title": str(raw_video.get("title", "")),
                "channel_title": str(raw_video.get("channel_title", "")),
                "category_name": str(raw_video.get("category_name", "")),
                "error": error_message
            }

    # Run model inference for all valid records in one batch.
    if valid_items:

        try:

            feature_frames = [
                build_features(item[2])
                for item in valid_items
            ]

            input_data = pd.concat(
                feature_frames,
                ignore_index=True
            )

            predictions = model.predict(input_data)
            probabilities_matrix = model.predict_proba(input_data)

            classes = [
                str(item)
                for item in model.classes_
            ]

        except Exception as error:

            logger.exception("Batch model prediction failed.")

            for index, row_number, video_request in valid_items:
                results[index] = {
                    "success": False,
                    "row_number": row_number,
                    "video_id": video_request.video_id,
                    "title": video_request.title,
                    "channel_title": video_request.channel_title,
                    "category_name": video_request.category_name,
                    "error": "Model prediction failed."
                }

        else:

            for item_position, (
                original_index,
                row_number,
                video_request
            ) in enumerate(valid_items):

                prediction = str(predictions[item_position])

                probabilities = {
                    class_name: float(probability)
                    for class_name, probability in zip(
                        classes,
                        probabilities_matrix[item_position]
                    )
                }

                confidence = probabilities.get(
                    prediction,
                    0.0
                )

                prediction_id = str(uuid.uuid4())

                predicted_at = datetime.now(
                    timezone.utc
                ).isoformat()

                history_record = {
                    "prediction_id": prediction_id,
                    "schema_version": 2,
                    "video_id": video_request.video_id,
                    "predicted_at": predicted_at,
                    "title": video_request.title,
                    "channel_title": video_request.channel_title,
                    "category_name": video_request.category_name,
                    "published_at": video_request.published_at.isoformat(),
                    "predicted_tier": prediction,
                    "confidence": confidence,
                    "prob_low": probabilities.get("Low", 0.0),
                    "prob_medium": probabilities.get("Medium", 0.0),
                    "prob_high": probabilities.get("High", 0.0),
                    "model_id": MODEL_URI.split("/")[-1],
                    "source_run_id": getattr(
                        app.state.model_info,
                        "run_id",
                        None
                    )
                }

                history_status = {
                    "saved": False,
                    "bucket": MINIO_BUCKET,
                    "object_key": None,
                    "message": None
                }

                if app.state.history_storage_ready:

                    try:
                        object_key = save_prediction_history(
                            history_record
                        )

                        history_status["saved"] = True
                        history_status["object_key"] = object_key
                        history_status["message"] = (
                            "Prediction history saved successfully."
                        )

                    except Exception:

                        logger.exception(
                            "Batch prediction succeeded but history saving failed."
                        )

                        history_status["message"] = (
                            "Prediction succeeded, but history could not be saved."
                        )

                else:

                    history_status["message"] = (
                        "MinIO history storage is unavailable."
                    )

                results[original_index] = {
                    "success": True,
                    "row_number": row_number,
                    "prediction_id": prediction_id,
                    "predicted_at": predicted_at,
                    "video_id": video_request.video_id,
                    "title": video_request.title,
                    "channel_title": video_request.channel_title,
                    "category_name": video_request.category_name,
                    "published_at_utc": video_request.published_at.isoformat(),
                    "prediction": prediction,
                    "confidence": confidence,
                    "class_probabilities": probabilities,
                    "history": history_status
                }

    final_results = [
        item for item in results
        if item is not None
    ]

    succeeded = sum(
        1 for item in final_results
        if item["success"]
    )

    failed = total - succeeded

    saved = sum(
        1 for item in final_results
        if item["success"]
        and item.get("history", {}).get("saved", False)
    )

    return {
        "success": True,
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "saved": saved,
        "results": final_results,
        "model": {
            "model_id": MODEL_URI.split("/")[-1],
            "source_run_id": getattr(
                app.state.model_info,
                "run_id",
                None
            ),
            "type": "RandomForestClassifier"
        },
        "note": (
            "Low, Medium and High are relative engagement classes "
            "learned from the training dataset. Predicted probabilities "
            "are not guarantees of future video performance."
        )
    }


# ============================================================
# 15. API INFORMATION
# ============================================================

@app.get(
    "/api",
    tags=["System"]
)
def api_information():

    return {

        "application": "YouTube Engagement Prediction API",

        "version": "1.4.0",

        "web_interface": "/",

        "documentation": "/docs",

        "health": "/health",

        "model_information": "/model-info",

        "prediction": "/predict",
        "batch_prediction": "/predict/batch",

        "history_storage": (
            f"s3://{MINIO_BUCKET}/bronze/prediction_requests/"
            if MINIO_BUCKET else None
        ),

    }
