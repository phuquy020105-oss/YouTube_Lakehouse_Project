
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

from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator


# ============================================================
# 1. CONFIGURATION
# ============================================================

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5000"
)

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/m-27598cb8697e4539851c53bcfef52e46"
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

MODEL_INPUT_COLUMNS = [
    "title",
    "channel_title",
    "category_name",
    "published_year",
    "published_month",
    "published_dayofweek",
    "published_hour",
    "title_char_count",
    "title_word_count",
    "channel_title_char_count",
]

CLASS_NAMES = ["Low", "Medium", "High"]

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
    version="1.1.0",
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


# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================

def build_features(request: PredictionRequest):

    title = request.title
    channel_title = request.channel_title
    published = request.published_at.astimezone(timezone.utc)

    features = {

        "title": title,

        "channel_title": channel_title,

        "category_name": request.category_name,

        "published_year": published.year,

        "published_month": published.month,

        "published_dayofweek": published.weekday(),

        "published_hour": published.hour,

        "title_char_count": len(title),

        "title_word_count": len(title.split()),

        "channel_title_char_count": len(channel_title),

    }

    return pd.DataFrame(
        [features],
        columns=MODEL_INPUT_COLUMNS
    )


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
                    <p>Tự động tạo 10 đặc trưng phù hợp với model.</p>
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

        "schema_version": 1,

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
# 14. API INFORMATION
# ============================================================

@app.get(
    "/api",
    tags=["System"]
)
def api_information():

    return {

        "application": "YouTube Engagement Prediction API",

        "version": "1.1.0",

        "web_interface": "/",

        "documentation": "/docs",

        "health": "/health",

        "model_information": "/model-info",

        "prediction": "/predict",

        "history_storage": (
            f"s3://{MINIO_BUCKET}/bronze/prediction_requests/"
            if MINIO_BUCKET else None
        ),

    }
