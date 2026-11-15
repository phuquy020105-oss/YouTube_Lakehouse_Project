import os
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# ==========================================
# 1. CẤU HÌNH KẾT NỐI MINIO & MLFLOW
# ==========================================
os.environ["AWS_ACCESS_KEY_ID"] = "youtube_minio_admin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "CHANGE_ME_MINIO_PASSWORD" # Sửa lại mật khẩu
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

mlflow.set_tracking_uri("http://localhost:5000")

# Khởi tạo ứng dụng Web API
app = FastAPI(title="YouTube Engagement Predictor API")

# ==========================================
# 2. TẢI MÔ HÌNH TỪ MINIO
# ==========================================
# Mã ID này lấy từ lần chạy đạt R2 98% của bạn
RUN_ID = "b9151300ee5842928345da68e91ae053" 
MODEL_URI = f"runs:/{RUN_ID}/youtube_rf_model"

print(f"Đang tải mô hình từ MLflow (Run ID: {RUN_ID})...")
model = mlflow.pyfunc.load_model(MODEL_URI)
print(" Tải mô hình thành công! API đã sẵn sàng nhận yêu cầu.")

# ==========================================
# 3. ĐỊNH NGHĨA DỮ LIỆU ĐẦU VÀO & XỬ LÝ
# ==========================================
class VideoData(BaseModel):
    views: int
    likes: int
    comments: int
    category_encoded: int

@app.post("/predict")
def predict_engagement(data: VideoData):
    # Chuyển đổi dữ liệu JSON nhận được thành DataFrame cho mô hình
    input_data = {
        "views": [data.views],
        "likes": [data.likes],
        "comments": [data.comments],
        "category_encoded": [data.category_encoded]
    }
    df = pd.DataFrame(input_data)
    
    # Đưa vào mô hình Random Forest dự đoán
    prediction = model.predict(df)
    
    # Trả kết quả về cho người dùng
    return {
        "predicted_engagement_rate": float(prediction[0]),
        "status": "success"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)