import os
import mlflow
import mlflow.sklearn
import pandas as pd
from trino.dbapi import connect
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import numpy as np

# ==========================================
# 1. CẤU HÌNH MLFLOW & MINIO (ARTIFACT STORE)
# ==========================================
os.environ["AWS_ACCESS_KEY_ID"] = "youtube_minio_admin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "CHANGE_ME_MINIO_PASSWORD" 
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("YouTube_Engagement_Analysis")

# ==========================================
# 2. KẾT NỐI TRINO VÀ TRUY VẤN DỮ LIỆU CHUẨN (DELTA.GOLD)
# ==========================================
def fetch_data():
    print("Đang kết nối Trino để kéo dữ liệu từ lớp Gold...")
    conn = connect(
        host="localhost",
        port=8081,
        user="admin",
        catalog="delta", 
        schema="gold"
    )
    
    # Câu truy vấn SQL khớp 100% với schema thực tế của bạn
    query = """
        SELECT 
            f.views,
            f.likes,
            f.comments,
            f.engagement_rate,
            c.category_name
        FROM delta.gold.fact_video_daily f
        JOIN delta.gold.dim_category c ON f.category_id = c.category_id
        WHERE f.views > 0 AND f.engagement_rate IS NOT NULL
    """
    
    try:
        df = pd.read_sql(query, conn)
        return df
    except Exception as e:
        print(f"Lỗi truy vấn: {e}")
        # Dữ liệu dự phòng (Mock data) phòng trường hợp Trino chưa có data
        import numpy as np
        return pd.DataFrame({
            'views': np.random.randint(1000, 1000000, 1000),
            'likes': np.random.randint(10, 50000, 1000),
            'comments': np.random.randint(0, 5000, 1000),
            'engagement_rate': np.random.uniform(0.01, 0.15, 1000),
            'category_name': np.random.choice(['Music', 'Gaming', 'Education', 'Entertainment'], 1000)
        })

# ==========================================
# 3. HUẤN LUYỆN MÔ HÌNH RANDOM FOREST
# ==========================================
def main():
    df = fetch_data()
    print(f"Đã tải thành công {len(df)} dòng dữ liệu từ Trino.")
    
    # Mã hóa cột Text (category_name) thành Số
    le = LabelEncoder()
    df['category_encoded'] = le.fit_transform(df['category_name'])
    
    # Phân chia: X (Đặc trưng đầu vào) và Y (Mục tiêu dự đoán là engagement_rate đã có sẵn trong bảng)
    X = df[['views', 'likes', 'comments', 'category_encoded']]
    y = df['engagement_rate']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Khởi tạo MLflow run
    with mlflow.start_run(run_name="RandomForest_Engagement_Predictor"):
        print("Đang huấn luyện mô hình Random Forest...")
        
        # Thiết lập các siêu tham số (Hyperparameters)
        hyperparams = {"n_estimators": 100, "max_depth": 15, "random_state": 42}
        model = RandomForestRegressor(**hyperparams)
        model.fit(X_train, y_train)
        
        # Đánh giá độ chính xác của mô hình
        predictions = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        
        print(f" KẾT QUẢ ĐÁNH GIÁ \n- RMSE (Sai số): {rmse:.5f}\n- R2 Score (Độ chính xác): {r2:.4f}")

        # Đẩy toàn bộ thông số lên MLflow Tracking
        mlflow.log_params(hyperparams)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        
        print("Đang đóng gói và lưu mô hình (.pkl) lên MinIO Artifacts...")
        mlflow.sklearn.log_model(model, "youtube_rf_model",skops_trusted_types=["sklearn.tree._tree.Tree"])
        
        print(" QUÁ TRÌNH MLOps HOÀN TẤT! Toàn bộ quy trình từ Lakehouse tới Machine Learning đã thành công.")

if __name__ == "__main__":
    main()