import os
import glob
import psycopg2
from psycopg2.extras import execute_values
import pandas as pd

def main():
    print("=== BẮT ĐẦU QUÁ TRÌNH NẠP DỮ LIỆU VÀO POSTGRESQL ===")
    
    # 1. Đọc và gộp các file CSV (Tự động nhận diện môi trường Docker / Local)
    csv_path = "/opt/project/data/raw/*.csv" if os.path.exists("/opt/project/data") else "data/raw/*.csv"
    csv_files = glob.glob(csv_path)
    if not csv_files:
        print(f" Không tìm thấy file CSV nào tại đường dẫn: {csv_path}!")
        return

    df_list = []
    for file in csv_files:
        print(f" Đang đọc file: {file}")
        df_temp = pd.read_csv(file)
        category_name = os.path.basename(file).replace("youtube_master_", "").replace(".csv", "")
        if "category" not in df_temp.columns:
            df_temp["category"] = category_name
        df_list.append(df_temp)

    df_all = pd.concat(df_list, ignore_index=True)
    df_all.columns = [c.strip().lower().replace(" ", "_") for c in df_all.columns]
    print(f"Tổng cộng {len(df_all)} dòng dữ liệu từ {len(csv_files)} file.")

    # 2. Kết nối PostgreSQL (Tự động nhận diện host theo môi trường)
    db_host = "youtube-postgres" if os.path.exists("/opt/project") else "localhost"
    
    conn = psycopg2.connect(
        dbname="postgres",
        user="lakehouse",
        password="lakehouse",
        host=db_host,
        port="5432"
    )
    cursor = conn.cursor()

    # 3. Tạo bảng trước (để riêng biệt tránh lỗi ngắt kết nối)
    print(" Đang tạo bảng youtube_videos...")
    cols_def = [f"{col} TEXT" for col in df_all.columns]
    cursor.execute("DROP TABLE IF EXISTS youtube_videos CASCADE;")
    cursor.execute(f"CREATE TABLE youtube_videos ({', '.join(cols_def)});")
    conn.commit()

    # 4. Nạp dữ liệu theo từng batch nhỏ (mỗi lần 2,000 dòng)
    print(" Đang nạp dữ liệu theo từng batch...")
    df_all = df_all.where(pd.notnull(df_all), None)
    tuples = [tuple(x) for x in df_all.to_numpy()]
    cols = ','.join(df_all.columns)
    query = f"INSERT INTO youtube_videos ({cols}) VALUES %s"

    batch_size = 2000
    for i in range(0, len(tuples), batch_size):
        batch = tuples[i:i + batch_size]
        execute_values(cursor, query, batch)
        conn.commit()
        print(f"   Đã nạp {min(i + batch_size, len(tuples))}/{len(tuples)} dòng...")

    cursor.close()
    conn.close()
    print("Nạp dữ liệu thành công")

if __name__ == "__main__":
    main()