import os
from pyspark.sql import SparkSession

bucket = os.environ["MINIO_BUCKET"]

spark = (
    SparkSession.builder
    .appName("Check-Prediction-History")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000")
    .config("spark.hadoop.fs.s3a.access.key", os.environ["MINIO_ROOT_USER"])
    .config("spark.hadoop.fs.s3a.secret.key", os.environ["MINIO_ROOT_PASSWORD"])
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .getOrCreate()
)

prediction_id = "064c051d-91a8-48bb-ac91-71ab8ce58e93"

tables = {
    "SILVER": f"s3a://{bucket}/silver/silver_prediction_history",
    "GOLD": f"s3a://{bucket}/gold/fact_video_predictions",
}

for name, path in tables.items():
    print(f"\n{'=' * 20} {name} {'=' * 20}")

    try:
        df = spark.read.format("delta").load(path)

        print("Total records:", df.count())

        result = df.filter(df.prediction_id == prediction_id)

        print("Matching prediction:")
        result.show(truncate=False)

        print("Exists:", result.limit(1).count() > 0)

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")

spark.stop()
