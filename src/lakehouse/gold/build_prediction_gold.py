
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count as spark_count,
    isnan,
    lit,
    row_number,
    when,
    abs as spark_abs,
    year,
    month,
    dayofmonth,
    hour,
)

from pyspark.sql import Window
from delta.tables import DeltaTable


# =====================================================
# 1. CONFIGURATION
# =====================================================

BUCKET = os.environ["MINIO_BUCKET"]

SILVER_PATH = (
    f"s3a://{BUCKET}/silver/silver_prediction_history"
)

GOLD_PATH = (
    f"s3a://{BUCKET}/gold/fact_video_predictions"
)

CLASS_NAMES = ["Low", "Medium", "High"]


# =====================================================
# 2. CREATE SPARK SESSION
# =====================================================

spark = (

    SparkSession.builder

    .appName(
        "YouTubeLakehouse-Prediction-Gold"
    )

    .master("local[2]")

    .config("spark.driver.memory", "2g")

    .config("spark.executor.memory", "2g")

    .config("spark.default.parallelism", "2")

    .config("spark.sql.shuffle.partitions", "4")

    .config("spark.sql.adaptive.enabled", "true")

    # MinIO / S3A

    .config(
        "spark.hadoop.fs.s3a.endpoint",
        "http://minio:9000"
    )

    .config(
        "spark.hadoop.fs.s3a.access.key",
        os.environ["MINIO_ROOT_USER"]
    )

    .config(
        "spark.hadoop.fs.s3a.secret.key",
        os.environ["MINIO_ROOT_PASSWORD"]
    )

    .config(
        "spark.hadoop.fs.s3a.path.style.access",
        "true"
    )

    .config(
        "spark.hadoop.fs.s3a.connection.ssl.enabled",
        "false"
    )

    .config(
        "spark.hadoop.fs.s3a.impl",
        "org.apache.hadoop.fs.s3a.S3AFileSystem"
    )

    .config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider"
    )

    # Delta Lake

    .config(
        "spark.sql.extensions",
        "io.delta.sql.DeltaSparkSessionExtension"
    )

    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog"
    )

    .getOrCreate()

)


# =====================================================
# 3. CHECK PATH
# =====================================================

def path_exists(path_string):

    path = spark._jvm.org.apache.hadoop.fs.Path(
        path_string
    )

    filesystem = path.getFileSystem(
        spark._jsc.hadoopConfiguration()
    )

    return filesystem.exists(path)


# =====================================================
# 4. READ SILVER PREDICTION
# =====================================================

def read_silver():

    print("\n===== READING SILVER PREDICTIONS =====")

    if not path_exists(SILVER_PATH):

        raise FileNotFoundError(
            f"Silver path not found: {SILVER_PATH}"
        )

    if not DeltaTable.isDeltaTable(
        spark,
        SILVER_PATH
    ):

        raise RuntimeError(
            "Silver prediction path is not a Delta table."
        )

    df = (

        spark.read

        .format("delta")

        .load(SILVER_PATH)

    )

    total = df.count()

    print("Silver prediction records:", total)

    if total == 0:

        raise ValueError(
            "Silver prediction table is empty."
        )

    return df


# =====================================================
# 5. BUILD GOLD STAR SCHEMA FACT
# =====================================================

def build_gold_fact(silver_df):

    print("\n===== BUILDING GOLD PREDICTION FACT =====")

    gold_df = (

        silver_df

        # Prediction time dimensions

        .withColumn(
            "prediction_year",
            year(col("predicted_at"))
        )

        .withColumn(
            "prediction_month",
            month(col("predicted_at"))
        )

        .withColumn(
            "prediction_day",
            dayofmonth(col("predicted_at"))
        )

        # Video publication time dimensions

        .withColumn(
            "published_year",
            year(col("published_at"))
        )

        .withColumn(
            "published_month",
            month(col("published_at"))
        )

        .withColumn(
            "published_hour",
            hour(col("published_at"))
        )

        .select(

            "prediction_id",

            "predicted_at",

            "prediction_date",

            "prediction_year",

            "prediction_month",

            "prediction_day",

            "title",

            "channel_title",

            "category_name",

            "published_at",

            "published_year",

            "published_month",

            "published_hour",

            "predicted_tier",

            "confidence",

            "prob_low",

            "prob_medium",

            "prob_high",

            "model_id",

            "source_run_id",

        )

    )

    return gold_df


# =====================================================
# 6. VALIDATE GOLD DATA
# =====================================================

def validate_gold(df):

    print("\n===== VALIDATING GOLD PREDICTIONS =====")

    required_columns = [

        "prediction_id",

        "predicted_at",

        "prediction_date",

        "title",

        "channel_title",

        "category_name",

        "published_at",

        "predicted_tier",

        "confidence",

        "prob_low",

        "prob_medium",

        "prob_high",

        "model_id",

        "source_run_id",

    ]

    null_condition = lit(False)

    for name in required_columns:

        null_condition = (
            null_condition
            | col(name).isNull()
        )

    null_count = (
        df.filter(null_condition)
        .count()
    )

    invalid_tier_count = (

        df

        .filter(
            ~col("predicted_tier").isin(CLASS_NAMES)
        )

        .count()

    )

    probability_sum = (

        col("prob_low")
        + col("prob_medium")
        + col("prob_high")

    )

    invalid_probability_condition = (

        isnan(col("confidence"))

        | isnan(col("prob_low"))

        | isnan(col("prob_medium"))

        | isnan(col("prob_high"))

        | (col("confidence") < 0)

        | (col("confidence") > 1)

        | (col("prob_low") < 0)

        | (col("prob_low") > 1)

        | (col("prob_medium") < 0)

        | (col("prob_medium") > 1)

        | (col("prob_high") < 0)

        | (col("prob_high") > 1)

        | (
            spark_abs(
                probability_sum - lit(1.0)
            ) > lit(0.00001)
        )

    )

    invalid_probability_count = (

        df

        .filter(invalid_probability_condition)

        .count()

    )

    # Confidence must equal the probability
    # of the predicted class.

    expected_confidence = (

        when(
            col("predicted_tier") == "Low",
            col("prob_low")
        )

        .when(
            col("predicted_tier") == "Medium",
            col("prob_medium")
        )

        .otherwise(
            col("prob_high")
        )

    )

    confidence_mismatch_count = (

        df

        .filter(
            spark_abs(
                col("confidence") - expected_confidence
            ) > lit(0.00001)
        )

        .count()

    )

    print("Null records:", null_count)

    print("Invalid tier records:", invalid_tier_count)

    print(
        "Invalid probability records:",
        invalid_probability_count
    )

    print(
        "Confidence mismatch:",
        confidence_mismatch_count
    )

    if (
        null_count > 0
        or invalid_tier_count > 0
        or invalid_probability_count > 0
        or confidence_mismatch_count > 0
    ):

        raise ValueError(
            "Gold prediction data validation failed."
        )

    print("Gold data validation: SUCCESS")


# =====================================================
# 7. REMOVE DUPLICATE SOURCE IDS
# =====================================================

def deduplicate_source(df):

    print("\n===== DEDUPLICATING GOLD SOURCE =====")

    before = df.count()

    window = (

        Window

        .partitionBy("prediction_id")

        .orderBy(
            col("predicted_at").desc()
        )

    )

    result = (

        df

        .withColumn(
            "_row_number",
            row_number().over(window)
        )

        .filter(
            col("_row_number") == 1
        )

        .drop("_row_number")

    )

    after = result.count()

    print("Source rows:", before)

    print("Unique prediction IDs:", after)

    print("Duplicate rows removed:", before - after)

    return result


# =====================================================
# 8. WRITE GOLD DELTA - INCREMENTAL MERGE
# =====================================================

def write_gold(df):

    print("\n===== WRITING GOLD PREDICTION FACT =====")

    if df.rdd.isEmpty():

        raise ValueError(
            "Gold prediction source is empty."
        )

    if not path_exists(GOLD_PATH):

        print(
            "Gold table does not exist. Creating initial Delta table."
        )

        (

            df.write

            .format("delta")

            .mode("errorifexists")

            .partitionBy(
                "prediction_year",
                "prediction_month"
            )

            .save(GOLD_PATH)

        )

    else:

        if not DeltaTable.isDeltaTable(
            spark,
            GOLD_PATH
        ):

            raise RuntimeError(
                "Gold path exists but is not a Delta table."
            )

        print(
            "Gold Delta table exists. Running insert-only MERGE."
        )

        delta_table = DeltaTable.forPath(
            spark,
            GOLD_PATH
        )

        (

            delta_table.alias("target")

            .merge(

                df.alias("source"),

                "target.prediction_id = source.prediction_id"

            )

            .whenNotMatchedInsertAll()

            .execute()

        )

    print("Gold write: SUCCESS")


# =====================================================
# 9. FINAL VALIDATION
# =====================================================

def validate_gold_table():

    print("\n===== FINAL GOLD VALIDATION =====")

    result = (

        spark.read

        .format("delta")

        .load(GOLD_PATH)

    )

    total = result.count()

    duplicate_count = (

        result

        .groupBy("prediction_id")

        .count()

        .filter(
            col("count") > 1
        )

        .count()

    )

    null_key_count = (

        result

        .filter(
            col("prediction_id").isNull()
        )

        .count()

    )

    if total == 0:

        raise ValueError(
            "Gold prediction table is empty."
        )

    if duplicate_count > 0:

        raise ValueError(
            f"Found {duplicate_count} duplicate prediction IDs."
        )

    if null_key_count > 0:

        raise ValueError(
            f"Found {null_key_count} null prediction IDs."
        )

    print("Gold prediction records:", total)

    print("Duplicate IDs:", duplicate_count)

    print("Null IDs:", null_key_count)

    print("\n===== GOLD PREDICTION SUMMARY =====")

    result.groupBy(
        "predicted_tier"
    ).agg(
        spark_count("*").alias("video_count")
    ).show()

    print("GOLD PREDICTION PIPELINE: SUCCESS")


# =====================================================
# 10. MAIN
# =====================================================

def main():

    spark.sparkContext.setLogLevel("WARN")

    print("\n========================================")

    print(" YOUTUBE PREDICTION GOLD PIPELINE ")

    print("========================================")

    print("Bucket:", BUCKET)

    print("Silver:", SILVER_PATH)

    print("Gold:", GOLD_PATH)

    try:

        silver_df = read_silver()

        gold_df = build_gold_fact(silver_df)

        gold_df = deduplicate_source(gold_df)

        validate_gold(gold_df)

        write_gold(gold_df)

        validate_gold_table()

        print(
            "\nYOUTUBE PREDICTION GOLD: SUCCESS"
        )

    except Exception as error:

        print(
            "\nYOUTUBE PREDICTION GOLD: FAILED"
        )

        print(str(error))

        raise

    finally:

        spark.stop()


if __name__ == "__main__":

    main()
