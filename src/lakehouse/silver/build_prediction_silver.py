
import os

from pyspark.sql import SparkSession, Window
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
)
from pyspark.sql.functions import (
    abs as spark_abs,
    col,
    current_timestamp,
    row_number,
    to_date,
    to_timestamp,
    trim,
    isnan,
    lit,
    when,
)

from delta.tables import DeltaTable


# =====================================================
# 1. CONFIGURATION
# =====================================================

BUCKET = os.environ["MINIO_BUCKET"]

BRONZE_PATH = (
    f"s3a://{BUCKET}/bronze/prediction_requests"
)

SILVER_PATH = (
    f"s3a://{BUCKET}/silver/silver_prediction_history"
)

CLASS_NAMES = ["Low", "Medium", "High"]

EXPECTED_MODEL_ID = (
    "m-27598cb8697e4539851c53bcfef52e46"
)


# =====================================================
# 2. JSON INPUT SCHEMA
# =====================================================

INPUT_SCHEMA = StructType([

    StructField(
        "prediction_id",
        StringType(),
        True
    ),

    StructField(
        "schema_version",
        IntegerType(),
        True
    ),

    StructField(
        "predicted_at",
        StringType(),
        True
    ),

    StructField(
        "title",
        StringType(),
        True
    ),

    StructField(
        "channel_title",
        StringType(),
        True
    ),

    StructField(
        "category_name",
        StringType(),
        True
    ),

    StructField(
        "published_at",
        StringType(),
        True
    ),

    StructField(
        "predicted_tier",
        StringType(),
        True
    ),

    StructField(
        "confidence",
        DoubleType(),
        True
    ),

    StructField(
        "prob_low",
        DoubleType(),
        True
    ),

    StructField(
        "prob_medium",
        DoubleType(),
        True
    ),

    StructField(
        "prob_high",
        DoubleType(),
        True
    ),

    StructField(
        "model_id",
        StringType(),
        True
    ),

    StructField(
        "source_run_id",
        StringType(),
        True
    ),

])


# =====================================================
# 3. CREATE SPARK SESSION
# =====================================================

spark = (

    SparkSession.builder

    .appName(
        "YouTubeLakehouse-Prediction-Silver"
    )

    .master("local[2]")

    .config(
        "spark.driver.memory",
        "2g"
    )

    .config(
        "spark.executor.memory",
        "2g"
    )

    .config(
        "spark.default.parallelism",
        "2"
    )

    .config(
        "spark.sql.shuffle.partitions",
        "4"
    )

    .config(
        "spark.sql.adaptive.enabled",
        "true"
    )

    # S3A / MinIO configuration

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

    # Delta Lake configuration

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
# 4. CHECK MINIO PATH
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
# 5. READ BRONZE JSON
# =====================================================

def read_bronze():

    print("\n===== READING BRONZE PREDICTIONS =====")

    if not path_exists(BRONZE_PATH):

        raise FileNotFoundError(
            f"Bronze prediction path not found: {BRONZE_PATH}"
        )

    df = (

        spark.read

        .schema(INPUT_SCHEMA)

        .option(
            "multiLine",
            "true"
        )

        .option(
            "recursiveFileLookup",
            "true"
        )

        .json(BRONZE_PATH)

    )

    return df


# =====================================================
# 6. CLEAN AND STANDARDIZE DATA
# =====================================================

def clean_data(df):

    print("\n===== CLEANING PREDICTION DATA =====")

    text_columns = [
        "prediction_id",
        "title",
        "channel_title",
        "category_name",
        "predicted_tier",
        "model_id",
        "source_run_id",
    ]

    for column_name in text_columns:

        df = df.withColumn(
            column_name,
            trim(col(column_name))
        )

    df = (

        df

        .withColumn(
            "predicted_at",
            to_timestamp(col("predicted_at"))
        )

        .withColumn(
            "published_at",
            to_timestamp(col("published_at"))
        )

        .withColumn(
            "prediction_date",
            to_date(col("predicted_at"))
        )

        .withColumn(
            "processed_at",
            current_timestamp()
        )

    )

    return df


# =====================================================
# 7. DATA QUALITY VALIDATION
# =====================================================

def validate_data(df):

    print("\n===== VALIDATING PREDICTION DATA =====")

    required_columns = [
        "prediction_id",
        "predicted_at",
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
        "prediction_date",
    ]

    invalid_condition = lit(False)

    for column_name in required_columns:

        invalid_condition = (
            invalid_condition
            | col(column_name).isNull()
        )

    # Empty string validation

    for column_name in [
        "prediction_id",
        "title",
        "channel_title",
        "category_name",
        "model_id",
        "source_run_id",
    ]:

        invalid_condition = (
            invalid_condition
            | (col(column_name) == "")
        )

    # Valid prediction classes

    invalid_condition = (
        invalid_condition
        | (~col("predicted_tier").isin(CLASS_NAMES))
    )

    # Validate confidence and probabilities

    numeric_columns = [
        "confidence",
        "prob_low",
        "prob_medium",
        "prob_high",
    ]

    for column_name in numeric_columns:

        invalid_condition = (
            invalid_condition
            | isnan(col(column_name))
            | (col(column_name) < 0)
            | (col(column_name) > 1)
        )

    # Probabilities should sum to approximately 1.

    probability_sum = (
        col("prob_low")
        + col("prob_medium")
        + col("prob_high")
    )

    invalid_condition = (
        invalid_condition
        | (
            spark_abs(
                probability_sum - lit(1.0)
            ) > lit(0.00001)
        )
    )

    # Confidence should match the predicted class probability.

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

    invalid_condition = (
        invalid_condition
        | (
            spark_abs(
                col("confidence") - expected_confidence
            ) > lit(0.00001)
        )
    )

    invalid_df = df.filter(
        invalid_condition
    )

    invalid_count = invalid_df.count()

    if invalid_count > 0:

        print(
            f"Invalid records: {invalid_count}"
        )

        invalid_df.select(
            "prediction_id",
            "predicted_tier",
            "confidence",
            "model_id"
        ).show(20, truncate=False)

        raise ValueError(
            f"Silver validation failed: "
            f"{invalid_count} invalid records."
        )

    # Restrict to the expected model version.

    model_df = df.filter(
        col("model_id") == EXPECTED_MODEL_ID
    )

    unexpected_model_count = (
        df.count() - model_df.count()
    )

    if unexpected_model_count > 0:

        raise ValueError(
            f"Found {unexpected_model_count} records "
            "from an unexpected model ID."
        )

    print("Invalid records: 0")

    print("Unexpected model records: 0")

    return model_df


# =====================================================
# 8. DEDUPLICATE PREDICTIONS
# =====================================================

def deduplicate_data(df):

    print("\n===== DEDUPLICATING PREDICTIONS =====")

    input_count = df.count()

    window = (

        Window

        .partitionBy("prediction_id")

        .orderBy(
            col("predicted_at").desc(),
            col("processed_at").desc()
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

    output_count = result.count()

    print("Input rows:", input_count)

    print("Unique predictions:", output_count)

    print(
        "Duplicate rows removed:",
        input_count - output_count
    )

    return result


# =====================================================
# 9. WRITE SILVER DELTA - INCREMENTAL MERGE
# =====================================================

def write_silver(df):

    print("\n===== WRITING SILVER PREDICTION HISTORY =====")

    if df.rdd.isEmpty():

        raise ValueError(
            "No valid prediction records found."
        )

    columns = [

        "prediction_id",

        "schema_version",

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

        "processed_at",

    ]

    silver_df = df.select(*columns)

    if not path_exists(SILVER_PATH):

        print(
            "Silver table does not exist. Creating initial Delta table."
        )

        (

            silver_df.write

            .format("delta")

            .mode("errorifexists")

            .partitionBy("prediction_date")

            .save(SILVER_PATH)

        )

    else:

        if not DeltaTable.isDeltaTable(
            spark,
            SILVER_PATH
        ):

            raise RuntimeError(
                "Silver path exists but is not a Delta table."
            )

        print(
            "Silver Delta table exists. Running insert-only MERGE."
        )

        delta_table = DeltaTable.forPath(
            spark,
            SILVER_PATH
        )

        (

            delta_table.alias("target")

            .merge(

                silver_df.alias("source"),

                "target.prediction_id = source.prediction_id"

            )

            # Existing prediction IDs are preserved.
            # Only genuinely new predictions are inserted.

            .whenNotMatchedInsertAll()

            .execute()

        )

    print("Silver write: SUCCESS")


# =====================================================
# 10. FINAL VALIDATION
# =====================================================

def validate_silver():

    print("\n===== FINAL SILVER VALIDATION =====")

    result = (

        spark.read

        .format("delta")

        .load(SILVER_PATH)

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
        raise ValueError("Silver table is empty.")

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate prediction IDs."
        )

    if null_key_count > 0:
        raise ValueError(
            f"Found {null_key_count} null prediction IDs."
        )

    print("Silver predictions:", total)

    print("Duplicate IDs:", duplicate_count)

    print("Null IDs:", null_key_count)

    print("SILVER PREDICTION PIPELINE: SUCCESS")


# =====================================================
# 11. MAIN
# =====================================================

def main():

    spark.sparkContext.setLogLevel("WARN")

    print("\n========================================")
    print(" YOUTUBE PREDICTION SILVER PIPELINE")
    print("========================================")

    print("Bucket:", BUCKET)

    print("Bronze path:", BRONZE_PATH)

    print("Silver path:", SILVER_PATH)

    try:

        raw_df = read_bronze()

        raw_count = raw_df.count()

        print("Bronze records:", raw_count)

        if raw_count == 0:

            raise ValueError(
                "Bronze prediction data is empty."
            )

        cleaned_df = clean_data(raw_df)

        validated_df = validate_data(cleaned_df)

        unique_df = deduplicate_data(validated_df)

        write_silver(unique_df)

        validate_silver()

        print(
            "\nYOUTUBE PREDICTION SILVER: SUCCESS"
        )

    except Exception as error:

        print(
            "\nYOUTUBE PREDICTION SILVER: FAILED"
        )

        print(str(error))

        raise

    finally:

        spark.stop()


if __name__ == "__main__":

    main()
