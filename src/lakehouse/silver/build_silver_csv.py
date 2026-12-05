import os

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    abs as spark_abs,
    coalesce,
    col,
    count as spark_count,
    current_timestamp,
    first,
    lit,
    row_number,
    sum as spark_sum,
    to_timestamp,
    trim,
    when,
)
from pyspark.storagelevel import StorageLevel


# =====================================================
# 1. CONFIGURATION
# =====================================================

BUCKET = os.environ["MINIO_BUCKET"]

BRONZE_PATH = f"s3a://{BUCKET}/bronze/youtube_csv_raw"
SILVER_VIDEO_PATH = f"s3a://{BUCKET}/silver/silver_youtube_videos"
SILVER_CHANNEL_PATH = f"s3a://{BUCKET}/silver/silver_channels"
SILVER_CATEGORY_PATH = f"s3a://{BUCKET}/silver/silver_categories"

EXPECTED_CATEGORY_IDS = {10, 20, 23, 24}

REQUIRED_COLUMNS = {
    "video_id",
    "title",
    "channel_id",
    "channel_title",
    "category_id",
    "category_name",
    "published_at",
    "duration_sec",
    "video_type",
    "views",
    "likes",
    "comments",
    "engagement_rate",
    "top_comments",
    "thumbnail_url",
    "tags",
    "description",
    "subscriber_count",
    "channel_video_count",
    "collected_at",
    "batch_id",
    "source_file",
    "source_category",
    "ingested_at",
}

NUMERIC_TYPES = {
    "duration_sec": "integer",
    "category_id": "integer",
    "views": "long",
    "likes": "long",
    "comments": "long",
    "subscriber_count": "long",
    "channel_video_count": "long",
    "engagement_rate": "double",
}


# =====================================================
# 2. CREATE SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("YouTubeLakehouse-Build-Silver-CSV")
    # Limit parallel tasks so Spark does not compete aggressively
    # with Airflow, MinIO, Trino and other Docker services for RAM.
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.default.parallelism", "2")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.hadoop.fs.s3a.endpoint", "http://minio:9000")
    .config(
        "spark.hadoop.fs.s3a.access.key",
        os.environ["MINIO_ROOT_USER"],
    )
    .config(
        "spark.hadoop.fs.s3a.secret.key",
        os.environ["MINIO_ROOT_PASSWORD"],
    )
    .config("spark.hadoop.fs.s3a.path.style.access", "true")
    .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
    .config(
        "spark.hadoop.fs.s3a.impl",
        "org.apache.hadoop.fs.s3a.S3AFileSystem",
    )
    .config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
    )
    .config(
        "spark.sql.extensions",
        "io.delta.sql.DeltaSparkSessionExtension",
    )
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
    .getOrCreate()
)


# References are initialized before the try block so they can be safely
# released in finally, including when a validation step raises an error.
source_df = None
silver_video = None


# =====================================================
# 3. MAIN SILVER PIPELINE
# =====================================================

try:
    spark.sparkContext.setLogLevel("WARN")

    print("\n========== READING BRONZE ==========")

    bronze_df = (
        spark.read
        .format("delta")
        .load(BRONZE_PATH)
    )

    # -------------------------------------------------
    # 3.1. SCHEMA VALIDATION
    # -------------------------------------------------

    print("\n========== SCHEMA VALIDATION ==========")

    missing_columns = sorted(REQUIRED_COLUMNS - set(bronze_df.columns))
    if missing_columns:
        raise ValueError(
            "Bronze schema is missing required columns: "
            + ", ".join(missing_columns)
        )

    print("Required Bronze columns: OK")

    # Trim video_id once and persist the source because it is reused by
    # several validation and transformation steps. MEMORY_AND_DISK allows
    # Spark to spill cached partitions to disk rather than requiring all
    # cached data to remain in RAM.
    source_df = (
        bronze_df
        .withColumn("video_id", trim(col("video_id")))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # -------------------------------------------------
    # 3.2. SOURCE AND VIDEO_ID VALIDATION (ONE AGGREGATION)
    # -------------------------------------------------

    print("\n========== VIDEO_ID VALIDATION ==========")

    video_id_stats = source_df.agg(
        spark_count(lit(1)).alias("bronze_count"),
        spark_sum(
            when(
                col("video_id").isNull() | (col("video_id") == ""),
                1,
            ).otherwise(0)
        ).alias("null_video_count"),
        spark_sum(
            when(
                col("video_id").isNotNull()
                & (col("video_id") != "")
                & (~col("video_id").rlike("^[A-Za-z0-9_-]{11}$")),
                1,
            ).otherwise(0)
        ).alias("invalid_video_id_count"),
    ).first()

    bronze_count = int(video_id_stats["bronze_count"] or 0)
    null_video_count = int(video_id_stats["null_video_count"] or 0)
    invalid_video_id_count = int(
        video_id_stats["invalid_video_id_count"] or 0
    )

    print("Bronze records:", bronze_count)
    print("Empty video_id:", null_video_count)
    print("Invalid video_id format:", invalid_video_id_count)

    if bronze_count == 0:
        raise ValueError("Bronze table is empty. Silver processing stopped.")

    if null_video_count > 0:
        raise ValueError(f"Found {null_video_count} empty video_id records")

    if invalid_video_id_count > 0:
        raise ValueError(
            f"Found {invalid_video_id_count} video_id values that do not "
            "match the expected 11-character YouTube ID pattern"
        )

    # -------------------------------------------------
    # 3.3. NUMERIC CONVERSION VALIDATION (ONE AGGREGATION)
    # -------------------------------------------------

    print("\n========== NUMERIC CONVERSION VALIDATION ==========")

    numeric_invalid_expressions = []
    for column_name, target_type in NUMERIC_TYPES.items():
        raw_value = trim(col(column_name))
        numeric_invalid_expressions.append(
            spark_sum(
                when(
                    col(column_name).isNotNull()
                    & (raw_value != "")
                    & col(column_name).cast(target_type).isNull(),
                    1,
                ).otherwise(0)
            ).alias(f"invalid_{column_name}")
        )

    numeric_stats = source_df.agg(*numeric_invalid_expressions).first()

    for column_name, target_type in NUMERIC_TYPES.items():
        invalid_count = int(numeric_stats[f"invalid_{column_name}"] or 0)
        print(f"{column_name}: invalid={invalid_count}")

        if invalid_count > 0:
            raise ValueError(
                f"Cannot convert {invalid_count} values in "
                f"'{column_name}' to {target_type}"
            )

    # -------------------------------------------------
    # 3.4. TYPE STANDARDIZATION AND TIMESTAMP VALIDATION
    # -------------------------------------------------

    print("\n========== STANDARDIZING DATA TYPES ==========")

    silver_video = source_df

    for column_name, target_type in NUMERIC_TYPES.items():
        silver_video = silver_video.withColumn(
            column_name,
            col(column_name).cast(target_type),
        )

    # YouTube API published_at values are ISO-8601 UTC strings.
    published_ts = coalesce(
        to_timestamp(col("published_at"), "yyyy-MM-dd'T'HH:mm:ssX"),
        to_timestamp(col("published_at"), "yyyy-MM-dd'T'HH:mm:ss.SSSX"),
    )

    # collected_at in the current CSV files uses yyyy-MM-dd HH:mm:ss.
    collected_ts = coalesce(
        to_timestamp(col("collected_at"), "yyyy-MM-dd HH:mm:ss"),
        to_timestamp(col("collected_at"), "yyyy-MM-dd'T'HH:mm:ssX"),
        to_timestamp(col("collected_at"), "yyyy-MM-dd'T'HH:mm:ss.SSSX"),
    )

    # Validate timestamp parsing in one aggregation instead of two scans.
    timestamp_stats = source_df.agg(
        spark_sum(
            when(
                col("published_at").isNotNull()
                & (trim(col("published_at")) != "")
                & published_ts.isNull(),
                1,
            ).otherwise(0)
        ).alias("invalid_published_count"),
        spark_sum(
            when(
                col("collected_at").isNotNull()
                & (trim(col("collected_at")) != "")
                & collected_ts.isNull(),
                1,
            ).otherwise(0)
        ).alias("invalid_collected_count"),
    ).first()

    invalid_published_count = int(
        timestamp_stats["invalid_published_count"] or 0
    )
    invalid_collected_count = int(
        timestamp_stats["invalid_collected_count"] or 0
    )

    print("Invalid published_at values:", invalid_published_count)
    print("Invalid collected_at values:", invalid_collected_count)

    if invalid_published_count > 0 or invalid_collected_count > 0:
        raise ValueError(
            "Found non-empty timestamp values that cannot be parsed"
        )

    silver_video = (
        silver_video
        .withColumn("published_at", published_ts)
        .withColumn("collected_at", collected_ts)
    )

    # -------------------------------------------------
    # 3.5. DEDUPLICATION
    # -------------------------------------------------

    print("\n========== CROSS-YEAR DEDUPLICATION ==========")

    # Calculate duplicate groups and removable rows in one grouped action.
    duplicate_stats = (
        source_df
        .groupBy("video_id")
        .agg(spark_count(lit(1)).alias("id_count"))
        .agg(
            spark_sum(
                when(col("id_count") > 1, 1).otherwise(0)
            ).alias("duplicate_groups"),
            spark_sum(
                when(col("id_count") > 1, col("id_count") - 1).otherwise(0)
            ).alias("duplicate_rows"),
        )
        .first()
    )

    duplicate_groups = int(duplicate_stats["duplicate_groups"] or 0)
    duplicate_rows = int(duplicate_stats["duplicate_rows"] or 0)

    print("Duplicate video_id groups:", duplicate_groups)
    print("Duplicate rows to remove:", duplicate_rows)

    # Keep the record with highest views; use latest collection time,
    # ingestion time and source file as deterministic tie-breakers.
    dedup_window = (
        Window
        .partitionBy("video_id")
        .orderBy(
            col("views").desc_nulls_last(),
            col("collected_at").desc_nulls_last(),
            col("ingested_at").desc_nulls_last(),
            col("source_file").asc_nulls_last(),
        )
    )

    silver_video = (
        silver_video
        .withColumn("_dedup_rank", row_number().over(dedup_window))
        .filter(col("_dedup_rank") == 1)
        .drop("_dedup_rank")
    )

    # Since empty IDs have already been rejected, one row per video_id means
    # the deduplicated count is the Bronze count minus duplicate extra rows.
    deduplicated_count = bronze_count - duplicate_rows
    removed_duplicate_rows = duplicate_rows

    print("Rows after deduplication:", deduplicated_count)
    print("Duplicate rows removed:", removed_duplicate_rows)

    # -------------------------------------------------
    # 3.6. DATA QUALITY FLAGS
    # -------------------------------------------------

    print("\n========== BUILDING DATA QUALITY FLAGS ==========")

    silver_video = (
        silver_video
        .withColumn(
            "is_collected_at_missing",
            col("collected_at").isNull(),
        )
        .withColumn(
            "calculated_engagement_rate",
            when(
                col("views") > 0,
                (col("likes") + col("comments")) / col("views") * 100,
            ).otherwise(None),
        )
        .withColumn(
            "is_likes_gt_views",
            when(
                col("views").isNotNull() & col("likes").isNotNull(),
                col("likes") > col("views"),
            ).otherwise(False),
        )
        .withColumn(
            "is_comments_gt_views",
            when(
                col("views").isNotNull() & col("comments").isNotNull(),
                col("comments") > col("views"),
            ).otherwise(False),
        )
        .withColumn(
            "is_engagement_rate_gt_100",
            when(
                col("engagement_rate").isNotNull(),
                col("engagement_rate") > 100,
            ).otherwise(False),
        )
        .withColumn(
            "is_zero_views_with_interactions",
            when(
                col("views") == 0,
                (coalesce(col("likes"), lit(0)) > 0)
                | (coalesce(col("comments"), lit(0)) > 0),
            ).otherwise(False),
        )
        .withColumn(
            "is_engagement_rate_mismatch",
            when(
                (col("views") > 0)
                & col("engagement_rate").isNotNull()
                & col("calculated_engagement_rate").isNotNull(),
                spark_abs(
                    col("engagement_rate")
                    - col("calculated_engagement_rate")
                ) > 0.02,
            ).otherwise(False),
        )
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    # -------------------------------------------------
    # 3.7. CATEGORY VALIDATION
    # -------------------------------------------------

    print("\n========== CATEGORY VALIDATION ==========")

    category_ids = {
        row["category_id"]
        for row in (
            silver_video
            .select("category_id")
            .distinct()
            .collect()
        )
        if row["category_id"] is not None
    }

    unexpected_categories = category_ids - EXPECTED_CATEGORY_IDS
    if unexpected_categories:
        raise ValueError(
            f"Unexpected YouTube category IDs: {sorted(unexpected_categories)}"
        )

    print("Category IDs found:", sorted(category_ids))

    # The category collection above has materialized the cached Silver
    # DataFrame. Release the source cache now to avoid keeping two cached
    # copies while the three Silver outputs are written.
    source_df.unpersist(blocking=False)
    source_df = None

    # -------------------------------------------------
    # 3.8. WRITE SILVER VIDEO
    # -------------------------------------------------

    print("\n========== WRITING SILVER VIDEOS ==========")

    (
        silver_video.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(SILVER_VIDEO_PATH)
    )

    print("Silver Videos: SUCCESS")

    # -------------------------------------------------
    # 3.9. BUILD SILVER CHANNELS
    # -------------------------------------------------

    print("\n========== BUILDING SILVER CHANNELS ==========")

    silver_channels = (
        silver_video
        .groupBy("channel_id")
        .agg(
            first("channel_title", ignorenulls=True).alias("channel_title")
        )
    )

    (
        silver_channels.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(SILVER_CHANNEL_PATH)
    )

    print("Silver Channels: SUCCESS")

    # -------------------------------------------------
    # 3.10. BUILD SILVER CATEGORIES
    # -------------------------------------------------

    print("\n========== BUILDING SILVER CATEGORIES ==========")

    silver_categories = (
        silver_video
        .groupBy("category_id")
        .agg(
            first("category_name", ignorenulls=True).alias("category_name")
        )
    )

    (
        silver_categories.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(SILVER_CATEGORY_PATH)
    )

    print("Silver Categories: SUCCESS")

    # All three Silver tables have now been written. The cached DataFrame
    # is no longer needed; release its memory before reading the Delta
    # outputs for final validation.
    silver_video.unpersist(blocking=True)
    silver_video = None

    # -------------------------------------------------
    # 3.11. FINAL VALIDATION (FEWER SPARK ACTIONS)
    # -------------------------------------------------

    print("\n========== FINAL SILVER VALIDATION ==========")

    video_result = (
        spark.read
        .format("delta")
        .load(SILVER_VIDEO_PATH)
    )

    channel_result = (
        spark.read
        .format("delta")
        .load(SILVER_CHANNEL_PATH)
    )

    category_result = (
        spark.read
        .format("delta")
        .load(SILVER_CATEGORY_PATH)
    )

    # Count all video-level quality metrics in a single table scan.
    video_metrics = video_result.agg(
        spark_count(lit(1)).alias("video_count"),
        spark_sum(
            when(col("is_collected_at_missing"), 1).otherwise(0)
        ).alias("missing_collected"),
        spark_sum(
            when(col("is_likes_gt_views"), 1).otherwise(0)
        ).alias("likes_gt_views"),
        spark_sum(
            when(col("is_comments_gt_views"), 1).otherwise(0)
        ).alias("comments_gt_views"),
        spark_sum(
            when(col("is_engagement_rate_gt_100"), 1).otherwise(0)
        ).alias("engagement_gt_100"),
        spark_sum(
            when(col("is_zero_views_with_interactions"), 1).otherwise(0)
        ).alias("zero_views_interactions"),
        spark_sum(
            when(col("is_engagement_rate_mismatch"), 1).otherwise(0)
        ).alias("formula_mismatch"),
    ).first()

    video_count = int(video_metrics["video_count"] or 0)
    missing_collected = int(video_metrics["missing_collected"] or 0)
    likes_gt_views = int(video_metrics["likes_gt_views"] or 0)
    comments_gt_views = int(video_metrics["comments_gt_views"] or 0)
    engagement_gt_100 = int(video_metrics["engagement_gt_100"] or 0)
    zero_views_interactions = int(
        video_metrics["zero_views_interactions"] or 0
    )
    formula_mismatch = int(video_metrics["formula_mismatch"] or 0)

    channel_count = channel_result.count()
    category_count = category_result.count()

    # Uniqueness is guaranteed by the row_number window in section 3.5:
    # one row is retained per video_id. The final row-count comparison below
    # verifies that the written Delta table has the expected number of rows.
    # Avoid another full groupBy shuffle here, which is redundant and costly.

    print("\n" + "=" * 60)
    print("SILVER DATA QUALITY REPORT")
    print("=" * 60)
    print("Bronze records:", bronze_count)
    print("Duplicate rows removed:", removed_duplicate_rows)
    print("Silver videos:", video_count)
    print("Silver channels:", channel_count)
    print("Silver categories:", category_count)
    print(
        "Post-dedup video_id uniqueness:",
        "PASSED (one row retained per video_id by row_number)",
    )
    print("Missing collected_at:", missing_collected)
    print("Invalid published_at:", invalid_published_count)
    print("Invalid non-empty collected_at:", invalid_collected_count)
    print("Likes > Views:", likes_gt_views)
    print("Comments > Views:", comments_gt_views)
    print("Engagement > 100%:", engagement_gt_100)
    print("Zero views with interactions:", zero_views_interactions)
    print("Engagement formula mismatch:", formula_mismatch)

    if video_count != deduplicated_count:
        raise ValueError(
            "Silver video count does not match deduplicated source count"
        )

    if category_count != len(category_ids):
        raise ValueError(
            "Silver category count does not match source category IDs"
        )

    print("\nSample Silver Videos:")
    video_result.select(
        "video_id",
        "views",
        "likes",
        "comments",
        "engagement_rate",
        "calculated_engagement_rate",
        "is_likes_gt_views",
        "is_zero_views_with_interactions",
    ).show(10, truncate=False)

    print("\n" + "=" * 60)
    print("SILVER CSV PIPELINE: SUCCESS")
    print("All Silver validation checks passed.")
    print("=" * 60)

finally:
    if silver_video is not None:
        silver_video.unpersist(blocking=False)

    if source_df is not None:
        source_df.unpersist(blocking=False)

    spark.stop()
