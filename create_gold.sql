CREATE SCHEMA IF NOT EXISTS hive.gold;

CREATE TABLE IF NOT EXISTS hive.gold.dim_video (
    video_id VARCHAR,
    title VARCHAR,
    channel_id VARCHAR,
    published_at TIMESTAMP
) WITH (
    format = 'DELTA',
    external_location = 's3a://youtube-lakehouse/gold/dim_video'
);

CREATE TABLE IF NOT EXISTS hive.gold.fact_video_daily (
    video_id VARCHAR,
    channel_id VARCHAR,
    category_id VARCHAR,
    collected_at TIMESTAMP,
    views BIGINT,
    likes BIGINT,
    comments BIGINT,
    engagement_rate DOUBLE
) WITH (
    format = 'DELTA',
    external_location = 's3a://youtube-lakehouse/gold/fact_video_daily'
);
