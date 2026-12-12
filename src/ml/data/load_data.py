import os

import pandas as pd


TRINO_HOST = os.getenv("TRINO_HOST", "trino")
TRINO_PORT = int(os.getenv("TRINO_PORT", "8080"))
TRINO_USER = os.getenv("TRINO_USER", "youtube-ml")
TRINO_CATALOG = os.getenv("TRINO_CATALOG", "delta")
TRINO_SCHEMA = os.getenv("TRINO_SCHEMA", "gold")


GOLD_QUERY = """
SELECT
    f.channel_id AS channel_id,
    COALESCE(v.title, '') AS title,
    COALESCE(ch.channel_title, '') AS channel_title,
    COALESCE(cat.category_name, 'Unknown') AS category_name,
    v.published_at AS published_at,
    f.engagement_rate AS engagement_rate
FROM delta.gold.fact_video_daily AS f
INNER JOIN delta.gold.dim_video AS v
    ON f.video_id = v.video_id
INNER JOIN delta.gold.dim_channel AS ch
    ON f.channel_id = ch.channel_id
INNER JOIN delta.gold.dim_category AS cat
    ON f.category_id = cat.category_id
WHERE f.channel_id IS NOT NULL
  AND f.engagement_rate IS NOT NULL
  AND f.views > 0
  AND v.published_at IS NOT NULL
"""


def fetch_gold_data() -> pd.DataFrame:
    """Load training data and channel group IDs from Trino Gold."""

    from trino.dbapi import connect

    connection = None
    cursor = None

    try:
        print("Connecting to Trino Gold...", flush=True)

        connection = connect(
            host=TRINO_HOST,
            port=TRINO_PORT,
            user=TRINO_USER,
            catalog=TRINO_CATALOG,
            schema=TRINO_SCHEMA,
            http_scheme="http",
        )

        cursor = connection.cursor()
        cursor.execute(GOLD_QUERY)

        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]
        data = pd.DataFrame(rows, columns=columns)

        if data.empty:
            raise ValueError("No training data found in Gold.")

        if data["channel_id"].isna().any():
            raise ValueError("Gold data contains NULL channel_id values.")

        print(f"Rows fetched: {len(data):,}", flush=True)
        print(
            f"Unique channels: {data['channel_id'].nunique():,}",
            flush=True,
        )

        return data

    except Exception as exc:
        raise RuntimeError(
            "Cannot retrieve training data from Trino Gold."
        ) from exc

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()
