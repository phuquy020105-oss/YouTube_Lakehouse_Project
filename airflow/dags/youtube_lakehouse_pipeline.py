
import os
import ntpath
import posixpath
from datetime import timedelta

import pendulum

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = os.environ["PROJECT_ROOT"]

SPARK_IMAGE = "youtube-lakehouse-spark:3.5.3"

DOCKER_URL = "unix://var/run/docker.sock"

DOCKER_NETWORK = "youtube_lakehouse_default"


# =====================================================
# 2. PORTABLE HOST PATH
# WINDOWS / MACOS / LINUX
# =====================================================


def get_host_path(directory):

    # Windows
    if len(PROJECT_ROOT) >= 2 and PROJECT_ROOT[1] == ":":
        return ntpath.join(
            ntpath.normpath(PROJECT_ROOT),
            directory
        )

    # macOS / Linux
    return posixpath.normpath(
        posixpath.join(PROJECT_ROOT, directory)
    )

SRC_PATH = get_host_path("src")

DATA_PATH = get_host_path("data")


# =====================================================
# 3. MINIO ENVIRONMENT
# =====================================================

MINIO_ENV = {
    "MINIO_ROOT_USER": os.environ["MINIO_ROOT_USER"],
    "MINIO_ROOT_PASSWORD": os.environ["MINIO_ROOT_PASSWORD"],
    "MINIO_BUCKET": os.environ["MINIO_BUCKET"],
}


# =====================================================
# 4. DOCKER OPERATOR FACTORY
# =====================================================

def create_spark_task(
    task_id,
    script,
    data_read_only=True,
    timeout=7200
):

    mounts = [

        Mount(
            source=SRC_PATH,
            target="/opt/project/src",
            type="bind",
            read_only=True
        ),

        Mount(
            source=DATA_PATH,
            target="/opt/project/data",
            type="bind",
            read_only=data_read_only
        )

    ]

    return DockerOperator(

        task_id=task_id,

        image=SPARK_IMAGE,

        command=[
            "python",
            f"/opt/project/src/{script}"
        ],

        docker_url=DOCKER_URL,

        network_mode=DOCKER_NETWORK,

        mounts=mounts,

        environment=MINIO_ENV,

        mount_tmp_dir=False,

        auto_remove="success",

        force_pull=False,

        do_xcom_push=False,

        tty=False,

        execution_timeout=timedelta(
            seconds=timeout
        )

    )


# =====================================================
# 5. DEFAULT ARGUMENTS
# =====================================================

default_args = {

    "owner": "youtube-lakehouse",

    "depends_on_past": False,

    "retries": 1,

    "retry_delay": timedelta(minutes=3),

}


# =====================================================
# 6. DAG DEFINITION
# =====================================================

with DAG(

    dag_id="youtube_lakehouse_pipeline",

    description=(
        "YouTube Lakehouse Bronze Silver Gold "
        "orchestration using Spark and Docker"
    ),

    default_args=default_args,

    start_date=pendulum.datetime(
        2026, 1, 1, tz="UTC"
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    tags=[
        "youtube",
        "lakehouse",
        "spark",
        "bronze",
        "silver",
        "gold"
    ],

) as dag:

# =================================================
    # 7. LOAD DATA TO POSTGRESQL (CDC SOURCE)
    # =================================================

    load_postgres = create_spark_task(

        task_id="load_postgres_data",

        script="ingestion/batch/load_data_to_postgres.py",

        data_read_only=True,

        timeout=1800

    )
    # =================================================
    # 8. BRONZE CSV
    # =================================================

    bronze_csv = create_spark_task(

        task_id="bronze_csv_ingestion",

        script="ingestion/batch/csv_to_bronze.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 9. SILVER CSV
    # =================================================

    silver_csv = create_spark_task(

        task_id="silver_csv_processing",

        script="lakehouse/silver/build_silver_csv.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 10. GOLD STAR SCHEMA
    # =================================================

    gold = create_spark_task(

        task_id="gold_star_schema",

        script="lakehouse/gold/build_gold.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 11. BRONZE CDC
    # =================================================

    bronze_cdc = create_spark_task(

        task_id="bronze_cdc_ingestion",

        script="ingestion/streaming/kafka_to_bronze.py",

        data_read_only=False,

        timeout=3600

    )

    # =================================================
    # 12. SILVER CDC
    # =================================================

    silver_cdc = create_spark_task(

        task_id="silver_cdc_processing",

        script="lakehouse/silver/silver_cdc.py",

        data_read_only=True,

        timeout=3600

    )
    
    # =================================================
    # 13. MACHINE LEARNING (TRAIN MÔ HÌNH RANDOM FOREST)
    # =================================================

    train_ml = DockerOperator(
        task_id="train_random_forest_model",
        image="python:3.11-slim",
        command=[
            "bash",
            "-c",
            "pip install mlflow scikit-learn pandas trino boto3 && python /opt/project/src/ml/train_model.py"
        ],
        docker_url=DOCKER_URL,
        # Dùng host network để script ML vẫn kết nối được tới 'localhost' của Trino và MLflow
        network_mode="host", 
        mounts=[
            Mount(
                source=SRC_PATH,
                target="/opt/project/src",
                type="bind",
                read_only=True
            )
        ],
        environment=MINIO_ENV,
        mount_tmp_dir=False,
        auto_remove="success"
    )

    # =================================================
    # 14. TASK DEPENDENCIES (CHỈ ĐỊNH THỨ TỰ CHẠY)
    # =================================================

    # Luồng 1: Dữ liệu Batch (Xử lý xong lớp Gold thì tự động kích hoạt Train ML)
    bronze_csv >> silver_csv >> gold >> train_ml

    # Luồng 2: Dữ liệu Streaming CDC
    load_postgres >> bronze_cdc >> silver_cdc

    