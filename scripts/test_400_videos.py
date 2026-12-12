#!/usr/bin/env python3
"""Run a controlled 400-video inference test against the YouTube Prediction API.

The script sends four CSV files as four batches (100 videos each), records
per-video predictions and MinIO history status, and writes auditable reports.
It intentionally does not retry failed HTTP requests automatically because a
request may have reached the API and saved history even if the client timed out.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_FILES = [
    "youtube_prediction_Comedy.csv",
    "youtube_prediction_Entertainment.csv",
    "youtube_prediction_Gaming.csv",
    "youtube_prediction_Music.csv",
]
REQUIRED_COLUMNS = {
    "video_id", "title", "channel_title", "category_name", "published_at"
}
EXPECTED_MODEL_URI = "models:/m-c62f1199f11d49ef86543acc8d05c751"
EXPECTED_SOURCE_RUN_ID = "36a42a441d7a472d802a621414522ae5"
EXPECTED_TOTAL = 400
MAX_BATCH_SIZE = 100
TIERS = ("Low", "Medium", "High")

CSV_COLUMNS = [
    "batch_id", "source_file", "source_row", "video_id", "title",
    "channel_title", "category_name", "published_at", "success",
    "prediction", "confidence", "prob_low", "prob_medium", "prob_high",
    "prediction_id", "predicted_at", "model_id", "source_run_id",
    "history_saved", "history_bucket", "history_object_key",
    "history_message", "error",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def api_get(base_url: str, path: str, timeout: int = 20) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
        return json.loads(body)


def api_post_batch(
    base_url: str, videos: list[dict[str, Any]], timeout: int
) -> tuple[dict[str, Any], float]:
    body = json.dumps({"videos": videos}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/predict/batch",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("API response is not a JSON object")
            return payload, time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:2000]}") from exc


def load_and_validate(input_dir: Path, expected_total: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ids: list[str] = []

    missing = [name for name in EXPECTED_FILES if not (input_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing input CSV(s): " + ", ".join(missing))

    for filename in EXPECTED_FILES:
        path = input_dir / filename
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or [])
            missing_columns = REQUIRED_COLUMNS - columns
            if missing_columns:
                raise ValueError(
                    f"{filename}: missing columns: {sorted(missing_columns)}"
                )

            file_rows = 0
            for source_row, raw in enumerate(reader, start=2):
                row = {key: (raw.get(key) or "").strip() for key in REQUIRED_COLUMNS}
                if not row["video_id"] or len(row["video_id"]) != 11:
                    raise ValueError(f"{filename}:{source_row}: invalid video_id")
                for field in ("title", "channel_title", "category_name", "published_at"):
                    if not row[field]:
                        raise ValueError(f"{filename}:{source_row}: empty {field}")
                try:
                    published = datetime.fromisoformat(
                        row["published_at"].replace("Z", "+00:00")
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"{filename}:{source_row}: invalid published_at"
                    ) from exc
                if published.tzinfo is None or published.utcoffset() is None:
                    raise ValueError(
                        f"{filename}:{source_row}: published_at must include timezone"
                    )

                expected_category = filename.removeprefix("youtube_prediction_").removesuffix(".csv")
                if row["category_name"] != expected_category:
                    raise ValueError(
                        f"{filename}:{source_row}: category_name={row['category_name']!r}, "
                        f"expected {expected_category!r}"
                    )

                row["_source_file"] = filename
                row["_source_row"] = source_row
                rows.append(row)
                ids.append(row["video_id"])
                file_rows += 1

            if file_rows != 100:
                raise ValueError(
                    f"{filename}: expected 100 videos, found {file_rows}"
                )

    duplicates = sorted(video_id for video_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(
            f"Duplicate video_id(s) across input files: {duplicates[:10]}"
        )
    if len(rows) != expected_total:
        raise ValueError(f"Expected {expected_total} videos, found {len(rows)}")
    return rows


def flatten_result(
    batch_id: str,
    input_row: dict[str, Any],
    result: dict[str, Any] | None,
    model: dict[str, Any] | None,
    error: str | None = None,
) -> dict[str, Any]:
    probabilities = (result or {}).get("class_probabilities") or {}
    history = (result or {}).get("history") or {}
    return {
        "batch_id": batch_id,
        "source_file": input_row["_source_file"],
        "source_row": input_row["_source_row"],
        "video_id": input_row["video_id"],
        "title": input_row["title"],
        "channel_title": input_row["channel_title"],
        "category_name": input_row["category_name"],
        "published_at": input_row["published_at"],
        "success": bool((result or {}).get("success", False)),
        "prediction": (result or {}).get("prediction"),
        "confidence": (result or {}).get("confidence"),
        "prob_low": probabilities.get("Low"),
        "prob_medium": probabilities.get("Medium"),
        "prob_high": probabilities.get("High"),
        "prediction_id": (result or {}).get("prediction_id"),
        "predicted_at": (result or {}).get("predicted_at"),
        "model_id": (model or {}).get("model_id"),
        "source_run_id": (result or {}).get("source_run_id") or (model or {}).get("source_run_id"),
        "history_saved": bool(history.get("saved", False)),
        "history_bucket": history.get("bucket"),
        "history_object_key": history.get("object_key"),
        "history_message": history.get("message"),
        "error": error or (result or {}).get("error"),
    }


def write_predictions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    batch_id: str,
    started_at: str,
    finished_at: str,
    total_seconds: float,
    rows: list[dict[str, Any]],
    batch_records: list[dict[str, Any]],
    health: dict[str, Any],
    model_info: dict[str, Any] | None,
) -> dict[str, Any]:
    succeeded = [row for row in rows if row["success"]]
    failed = [row for row in rows if not row["success"]]
    saved = [row for row in succeeded if row["history_saved"]]
    predictions = Counter(row["prediction"] for row in succeeded)
    by_category: dict[str, Any] = {}
    for category in sorted({row["category_name"] for row in rows}):
        category_rows = [row for row in rows if row["category_name"] == category]
        category_ok = [row for row in category_rows if row["success"]]
        category_saved = [row for row in category_ok if row["history_saved"]]
        by_category[category] = {
            "input": len(category_rows),
            "succeeded": len(category_ok),
            "failed": len(category_rows) - len(category_ok),
            "history_saved": len(category_saved),
            "prediction_counts": {
                tier: sum(row["prediction"] == tier for row in category_ok)
                for tier in TIERS
            },
            "mean_confidence": (
                statistics.mean(float(row["confidence"]) for row in category_ok)
                if category_ok else None
            ),
        }

    confidences = [float(row["confidence"]) for row in succeeded if row["confidence"] is not None]
    api_saved = sum(int(record.get("api_saved", 0)) for record in batch_records)
    history_saved_count = len(saved)
    return {
        "batch_id": batch_id,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "duration_seconds": round(total_seconds, 3),
        "input_videos": len(rows),
        "unique_video_ids": len({row["video_id"] for row in rows}),
        "prediction_succeeded": len(succeeded),
        "prediction_failed": len(failed),
        "history_saved": history_saved_count,
        "history_not_saved_after_success": len(succeeded) - history_saved_count,
        "api_reported_saved_total": api_saved,
        "prediction_counts": {tier: predictions.get(tier, 0) for tier in TIERS},
        "prediction_percentages_of_successful": {
            tier: round(100 * predictions.get(tier, 0) / len(succeeded), 2) if succeeded else None
            for tier in TIERS
        },
        "confidence": {
            "mean": round(statistics.mean(confidences), 6) if confidences else None,
            "median": round(statistics.median(confidences), 6) if confidences else None,
            "min": round(min(confidences), 6) if confidences else None,
            "max": round(max(confidences), 6) if confidences else None,
        },
        "by_category": by_category,
        "batches": batch_records,
        "model": {
            "model_uri": health.get("model_uri"),
            "model_id": (model_info or {}).get("model_id"),
            "source_run_id_expected": EXPECTED_SOURCE_RUN_ID,
            "model_info_response": model_info,
        },
        "history_storage": {
            "ready_at_preflight": health.get("history_storage_ready"),
            "bucket": health.get("history_bucket"),
        },
        "evaluation_note": (
            "This is an inference test on 400 input videos. The input files do not contain "
            "ground-truth engagement labels, so accuracy, precision, recall and F1 cannot "
            "be calculated from this test. Confidence is the model's predicted-class "
            "probability, not a guarantee of future video performance."
        ),
        "failed_video_ids": [row["video_id"] for row in failed],
    }


def write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Báo cáo kiểm thử Inference – 400 video YouTube",
        "",
        f"- Batch ID: `{summary['batch_id']}`",
        f"- Thời điểm bắt đầu (UTC): `{summary['started_at_utc']}`",
        f"- Thời điểm kết thúc (UTC): `{summary['finished_at_utc']}`",
        f"- Model URI: `{summary['model']['model_uri']}`",
        f"- Expected source Run ID: `{summary['model']['source_run_id_expected']}`",
        "",
        "## Tổng quan",
        "",
        "| Chỉ tiêu | Kết quả |",
        "|---|---:|",
        f"| Video đầu vào | {summary['input_videos']} |",
        f"| Dự đoán thành công | {summary['prediction_succeeded']} |",
        f"| Dự đoán thất bại | {summary['prediction_failed']} |",
        f"| Lịch sử lưu thành công vào MinIO | {summary['history_saved']} |",
        f"| Dự đoán thành công nhưng chưa lưu lịch sử | {summary['history_not_saved_after_success']} |",
        f"| Tổng thời gian xử lý (giây) | {summary['duration_seconds']} |",
        "",
        "## Phân bố nhãn dự đoán",
        "",
        "| Nhãn | Số video | Tỷ lệ trên số dự đoán thành công |",
        "|---|---:|---:|",
    ]
    for tier in TIERS:
        lines.append(
            f"| {tier} | {summary['prediction_counts'][tier]} | "
            f"{summary['prediction_percentages_of_successful'][tier]}% |"
        )
    lines.extend([
        "",
        "## Kết quả theo danh mục",
        "",
        "| Danh mục | Đầu vào | Thành công | Thất bại | Đã lưu MinIO | Low | Medium | High | Confidence TB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for category, data in summary["by_category"].items():
        mean_conf = data["mean_confidence"]
        mean_text = f"{mean_conf:.4f}" if mean_conf is not None else "N/A"
        counts = data["prediction_counts"]
        lines.append(
            f"| {category} | {data['input']} | {data['succeeded']} | {data['failed']} | "
            f"{data['history_saved']} | {counts['Low']} | {counts['Medium']} | "
            f"{counts['High']} | {mean_text} |"
        )
    lines.extend([
        "",
        "## Confidence",
        "",
        f"- Mean: {summary['confidence']['mean']}",
        f"- Median: {summary['confidence']['median']}",
        f"- Min: {summary['confidence']['min']}",
        f"- Max: {summary['confidence']['max']}",
        "",
        "## Diễn giải và giới hạn",
        "",
        summary["evaluation_note"],
        "",
        "Đây là thống kê đầu ra của model trên bộ video đầu vào, không phải đánh giá độ chính xác trên tập test có nhãn. Không diễn giải tỷ lệ Low/Medium/High hoặc confidence thành xác suất video sẽ đạt hiệu suất tương tác thực tế.",
        "",
        "## Batch execution",
        "",
        "| Batch | File | Số dòng | HTTP | API succeeded | API failed | API saved | Thời gian (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for record in summary["batches"]:
        lines.append(
            f"| {record['batch_number']} | {record['source_file']} | {record['input_count']} | "
            f"{record.get('http_status', 'N/A')} | {record.get('api_succeeded', 'N/A')} | "
            f"{record.get('api_failed', 'N/A')} | {record.get('api_saved', 'N/A')} | "
            f"{record.get('duration_seconds', 'N/A')} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def create_figures(output_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: matplotlib unavailable; figures skipped: {exc}")
        return created

    successful = [row for row in rows if row["success"]]
    counts = Counter(row["prediction"] for row in successful)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(TIERS)
    values = [counts.get(label, 0) for label in labels]
    bars = ax.bar(labels, values)
    ax.set_title("Prediction distribution – 400-video inference")
    ax.set_xlabel("Predicted engagement tier")
    ax.set_ylabel("Number of videos")
    ax.bar_label(bars)
    fig.tight_layout()
    path = figure_dir / "prediction_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(str(path))

    category_names = sorted({row["category_name"] for row in successful})
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = [0] * len(category_names)
    for tier in TIERS:
        tier_values = [
            sum(row["category_name"] == category and row["prediction"] == tier for row in successful)
            for category in category_names
        ]
        ax.bar(category_names, tier_values, bottom=bottom, label=tier)
        bottom = [b + v for b, v in zip(bottom, tier_values)]
    ax.set_title("Predicted tiers by source category")
    ax.set_xlabel("Source category")
    ax.set_ylabel("Number of videos")
    ax.legend(title="Predicted tier")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    path = figure_dir / "prediction_by_category.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    created.append(str(path))

    confidence = [float(row["confidence"]) for row in successful if row["confidence"] is not None]
    if confidence:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(confidence, bins=20, edgecolor="black")
        ax.set_title("Distribution of predicted-class confidence")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Number of videos")
        fig.tight_layout()
        path = figure_dir / "confidence_distribution.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        created.append(str(path))
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--input-dir", type=Path, default=Path("data/prediction_input"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ml/inference_400"))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--expected-total", type=int, default=EXPECTED_TOTAL)
    args = parser.parse_args()

    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        print(f"ERROR: --batch-size must be between 1 and {MAX_BATCH_SIZE}", file=sys.stderr)
        return 2

    try:
        input_rows = load_and_validate(args.input_dir, args.expected_total)
    except Exception as exc:
        print(f"INPUT VALIDATION FAILED: {exc}", file=sys.stderr)
        return 2

    print(f"INPUT VALIDATED: {len(input_rows)} videos; unique IDs; no duplicate IDs.")

    try:
        health = api_get(args.api_url, "/health")
    except Exception as exc:
        print(f"API HEALTH CHECK FAILED: {exc}", file=sys.stderr)
        return 2

    if health.get("status") != "ok" or not health.get("model_loaded"):
        print(f"API is not ready: {health}", file=sys.stderr)
        return 2
    if health.get("history_storage_ready") is not True:
        print(f"MinIO history storage is not ready: {health}", file=sys.stderr)
        return 2
    if health.get("model_uri") != EXPECTED_MODEL_URI:
        print(
            "MODEL URI MISMATCH. Expected " + EXPECTED_MODEL_URI
            + ", got " + str(health.get("model_uri")),
            file=sys.stderr,
        )
        return 2

    try:
        model_info = api_get(args.api_url, "/model-info")
    except Exception as exc:
        model_info = None
        print(f"WARNING: could not retrieve /model-info: {exc}")

    # Preserve the four input CSVs as four category-aligned requests when the
    # configured chunk size is 100. With smaller sizes, split each category.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in input_rows:
        grouped[row["_source_file"]].append(row)

    chunks: list[tuple[str, list[dict[str, Any]]]] = []
    for filename in EXPECTED_FILES:
        file_rows = grouped[filename]
        for start in range(0, len(file_rows), args.batch_size):
            chunks.append((filename, file_rows[start:start + args.batch_size]))

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir / f"batch_{batch_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "preflight_health.json", health)
    if model_info is not None:
        write_json(output_dir / "model_info.json", model_info)

    started_at = utc_now()
    overall_started = time.perf_counter()
    all_results: list[dict[str, Any]] = []
    batch_records: list[dict[str, Any]] = []

    print(f"BATCH ID: {batch_id}")
    print(f"MODEL: {health['model_uri']}")
    print(f"BATCHES: {len(chunks)} (maximum {args.batch_size} videos each)")

    for batch_number, (filename, chunk) in enumerate(chunks, start=1):
        payload_rows = []
        for row in chunk:
            payload_rows.append({
                "video_id": row["video_id"],
                "title": row["title"],
                "channel_title": row["channel_title"],
                "category_name": row["category_name"],
                "published_at": row["published_at"],
                "_row_number": row["_source_row"],
            })

        record: dict[str, Any] = {
            "batch_number": batch_number,
            "source_file": filename,
            "input_count": len(chunk),
            "started_at_utc": utc_now(),
        }
        print(f"\n[{batch_number}/{len(chunks)}] Sending {len(chunk)} videos from {filename}...")

        try:
            response, duration = api_post_batch(args.api_url, payload_rows, args.timeout)
            record.update({
                "http_status": 200,
                "duration_seconds": round(duration, 3),
                "api_total": response.get("total"),
                "api_succeeded": response.get("succeeded"),
                "api_failed": response.get("failed"),
                "api_saved": response.get("saved"),
                "model": response.get("model"),
                "note": response.get("note"),
                "request_error": None,
            })
            response_results = response.get("results")
            if not isinstance(response_results, list):
                raise ValueError("API response does not contain a results array")
            if len(response_results) != len(chunk):
                raise ValueError(
                    f"API returned {len(response_results)} results for {len(chunk)} inputs"
                )

            flattened = []
            for source, result in zip(chunk, response_results):
                if not isinstance(result, dict):
                    result = {"success": False, "error": "Malformed result item"}
                flattened.append(flatten_result(
                    batch_id, source, result, response.get("model")
                ))
            all_results.extend(flattened)
            write_json(output_dir / f"batch_{batch_number:02d}_response.json", response)
            print(
                f"  API: succeeded={record['api_succeeded']}, "
                f"failed={record['api_failed']}, saved={record['api_saved']}, "
                f"time={record['duration_seconds']}s"
            )
        except Exception as exc:
            message = str(exc)
            record.update({
                "http_status": None,
                "duration_seconds": None,
                "api_total": None,
                "api_succeeded": None,
                "api_failed": None,
                "api_saved": None,
                "request_error": message,
            })
            # No automatic retry: the server may have processed and saved a
            # request even if the client failed to receive the response.
            for source in chunk:
                all_results.append(flatten_result(
                    batch_id, source, None, None,
                    error="Batch request failed or response was unavailable: " + message,
                ))
            write_json(output_dir / f"batch_{batch_number:02d}_request_error.json", record)
            print(f"  REQUEST ERROR: {message}", file=sys.stderr)

        record["finished_at_utc"] = utc_now()
        batch_records.append(record)
        # Persist a checkpoint after every request so completed batches are not lost.
        write_predictions_csv(output_dir / "predictions_400.csv", all_results)
        write_json(output_dir / "batch_execution.json", {
            "batch_id": batch_id,
            "expected_model_uri": EXPECTED_MODEL_URI,
            "expected_source_run_id": EXPECTED_SOURCE_RUN_ID,
            "batches_completed": len(batch_records),
            "batch_records": batch_records,
        })

    total_seconds = time.perf_counter() - overall_started
    finished_at = utc_now()
    # If a malformed response caused a caught exception, keep exactly one row
    # per original input in the result output.
    if len(all_results) != len(input_rows):
        print(
            f"WARNING: output row count {len(all_results)} differs from input {len(input_rows)}",
            file=sys.stderr,
        )

    summary = summarize(
        batch_id, started_at, finished_at, total_seconds,
        all_results, batch_records, health, model_info,
    )
    summary["figure_files"] = create_figures(output_dir, all_results)
    write_json(output_dir / "prediction_summary.json", summary)
    write_markdown_report(output_dir / "prediction_report.md", summary)
    write_predictions_csv(output_dir / "predictions_400.csv", all_results)

    print("\n" + "=" * 65)
    print("INFERENCE TEST FINISHED")
    print("OUTPUT:", output_dir)
    print("INPUT:", summary["input_videos"])
    print("SUCCEEDED:", summary["prediction_succeeded"])
    print("FAILED:", summary["prediction_failed"])
    print("HISTORY SAVED:", summary["history_saved"])
    print("PREDICTIONS:", summary["prediction_counts"])
    print("TOTAL TIME (s):", summary["duration_seconds"])
    print("REPORT:", output_dir / "prediction_report.md")
    print("CSV:", output_dir / "predictions_400.csv")

    if summary["prediction_failed"] or summary["history_not_saved_after_success"]:
        print("WARNING: Review prediction_report.md and batch_execution.json.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
