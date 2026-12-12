#!/usr/bin/env python3
"""Build visual and Vietnamese report artifacts from an existing inference batch.

This script reads saved CSV/JSON files only. It does NOT call the Prediction API,
write prediction history, or rerun model inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TIERS = ("Low", "Medium", "High")
EXPECTED_MODEL_ID = "m-c62f1199f11d49ef86543acc8d05c751"
EXPECTED_RUN_ID = "36a42a441d7a472d802a621414522ae5"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def as_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def read_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "batch_id", "video_id", "category_name", "success", "prediction",
            "confidence", "prob_low", "prob_medium", "prob_high", "model_id",
            "source_run_id", "history_saved", "history_object_key", "predicted_at",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
        rows = list(reader)

    for row in rows:
        row["success_bool"] = as_bool(row["success"])
        row["history_saved_bool"] = as_bool(row["history_saved"])
        row["confidence_num"] = as_float(row["confidence"])
        for key in ("prob_low", "prob_medium", "prob_high"):
            row[key + "_num"] = as_float(row[key])
    return rows


def validate(rows: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    video_ids = [r.get("video_id", "") for r in rows]
    successful = [r for r in rows if r["success_bool"]]
    saved = [r for r in successful if r["history_saved_bool"]]
    batches = sorted({r.get("batch_id", "") for r in rows})
    model_ids = sorted({r.get("model_id", "") for r in rows if r.get("model_id")})
    run_ids = sorted({r.get("source_run_id", "") for r in rows if r.get("source_run_id")})
    bad_probability_rows = []
    for r in successful:
        probs = [r["prob_low_num"], r["prob_medium_num"], r["prob_high_num"]]
        if any(p is None for p in probs) or abs(sum(probs) - 1.0) > 0.002:
            bad_probability_rows.append(r.get("video_id"))

    category_counts = Counter(r.get("category_name", "") for r in rows)
    checks = {
        "csv_rows": len(rows),
        "unique_video_ids": len(set(video_ids)),
        "duplicate_video_ids": len(video_ids) - len(set(video_ids)),
        "successful_predictions": len(successful),
        "failed_predictions": len(rows) - len(successful),
        "history_saved": len(saved),
        "successful_but_history_not_saved": len(successful) - len(saved),
        "batch_ids": batches,
        "model_ids": model_ids,
        "source_run_ids": run_ids,
        "category_input_counts": dict(sorted(category_counts.items())),
        "probability_sum_invalid_rows": len(bad_probability_rows),
        "expected_model_id_match": model_ids == [EXPECTED_MODEL_ID],
        "expected_run_id_match": run_ids == [EXPECTED_RUN_ID],
        "summary_input_count_match": len(rows) == summary.get("input_videos"),
    }
    checks["all_checks_passed"] = (
        len(rows) == 400
        and checks["unique_video_ids"] == len(rows)
        and checks["failed_predictions"] == 0
        and checks["history_saved"] == len(rows)
        and checks["probability_sum_invalid_rows"] == 0
        and checks["expected_model_id_match"]
        and checks["expected_run_id_match"]
        and checks["summary_input_count_match"]
    )
    return checks


def build_aggregates(rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, Any]], list[float]]:
    successful = [r for r in rows if r["success_bool"]]
    overall = {tier: sum(r.get("prediction") == tier for r in successful) for tier in TIERS}
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({r.get("category_name", "Unknown") for r in rows}):
        cat_rows = [r for r in rows if r.get("category_name") == category]
        cat_ok = [r for r in cat_rows if r["success_bool"]]
        confidences = [r["confidence_num"] for r in cat_ok if r["confidence_num"] is not None]
        categories[category] = {
            "input": len(cat_rows),
            "succeeded": len(cat_ok),
            "failed": len(cat_rows) - len(cat_ok),
            "history_saved": sum(r["history_saved_bool"] for r in cat_ok),
            "prediction_counts": {tier: sum(r.get("prediction") == tier for r in cat_ok) for tier in TIERS},
            "mean_confidence": statistics.mean(confidences) if confidences else None,
        }
    confidences = [r["confidence_num"] for r in successful if r["confidence_num"] is not None]
    return overall, categories, confidences


def make_figures(output_dir: Path, rows: list[dict[str, Any]], overall: dict[str, int], categories: dict[str, dict[str, Any]], confidences: list[float]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is not available in this Python environment. "
            "Run with .venv-ml/bin/python scripts/build_inference_report.py"
        ) from exc

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # Overall predicted-class distribution.
    labels = list(TIERS)
    values = [overall[t] for t in labels]
    total = sum(values) or 1
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values)
    ax.bar_label(bars, labels=[f"{v}\n({v / total:.1%})" for v in values], padding=3)
    ax.set_title("Phân bố nhãn dự đoán – 400 video")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Số video")
    ax.set_ylim(0, max(values, default=0) * 1.18 + 1)
    fig.tight_layout()
    path = fig_dir / "prediction_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(str(path))

    # Stacked tier counts by source category.
    category_names = list(categories)
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = [0] * len(category_names)
    for tier in TIERS:
        tier_values = [categories[c]["prediction_counts"][tier] for c in category_names]
        bars = ax.bar(category_names, tier_values, bottom=bottom, label=tier)
        bottom = [b + v for b, v in zip(bottom, tier_values)]
    ax.set_title("Phân bố nhãn dự đoán theo danh mục nguồn")
    ax.set_xlabel("Danh mục video")
    ax.set_ylabel("Số video")
    ax.legend(title="Nhãn dự đoán")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    path = fig_dir / "prediction_by_category.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    created.append(str(path))

    # Confidence histogram (predicted-class probability, not accuracy).
    if confidences:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(confidences, bins=20, edgecolor="black")
        mean = statistics.mean(confidences)
        median = statistics.median(confidences)
        ax.axvline(mean, linestyle="--", label=f"Trung bình: {mean:.3f}")
        ax.axvline(median, linestyle=":", label=f"Trung vị: {median:.3f}")
        ax.set_title("Phân bố confidence của nhãn dự đoán")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Số video")
        ax.legend()
        fig.tight_layout()
        path = fig_dir / "confidence_distribution.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(str(path))

    # Mean confidence by category.
    category_conf = [(c, categories[c]["mean_confidence"]) for c in category_names]
    category_conf = [(c, v) for c, v in category_conf if v is not None]
    if category_conf:
        fig, ax = plt.subplots(figsize=(9, 5))
        names = [x[0] for x in category_conf]
        vals = [x[1] for x in category_conf]
        bars = ax.bar(names, vals)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.set_title("Confidence trung bình theo danh mục")
        ax.set_xlabel("Danh mục video")
        ax.set_ylabel("Confidence trung bình")
        fig.tight_layout()
        path = fig_dir / "confidence_by_category.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(str(path))
    return created


def write_category_csv(path: Path, categories: dict[str, dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["category", "input", "succeeded", "failed", "history_saved", "low", "medium", "high", "mean_confidence"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for category, data in categories.items():
            writer.writerow({
                "category": category,
                "input": data["input"],
                "succeeded": data["succeeded"],
                "failed": data["failed"],
                "history_saved": data["history_saved"],
                "low": data["prediction_counts"]["Low"],
                "medium": data["prediction_counts"]["Medium"],
                "high": data["prediction_counts"]["High"],
                "mean_confidence": data["mean_confidence"],
            })


def write_vietnamese_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]], checks: dict[str, Any], overall: dict[str, int], categories: dict[str, dict[str, Any]], confidences: list[float], figure_files: list[str]) -> None:
    count_success = sum(r["success_bool"] for r in rows)
    count_saved = sum(r["history_saved_bool"] for r in rows if r["success_bool"])
    percentages = {t: (overall[t] / count_success * 100 if count_success else 0) for t in TIERS}
    duration = summary.get("duration_seconds")
    avg_ms = (float(duration) * 1000 / count_success) if duration and count_success else None
    run_id = (summary.get("model") or {}).get("source_run_id_expected", EXPECTED_RUN_ID)
    model_uri = (summary.get("model") or {}).get("model_uri", f"models:/{EXPECTED_MODEL_ID}")
    batch_id = summary.get("batch_id", "N/A")

    lines = [
        "# Báo cáo kiểm thử suy luận (Inference) – 400 video YouTube",
        "",
        f"- **Batch ID:** `{batch_id}`",
        f"- **Model URI:** `{model_uri}`",
        f"- **Model ID:** `{EXPECTED_MODEL_ID}`",
        f"- **Source Run ID:** `{run_id}`",
        f"- **Thời điểm bắt đầu (UTC):** `{summary.get('started_at_utc', 'N/A')}`",
        f"- **Thời điểm kết thúc (UTC):** `{summary.get('finished_at_utc', 'N/A')}`",
        "",
        "## 1. Mục tiêu và phạm vi",
        "",
        "Đợt kiểm thử sử dụng 400 video đầu vào thuộc bốn danh mục Comedy, Entertainment, Gaming và Music. Mỗi danh mục có 100 video. Hệ thống gọi Prediction API theo bốn batch, mỗi batch 100 video, sử dụng Final Random Forest đã đăng ký trong MLflow.",
        "",
        "## 2. Kết quả thực thi",
        "",
        "| Chỉ tiêu | Kết quả |",
        "|---|---:|",
        f"| Video đầu vào | {len(rows)} |",
        f"| Dự đoán thành công | {count_success} |",
        f"| Dự đoán thất bại | {len(rows) - count_success} |",
        f"| Lịch sử lưu thành công vào MinIO theo CSV | {count_saved} |",
        f"| Dự đoán thành công nhưng chưa lưu lịch sử | {count_success - count_saved} |",
        f"| Tổng thời gian thực thi batch (giây) | {duration if duration is not None else 'N/A'} |",
        f"| Thời gian trung bình suy ra trên mỗi dự đoán (ms) | {avg_ms:.2f}" if avg_ms is not None else "| Thời gian trung bình trên mỗi dự đoán | N/A |",
        "",
        "## 3. Phân bố nhãn dự đoán",
        "",
        "| Nhãn | Số video | Tỷ lệ trên số dự đoán thành công |",
        "|---|---:|---:|",
    ]
    for tier in TIERS:
        lines.append(f"| {tier} | {overall[tier]} | {percentages[tier]:.2f}% |")
    lines.extend(["", "![Phân bố nhãn dự đoán](figures/prediction_distribution.png)", "", "## 4. Kết quả theo danh mục", "", "| Danh mục | Đầu vào | Thành công | Thất bại | Lưu MinIO | Low | Medium | High | Confidence TB |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for category, data in categories.items():
        counts = data["prediction_counts"]
        mean_conf = data["mean_confidence"]
        mean_text = f"{mean_conf:.4f}" if mean_conf is not None else "N/A"
        lines.append(f"| {category} | {data['input']} | {data['succeeded']} | {data['failed']} | {data['history_saved']} | {counts['Low']} | {counts['Medium']} | {counts['High']} | {mean_text} |")
    lines.extend(["", "![Phân bố dự đoán theo danh mục](figures/prediction_by_category.png)", "", "![Confidence trung bình theo danh mục](figures/confidence_by_category.png)", "", "## 5. Confidence", ""])
    if confidences:
        lines.extend([
            f"- **Trung bình:** {statistics.mean(confidences):.6f}",
            f"- **Trung vị:** {statistics.median(confidences):.6f}",
            f"- **Nhỏ nhất:** {min(confidences):.6f}",
            f"- **Lớn nhất:** {max(confidences):.6f}",
            "",
            "![Phân bố confidence](figures/confidence_distribution.png)",
        ])
    lines.extend([
        "",
        "## 6. Kiểm tra tính nhất quán",
        "",
        f"- Số video ID duy nhất: {checks['unique_video_ids']}.",
        f"- Số video ID trùng: {checks['duplicate_video_ids']}.",
        f"- Số dòng có tổng xác suất ba lớp không xấp xỉ 1: {checks['probability_sum_invalid_rows']}.",
        f"- Model ID khớp model dự kiến: {'Có' if checks['expected_model_id_match'] else 'Không'}.",
        f"- Source Run ID khớp Final Model: {'Có' if checks['expected_run_id_match'] else 'Không'}.",
        f"- Kết quả kiểm tra tổng thể: **{'ĐẠT' if checks['all_checks_passed'] else 'CẦN KIỂM TRA'}**.",
        "",
        "## 7. Giới hạn diễn giải",
        "",
        "Bộ dữ liệu đầu vào không có nhãn tương tác thực tế (ground truth) tại thời điểm kiểm thử. Vì vậy, đợt inference này không cung cấp cơ sở để tính Accuracy, Precision, Recall, F1-score hoặc kết luận độ chính xác trên 400 video. Các tỷ lệ Low/Medium/High mô tả đầu ra của mô hình trên chính bộ dữ liệu này. Confidence là xác suất mà mô hình gán cho lớp được dự đoán, không phải xác suất bảo đảm hiệu suất tương tác tương lai.",
        "",
        "## 8. Dữ liệu và khả năng truy xuất",
        "",
        "- **CSV chi tiết:** `predictions_400.csv`.",
        "- **JSON tổng hợp:** `prediction_summary.json`.",
        "- **Thông tin thực thi batch:** `batch_execution.json`.",
        "- **MinIO bucket:** `youtube-lakehouse`.",
        "- **Prefix lịch sử:** `bronze/prediction_requests/`.",
        f"- **Số lịch sử được ghi nhận trong CSV:** {count_saved}/{len(rows)}.",
        "",
        "Lưu ý: số bản ghi trong CSV xác nhận API trả `history.saved=true`; kiểm tra MinIO độc lập là bằng chứng bổ sung ở cấp bucket/prefix. Không nên suy ra kiểm tra độc lập theo từng object từ số lượng tổng nếu chưa đối chiếu các object key cụ thể.",
        "",
        "---",
        "Báo cáo được tạo lại từ kết quả đã lưu. Script tạo báo cáo chỉ đọc CSV/JSON hiện có, không gọi Prediction API và không tạo thêm lịch sử dự đoán.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, default=Path("reports/ml/inference_400/batch_20261212T153154Z"))
    args = parser.parse_args()
    batch_dir = args.batch_dir
    csv_path = batch_dir / "predictions_400.csv"
    summary_path = batch_dir / "prediction_summary.json"
    execution_path = batch_dir / "batch_execution.json"
    for path in (csv_path, summary_path, execution_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    rows = read_predictions(csv_path)
    summary = load_json(summary_path)
    execution = load_json(execution_path)
    checks = validate(rows, summary)
    overall, categories, confidences = build_aggregates(rows)

    category_csv = batch_dir / "category_summary.csv"
    write_category_csv(category_csv, categories)
    figure_files = make_figures(batch_dir, rows, overall, categories, confidences)
    vi_report = batch_dir / "prediction_report_vi.md"
    write_vietnamese_report(vi_report, summary, rows, checks, overall, categories, confidences, figure_files)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_id": summary.get("batch_id"),
        "source_files_read_only": [str(csv_path), str(summary_path), str(execution_path)],
        "api_called": False,
        "prediction_history_written": False,
        "batch_execution_records": len(execution.get("batch_records", [])),
        "checks": checks,
        "figures_created": figure_files,
        "outputs": [str(category_csv), str(vi_report)],
    }
    (batch_dir / "report_generation_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("REPORT BUILD COMPLETE")
    print("BATCH DIR:", batch_dir)
    print("CSV ROWS:", len(rows))
    print("UNIQUE VIDEO IDS:", checks["unique_video_ids"])
    print("PREDICTION SUCCESS:", checks["successful_predictions"])
    print("HISTORY SAVED:", checks["history_saved"])
    print("MODEL ID MATCH:", checks["expected_model_id_match"])
    print("SOURCE RUN ID MATCH:", checks["expected_run_id_match"])
    print("PROBABILITY ROW ERRORS:", checks["probability_sum_invalid_rows"])
    print("ALL CHECKS PASSED:", checks["all_checks_passed"])
    print("FIGURES:")
    for item in figure_files:
        print(" -", item)
    print("VIETNAMESE REPORT:", vi_report)
    print("CATEGORY SUMMARY:", category_csv)
    print("AUDIT:", batch_dir / "report_generation_audit.json")
    return 0 if checks["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
