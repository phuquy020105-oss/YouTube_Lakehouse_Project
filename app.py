import calendar
from datetime import datetime, timezone
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import isodate
import pandas as pd
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

load_dotenv()

# Regex nhận diện ký tự tiếng Việt có dấu
VN_PATTERN = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđĐ]",
    re.IGNORECASE,
)

# Từ khóa đặc thù tiếng Việt viết không dấu
VN_KEYWORDS = [
    "viet nam", "vietnam", "việt nam", "v-pop", "vpop", "vn",
    "tap", "kenh", "lien he", "dang ky", "chieu rap", "ban quyen",
    "nhac tre", "nhac che", "nhac vang", "nhac song", "remix viet", 
    "ca nhac", "loi bai hat", "karaoke viet",
    "lien quan mobile", "free fire vn", "toc chien", "dau truong chan ly", 
    "mixigaming", "cris devil gamer", "truc tiep game",
    "hai huoc", "tieu pham", "hai tet", "kem xoi", "fap tv"
]

CATEGORIES_DICT = {
    "10 - Music (Âm nhạc)": "10",
    "24 - Entertainment (Giải trí)": "24",
    "20 - Gaming (Trò chơi)": "20",
    "23 - Comedy (Hài kịch)": "23",
    "17 - Sports (Thể thao)": "17",
    "1 - Film & Animation": "1",
    "22 - People & Blogs": "22",
}

CATEGORY_NAMES = {
    "10": "Music",
    "24": "Entertainment",
    "20": "Gaming",
    "23": "Comedy",
    "17": "Sports",
    "1": "Film & Animation",
    "22": "People & Blogs",
}


def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


class CrawlerWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.is_running = True
        self.api_keys = [
            k.strip() for k in config["api_key"].split(",") if k.strip()
        ]
        self.current_key_idx = 0
        self.youtube_client = None

    def stop(self):
        self.is_running = False

    def _init_client(self):
        active_key = self.api_keys[self.current_key_idx]
        masked = active_key[:6] + "..." + active_key[-4:] if len(active_key) > 10 else "***"
        self.log_signal.emit(
            f"[*] Sử dụng API Key ({self.current_key_idx + 1}/{len(self.api_keys)}): {masked}"
        )
        self.youtube_client = build("youtube", "v3", developerKey=active_key)

    def _parse_error_reason(self, error):
        """Trích xuất mã lý do lỗi từ Google HttpError"""
        try:
            err_data = json.loads(error.content.decode("utf-8"))
            reasons = [
                item.get("reason", "")
                for item in err_data.get("error", {}).get("errors", [])
            ]
            return reasons
        except Exception:
            err_str = str(error).lower()
            return [err_str]

    def _handle_http_error(self, error):
        """
        Xử lý lỗi Quota & Rate Limit:
        Google trả về 429 hoặc rateLimitExceeded / quotaExceeded khi cạn Quota ngày
        -> Kích hoạt cơ chế đổi sang API Key tiếp theo ngay lập tức.
        """
        reasons = self._parse_error_reason(error)
        err_str = " ".join(reasons).lower() + " " + str(error).lower()

        if (
            "quotaexceeded" in err_str
            or "dailylimitexceeded" in err_str
            or "ratelimitexceeded" in err_str
            or "quota exceeded" in err_str
            or (hasattr(error, "resp") and error.resp.status == 429)
        ):
            return self._rotate_key()

        self.log_signal.emit(f"   [Lỗi API không xác định]: {error}")
        return False

    def _rotate_key(self):
        if self.current_key_idx + 1 < len(self.api_keys):
            self.current_key_idx += 1
            self.log_signal.emit(
                f"\n[!] Key hiện tại đã chạm trần Quota (429/rateLimitExceeded). Chuyển sang Key #{self.current_key_idx + 1}..."
            )
            time.sleep(1.5)
            self._init_client()
            return True
        else:
            self.log_signal.emit(
                "\n[CẢNH BÁO NGUY CẤP] Toàn bộ danh sách API Keys đều đã dùng hết hạn mức Quota trong ngày!"
            )
            self.is_running = False
            return False

    def _is_vietnamese_content(self, title, channel_title, description=""):
        full_text = f"{title} {channel_title} {description}".lower()
        if bool(VN_PATTERN.search(full_text)):
            return True
        return any(kw in full_text for kw in VN_KEYWORDS)

    def _get_video_top_comments(self, video_id, max_comments=15):
        retry_count = 0
        while self.is_running and retry_count < 3:
            try:
                request = self.youtube_client.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    order="relevance",
                    maxResults=max_comments,
                    textFormat="plainText",
                )
                response = request.execute()
                comments = []
                for item in response.get("items", []):
                    top_comment = item["snippet"]["topLevelComment"]["snippet"]
                    author = top_comment.get("authorDisplayName", "Anonymous")
                    text = (
                        top_comment.get("textDisplay", "")
                        .replace("\r\n", " ")
                        .replace("\n", " ")
                        .replace("\r", " ")
                        .strip()
                    )
                    like_count = int(top_comment.get("likeCount", 0))
                    comments.append(f"[{author} | {like_count} likes]: {text}")
                return " || ".join(comments)
            except HttpError as e:
                if e.resp.status in [403, 404]:
                    reasons = self._parse_error_reason(e)
                    if "commentsDisabled" in reasons:
                        return ""
                if self._handle_http_error(e):
                    retry_count += 1
                    continue
                return ""
            except Exception:
                return ""
        return ""

    def _get_channel_stats(self, channel_ids):
        channel_meta = {}
        unique_cids = list(set(filter(None, channel_ids)))
        for batch in chunk_list(unique_cids, 50):
            if not self.is_running:
                break
            retry_count = 0
            while self.is_running and retry_count < 3:
                try:
                    req = self.youtube_client.channels().list(
                        part="statistics", id=",".join(batch), maxResults=50
                    )
                    res = req.execute()
                    for item in res.get("items", []):
                        cid = item["id"]
                        stats = item.get("statistics", {})
                        channel_meta[cid] = {
                            "subscriber_count": int(stats.get("subscriberCount", 0)),
                            "channel_video_count": int(stats.get("videoCount", 0)),
                        }
                    time.sleep(0.1)
                    break
                except HttpError as e:
                    if self._handle_http_error(e):
                        retry_count += 1
                        continue
                    break
                except Exception as e:
                    self.log_signal.emit(f"   [!] Lỗi metadata kênh: {e}")
                    break
        return channel_meta

    def _collect_category_videos(
        self, category_id, published_after, published_before, target_count=100, top_comments_count=15
    ):
        collected_videos = []
        collected_ids = set()

        # Chiến thuật 2 Tầng:
        # Tầng 1: Quét tự nhiên theo viewCount (q=None) để giữ tính khách quan tuyệt đối của Top Views
        # Tầng 2: Chỉ kích hoạt nếu Tầng 1 hết trang mà chưa đủ target_count để bù phần thiếu
        search_phases = [
            {"q": None, "order": "viewCount", "label": "Tầng 1 (Top Views Tự Nhiên)"},
            {"q": "việt nam | vn | clip | official | nhạc | hài | tập", "order": "relevance", "label": "Tầng 2 (Bù Đắp Thiếu Hụt)"}
        ]

        for phase in search_phases:
            if len(collected_videos) >= target_count or not self.is_running:
                break

            phase_q = phase["q"]
            phase_order = phase["order"]
            next_page_token = None
            page_idx = 0
            max_pages = 10

            while len(collected_videos) < target_count and self.is_running and page_idx < max_pages:
                page_idx += 1
                raw_ids = []

                # 1. Gọi Search API
                while self.is_running:
                    try:
                        search_params = {
                            "part": "id",
                            "type": "video",
                            "videoCategoryId": category_id,
                            "regionCode": "VN",
                            "relevanceLanguage": "vi",
                            "order": phase_order,
                            "publishedAfter": published_after,
                            "publishedBefore": published_before,
                            "maxResults": 50,
                            "pageToken": next_page_token,
                        }
                        if phase_q:
                            search_params["q"] = phase_q

                        request = self.youtube_client.search().list(**search_params)
                        response = request.execute()
                        time.sleep(1.0)  # Nghỉ 1s tránh chạm trần QPM

                        for item in response.get("items", []):
                            if item["id"]["kind"] == "youtube#video":
                                vid = item["id"]["videoId"]
                                if vid not in collected_ids:
                                    raw_ids.append(vid)

                        next_page_token = response.get("nextPageToken")
                        break
                    except HttpError as e:
                        if self._handle_http_error(e):
                            continue
                        break
                    except Exception as e:
                        self.log_signal.emit(f"   [Lỗi Search API]: {e}")
                        break

                if not raw_ids:
                    break

                # 2. Chi tiết hóa và lọc nội dung tiếng Việt
                v_res = None
                while self.is_running:
                    try:
                        v_req = self.youtube_client.videos().list(
                            part="snippet,contentDetails,statistics",
                            id=",".join(raw_ids),
                        )
                        v_res = v_req.execute()
                        time.sleep(0.5)
                        break
                    except HttpError as e:
                        if self._handle_http_error(e):
                            continue
                        break
                    except Exception:
                        break

                if not v_res:
                    continue

                for item in v_res.get("items", []):
                    if len(collected_videos) >= target_count:
                        break

                    snippet = item.get("snippet", {})
                    title = snippet.get("title", "")
                    channel_title = snippet.get("channelTitle", "")
                    description = snippet.get("description", "")

                    if not self._is_vietnamese_content(title, channel_title, description):
                        continue

                    v_id = item["id"]
                    collected_ids.add(v_id)

                    stats = item.get("statistics", {})
                    details = item.get("contentDetails", {})

                    tags = " | ".join(snippet.get("tags", []))
                    # Khử sạch \r\n, \r, \n tránh lỗi vỡ dòng
                    clean_desc = (
                        description.replace("\r\n", " ")
                        .replace("\n", " ")
                        .replace("\r", " ")
                        .strip()[:500]
                    )

                    duration_iso = details.get("duration", "PT0S")
                    try:
                        duration_sec = int(isodate.parse_duration(duration_iso).total_seconds())
                    except Exception:
                        duration_sec = 0

                    video_type = "Shorts" if (0 < duration_sec <= 60) else "Long-form"
                    views = int(stats.get("viewCount", 0))
                    likes = int(stats.get("likeCount", 0))
                    comments = int(stats.get("commentCount", 0))
                    er = round(((likes + comments) / views * 100), 2) if views > 0 else 0.0

                    comments_content = self._get_video_top_comments(v_id, max_comments=top_comments_count)

                    collected_videos.append({
                        "video_id": v_id,
                        "title": title,
                        "channel_id": snippet.get("channelId", ""),
                        "channel_title": channel_title,
                        "category_id": snippet.get("categoryId", ""),
                        "category_name": CATEGORY_NAMES.get(str(snippet.get("categoryId", "")), "Entertainment"),
                        "published_at": snippet.get("publishedAt", ""),
                        "duration_sec": duration_sec,
                        "video_type": video_type,
                        "views": views,
                        "likes": likes,
                        "comments": comments,
                        "engagement_rate": er,
                        "top_comments": comments_content,
                        "thumbnail_url": snippet.get("thumbnails", {}).get("high", {}).get("url", ""),
                        "tags": tags,
                        "description": clean_desc,
                    })

                if not next_page_token:
                    break

        return collected_videos

    def run(self):
        try:
            if not self.api_keys:
                self.finished_signal.emit(False, "Chưa cung cấp YouTube API Key hợp lệ!")
                return

            self._init_client()
            start_dt = datetime.strptime(self.cfg["start_date"], "%Y-%m-%d")
            end_dt = datetime.strptime(self.cfg["end_date"], "%Y-%m-%d")

            run_timestamp = datetime.now(timezone.utc)
            batch_id = f"BATCH_{run_timestamp.strftime('%Y%m%d_%H%M%S')}"

            current_year = start_dt.year
            current_month = start_dt.month
            total_months = (
                (end_dt.year - start_dt.year) * 12
                + (end_dt.month - start_dt.month)
                + 1
            )
            processed_months = 0

            os.makedirs(self.cfg["out_dir"], exist_ok=True)
            self.log_signal.emit("=== KHỞI CHẠY BRONZE INGESTION PIPELINE ===")
            self.log_signal.emit(f"Batch ID: {batch_id}")
            self.log_signal.emit(f"Execution Timestamp (UTC): {run_timestamp.isoformat()}")

            while self.is_running:
                loop_dt = datetime(current_year, current_month, 1)
                if loop_dt > datetime(end_dt.year, end_dt.month, 1):
                    break

                _, last_day = calendar.monthrange(current_year, current_month)
                day_from = (
                    start_dt.day
                    if (
                        current_year == start_dt.year
                        and current_month == start_dt.month
                    )
                    else 1
                )
                day_to = (
                    end_dt.day
                    if (
                        current_year == end_dt.year
                        and current_month == end_dt.month
                    )
                    else last_day
                )

                pub_after = f"{current_year}-{current_month:02d}-{day_from:02d}T00:00:00Z"
                pub_before = f"{current_year}-{current_month:02d}-{day_to:02d}T23:59:59Z"

                self.log_signal.emit(
                    f"\n>>> Chu kỳ tháng: {current_month:02d}/{current_year} ({pub_after[:10]} -> {pub_before[:10]})"
                )

                for cat_id in self.cfg["categories"]:
                    if not self.is_running:
                        break

                    cat_label = CATEGORY_NAMES.get(str(cat_id), cat_id)
                    self.log_signal.emit(f"-> Quét danh mục: {cat_label} (ID: {cat_id})...")

                    data = self._collect_category_videos(
                        cat_id,
                        pub_after,
                        pub_before,
                        target_count=self.cfg["target_videos"],
                        top_comments_count=self.cfg["target_cmts"],
                    )

                    if data:
                        df = pd.DataFrame(data)

                        self.log_signal.emit(
                            f"   + Làm giàu metadata kênh ({len(df['channel_id'].unique())} kênh)..."
                        )
                        c_meta = self._get_channel_stats(df["channel_id"].tolist())
                        df["subscriber_count"] = df["channel_id"].map(
                            lambda cid: c_meta.get(cid, {}).get("subscriber_count", 0)
                        )
                        df["channel_video_count"] = df["channel_id"].map(
                            lambda cid: c_meta.get(cid, {}).get("channel_video_count", 0)
                        )

                        df["collected_at"] = run_timestamp.strftime("%Y-%m-%d %H:%M:%S")
                        df["batch_id"] = batch_id

                        base = f"youtube_category_{cat_id}_{current_year}_{current_month:02d}"
                        fmt = self.cfg["format"]

                        if "CSV" in fmt or "All" in fmt:
                            p = os.path.join(self.cfg["out_dir"], f"{base}.csv")
                            df.to_csv(p, index=False, encoding="utf-8-sig")
                            self.log_signal.emit(f"   [Đã lưu CSV] {os.path.basename(p)} ({len(df)} dòng)")

                        if "JSON" in fmt or "All" in fmt:
                            p = os.path.join(self.cfg["out_dir"], f"{base}.jsonl")
                            df.to_json(p, orient="records", lines=True, force_ascii=False)
                            self.log_signal.emit(f"   [Đã lưu JSON] {os.path.basename(p)} ({len(df)} dòng)")

                        if "Parquet" in fmt or "All" in fmt:
                            p = os.path.join(self.cfg["out_dir"], f"{base}.parquet")
                            df.to_parquet(p, index=False, engine="pyarrow")
                            self.log_signal.emit(f"   [Đã lưu Parquet] {os.path.basename(p)} ({len(df)} dòng)")
                    else:
                        self.log_signal.emit(f"   [!] Không tìm thấy dữ liệu hợp lệ cho danh mục {cat_id}.")
                    time.sleep(0.5)

                processed_months += 1
                self.progress_signal.emit(
                    int((processed_months / max(1, total_months)) * 100)
                )

                if current_month == 12:
                    current_month = 1
                    current_year += 1
                else:
                    current_month += 1
                time.sleep(1.0)

            if self.is_running:
                self.finished_signal.emit(True, f"Đã hoàn thành Ingestion đợt [{batch_id}]!")
            else:
                self.finished_signal.emit(False, "Tiến trình dừng lại do ngắt hoặc hết toàn bộ Quota.")
        except Exception as e:
            self.finished_signal.emit(False, str(e))


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YouTube Lakehouse Ingestion Engine - Data Engineering Tool")
        self.resize(1000, 720)
        self.worker = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)

        title_box = QGroupBox()
        title_vbox = QVBoxLayout()
        lbl_title = QLabel("YOUTUBE DATA INGESTION ENGINE")
        lbl_title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        lbl_sub = QLabel("Lakehouse Bronze/Raw Ingestion Pipeline | PySpark & Delta Lake Ready")
        lbl_sub.setStyleSheet("color: #888;")
        title_vbox.addWidget(lbl_title)
        title_vbox.addWidget(lbl_sub)
        title_box.setLayout(title_vbox)
        main_layout.addWidget(title_box)

        body_layout = QHBoxLayout()

        cfg_box = QGroupBox("Cấu hình Pipeline")
        cfg_layout = QVBoxLayout()

        # 1. API Keys
        cfg_layout.addWidget(QLabel("1. YouTube API v3 Keys (ngăn cách bằng dấu phẩy):"))
        self.txt_api = QLineEdit()
        self.txt_api.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_api.setPlaceholderText("Dán chuỗi các API Key ngăn cách bằng dấu phẩy...")
        env_key = os.getenv("YOUTUBE_API_KEY", "").strip()
        if env_key:
            self.txt_api.setText(env_key)
        cfg_layout.addWidget(self.txt_api)

        # 2. Thời gian
        cfg_layout.addWidget(QLabel("2. Khoảng thời gian (YYYY-MM-DD):"))
        date_h = QHBoxLayout()
        self.txt_start = QLineEdit("2019-01-01")
        self.txt_end = QLineEdit("2019-12-31")
        date_h.addWidget(self.txt_start)
        date_h.addWidget(QLabel("->"))
        date_h.addWidget(self.txt_end)
        cfg_layout.addLayout(date_h)

        # 3. Danh mục video
        cfg_layout.addWidget(QLabel("3. Chọn Danh mục Video:"))
        self.cat_checks = {}
        for name, cid in CATEGORIES_DICT.items():
            cb = QCheckBox(name)
            if cid in ["10", "24", "20", "23"]:
                cb.setChecked(True)
            self.cat_checks[cid] = cb
            cfg_layout.addWidget(cb)

        # 4. Chỉ tiêu số lượng
        cfg_layout.addWidget(QLabel("4. Chỉ tiêu số lượng:"))
        q_form = QFormLayout()
        self.txt_videos = QLineEdit("100")
        self.txt_cmts = QLineEdit("15")
        q_form.addRow("Video/Tháng/Cat:", self.txt_videos)
        q_form.addRow("Top comments/Video:", self.txt_cmts)
        cfg_layout.addLayout(q_form)

        # 5. Định dạng xuất
        cfg_layout.addWidget(QLabel("5. Định dạng & Thư mục đích:"))
        self.cb_format = QComboBox()
        self.cb_format.addItems([
            "CSV (.csv)",
            "JSON Lines (.jsonl)",
            "Parquet (.parquet)",
            "All (Cả 3 loại)",
        ])
        cfg_layout.addWidget(self.cb_format)

        dir_h = QHBoxLayout()
        self.txt_dir = QLineEdit(os.path.abspath("./youtube_raw_data"))
        btn_browse = QPushButton("Chọn...")
        btn_browse.clicked.connect(self._browse_dir)
        dir_h.addWidget(self.txt_dir)
        dir_h.addWidget(btn_browse)
        cfg_layout.addLayout(dir_h)

        cfg_box.setLayout(cfg_layout)
        body_layout.addWidget(cfg_box, stretch=1)

        # Monitor
        right_box = QGroupBox("Execution Monitor")
        right_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Courier", 11))
        right_layout.addWidget(self.txt_log)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        right_layout.addWidget(self.progress)
        right_box.setLayout(right_layout)
        body_layout.addWidget(right_box, stretch=2)

        main_layout.addLayout(body_layout)

        # Buttons
        btn_h = QHBoxLayout()
        self.btn_run = QPushButton("BẮT ĐẦU CÀO DỮ LIỆU")
        self.btn_run.setFixedHeight(40)
        self.btn_run.setStyleSheet("background-color: #0d6efd; color: white; font-weight: bold;")
        self.btn_run.clicked.connect(self._start)

        self.btn_stop = QPushButton("DỪNG LẠI")
        self.btn_stop.setFixedHeight(40)
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold;")
        self.btn_stop.clicked.connect(self._stop)

        btn_h.addWidget(self.btn_run, stretch=4)
        btn_h.addWidget(self.btn_stop, stretch=1)
        main_layout.addLayout(btn_h)

    def _browse_dir(self):
        f = QFileDialog.getExistingDirectory(self, "Chọn thư mục", os.getcwd())
        if f:
            self.txt_dir.setText(f)

    def _log(self, text):
        now = datetime.now().strftime("%H:%M:%S")
        self.txt_log.append(f"[{now}] {text}")

    def _start(self):
        api_key = self.txt_api.text().strip()
        if not api_key:
            QMessageBox.critical(self, "Lỗi", "Vui lòng nhập ít nhất một YouTube API Key hợp lệ!")
            return

        cats = [cid for cid, cb in self.cat_checks.items() if cb.isChecked()]
        if not cats:
            QMessageBox.warning(self, "Cảnh báo", "Hãy chọn ít nhất 1 danh mục!")
            return

        config = {
            "api_key": api_key,
            "start_date": self.txt_start.text().strip(),
            "end_date": self.txt_end.text().strip(),
            "categories": cats,
            "target_videos": int(self.txt_videos.text().strip() or 100),
            "target_cmts": int(self.txt_cmts.text().strip() or 15),
            "format": self.cb_format.currentText(),
            "out_dir": self.txt_dir.text().strip(),
        }

        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)
        self.txt_log.clear()

        self.worker = CrawlerWorker(config)
        self.worker.log_signal.connect(self._log)
        self.worker.progress_signal.connect(self.progress.setValue)
        self.worker.finished_signal.connect(self._finished)
        self.worker.start()

    def _stop(self):
        if self.worker:
            self.worker.stop()
            self.btn_stop.setEnabled(False)
            self._log("[Đang gửi tín hiệu dừng tới worker...]")

    def _finished(self, success, msg):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if success:
            self._log(f"\n=== {msg} ===")
            QMessageBox.information(self, "Hoàn tất", msg)
        else:
            self._log(f"\n[DỪNG/LỖI]: {msg}")
            QMessageBox.warning(self, "Thông báo", msg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())