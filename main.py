import os
from uuid import uuid4
from pathlib import Path
import torch
import torch.nn as nn
import cv2
from flask import Flask, render_template, request, url_for
from flask import send_from_directory

import json
from datetime import datetime
from threading import Lock

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from flask import send_file
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

torch.serialization.add_safe_globals([
    DetectionModel,
    nn.Sequential,
    nn.Conv2d,
    nn.BatchNorm2d,
    nn.SiLU,
    nn.Upsample,
    nn.MaxPool2d,
])

APP_DIR = Path(__file__).parent
UPLOAD_DIR = APP_DIR / "uploads"
RESULT_DIR = APP_DIR / "results"
MODEL_PATH = "yolov8n.pt"

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

HISTORY_PATH = APP_DIR / "history.json"
HISTORY_LOCK = Lock()

app = Flask(__name__)
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

model = YOLO(str(MODEL_PATH))

def is_allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT

def _load_history() -> list:
    if not HISTORY_PATH.exists():
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []

def _save_history(records: list) -> None:
    tmp_path = HISTORY_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, HISTORY_PATH)

def append_history_record(cow_count: int, in_filename: str, out_filename: str) -> None:
    now = datetime.now()
    record = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "cow_count": int(cow_count),
        "input_file": in_filename,
        "result_file": out_filename,
    }
    with HISTORY_LOCK:
        history = _load_history()
        history.append(record)
        _save_history(history)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", cow_count=None, result_image_url=None, error=None)

@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if not file or file.filename == "":
        return render_template("index.html", cow_count=None, result_image_url=None, error="Файл не выбран.")

    if not is_allowed(file.filename):
        return render_template(
            "index.html",
            cow_count=None,
            result_image_url=None,
            error="Неподдерживаемый формат. Разрешены: JPG, PNG, WEBP."
        )

    uid = uuid4().hex
    in_path = UPLOAD_DIR / f"{uid}{Path(file.filename).suffix.lower()}"
    file.save(in_path)

    results = model.predict(
        source=str(in_path),
        conf=0.25,
        classes=[19],
        verbose=False
    )

    r = results[0]
    cow_count = int(len(r.boxes)) if r.boxes is not None else 0

    annotated = r.plot()
    out_path = RESULT_DIR / f"{uid}_result.jpg"
    cv2.imwrite(str(out_path), annotated)

    append_history_record(
        cow_count=cow_count,
        in_filename=in_path.name,
        out_filename=out_path.name
    )

    return render_template(
        "index.html",
        cow_count=cow_count,
        result_image_url=url_for("result_file", filename=out_path.name),
        error=None
    )

@app.route("/results/<filename>")
def result_file(filename):
    return send_from_directory(RESULT_DIR, filename)

def build_history_excel(xlsx_path: Path) -> None:
    records = _load_history()

    wb = Workbook()
    ws = wb.active
    ws.title = "History"

    headers = ["date", "time", "cow_count", "input_file", "result_file"]
    ws.append(headers)

    for rec in records:
        ws.append([
            rec.get("date", ""),
            rec.get("time", ""),
            int(rec.get("cow_count", 0)),
            rec.get("input_file", ""),
            rec.get("result_file", ""),
        ])

    for col_idx, header in enumerate(headers, start=1):
        max_len = len(header)
        for row in range(2, ws.max_row + 1):
            val = ws.cell(row=row, column=col_idx).value
            if val is None:
                continue
            max_len = max(max_len, len(str(val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 2, 60)

    wb.save(xlsx_path)


@app.route("/export", methods=["GET"])
def export_history():
    out_xlsx = RESULT_DIR / "history_export.xlsx"
    with HISTORY_LOCK:
        build_history_excel(out_xlsx)

    return send_file(
        out_xlsx,
        as_attachment=True,
        download_name="history.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
