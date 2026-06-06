import json
import shutil
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
# ── Directories & constants ────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent
UPLOAD_DIR     = BASE_DIR / "uploads"
EXTRACTED_DIR  = BASE_DIR / "extracted_data"
DB_PATH        = BASE_DIR / "workflow.db"

OCR_IMAGE_TYPES = {"image/jpeg", "image/png"}
ALL_ALLOWED     = OCR_IMAGE_TYPES | {"image/gif", "image/webp", "application/pdf"}

for _d in (UPLOAD_DIR, EXTRACTED_DIR):
    if not _d.is_dir():
        _d.mkdir(parents=True)
# ── Lazy OCR reader (initialised once on first use) ────────────────────────────
_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader
# ── Database ───────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS uploads (
                id          TEXT PRIMARY KEY,
                filename    TEXT NOT NULL,
                filepath    TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS extracted_records (
                id          TEXT PRIMARY KEY,
                upload_id   TEXT NOT NULL,
                filename    TEXT NOT NULL,
                json_path   TEXT NOT NULL,
                records     TEXT NOT NULL,
                extracted_at TEXT NOT NULL,
                FOREIGN KEY (upload_id) REFERENCES uploads(id)
            )
        """)
        conn.commit()
        # ── OCR helpers ────────────────────────────────────────────────────────────────
def _bbox_top(item):
    """Return the mean Y coordinate of a bounding box (for row sorting)."""
    bbox = item[0]
    return float(np.mean([pt[1] for pt in bbox]))


def _bbox_left(item):
    """Return the mean X coordinate of a bounding box (for column sorting)."""
    bbox = item[0]
    return float(np.mean([pt[0] for pt in bbox]))


def _cluster_rows(ocr_results: list, y_tolerance: int = 18) -> list[list]:
    """
    Group OCR tokens into horizontal rows by proximity of their Y-centre.
    Returns a list of rows; each row is a list of tokens sorted left-to-right.
    """
    if not ocr_results:
        return []

    sorted_items = sorted(ocr_results, key=_bbox_top)
    rows: list[list] = []
    current_row: list = [sorted_items[0]]
    current_y = _bbox_top(sorted_items[0])

    for item in sorted_items[1:]:
        y = _bbox_top(item)
        if abs(y - current_y) <= y_tolerance:
            current_row.append(item)
        else:
            rows.append(sorted(current_row, key=_bbox_left))
            current_row = [item]
            current_y = y

    if current_row:
        rows.append(sorted(current_row, key=_bbox_left))

    return rows


def _rows_to_records(rows: list[list]) -> list[dict[str, Any]]:
    """
    Convert clustered rows into structured JSON records.

    Strategy
    --------
    * If the first row looks like a header (contains mostly alphabetic tokens
      with no digits that look like measurements), treat it as column names and
      map every subsequent row against those names.
    * Otherwise fall back to generic column_1 … column_N naming.
    * Each record also carries a ``_raw`` field with the un-split line text for
      easy debugging.
    """
    if not rows:
        return []

    def row_text(row):
        return [item[1].strip() for item in row if item[1].strip()]

    text_rows = [row_text(r) for r in rows]
    text_rows = [r for r in text_rows if r]  # drop empty rows

    if not text_rows:
        return []
    def _looks_like_header(tokens):
        """Heuristic: mostly alphabetic, short tokens, no pure-number tokens."""
        if not tokens:
            return False
        alpha = sum(1 for t in tokens if t.replace(" ", "").replace("_", "").replace("/", "").replace(".", "").isalpha())
        return alpha / len(tokens) >= 0.6

    if len(text_rows) > 1 and _looks_like_header(text_rows[0]):
        headers = [h.lower().replace(" ", "_") for h in text_rows[0]]
        data_rows = text_rows[1:]
    else:
        max_cols = max(len(r) for r in text_rows)
        headers = [f"column_{i + 1}" for i in range(max_cols)]
        data_rows = text_rows

    records = []
    for row in data_rows:
        record: dict[str, Any] = {}
        for i, header in enumerate(headers):
            record[header] = row[i] if i < len(row) else ""
        record["_raw"] = " | ".join(row)
        records.append(record)

    return records


def run_ocr_on_image(image_path: Path) -> list[dict[str, Any]]:
    """
    Run EasyOCR on *image_path* and return a list of structured record dicts.
    Raises RuntimeError on OCR failure.
    """
    reader = get_ocr_reader()

    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)

    results = reader.readtext(img_np, detail=1, paragraph=False)

    if not results:
        return []

    rows = _cluster_rows(results)
    records = _rows_to_records(rows)
    return records
def validate_records(records):
    validation_results = []

    for idx, record in enumerate(records):
        errors = []

        for key, value in record.items():
            if str(value).strip() == "":
                errors.append(f"{key} is empty")

        if "shift" in record:
            if str(record["shift"]).upper() not in ["A", "B", "C"]:
                errors.append("Invalid shift")

        if "quantity" in record:
            try:
                qty = int(record["quantity"])
                if qty < 0:
                    errors.append("Negative quantity")
            except:
                errors.append("Invalid quantity")

        validation_results.append({
            "row": idx + 1,
            "valid": len(errors) == 0,
            "errors": errors
        })

    return validation_results


# ── FastAPI app ──
# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Workflow Automation API",
    description="Upload images/PDFs; extract machine-shop table data via OCR.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()
    # ── GET / ──────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "AI Workflow Automation API",
        "status": "running",
        "version": "2.0.0",
    }
# ── POST /upload ───────────────────────────────────────────────────────────────
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.content_type not in ALL_ALLOWED:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {', '.join(sorted(ALL_ALLOWED))}",
        )

    upload_id   = str(uuid.uuid4())
    safe_name   = Path(file.filename).name
    stored_name = f"{upload_id}_{safe_name}"
    dest_path   = UPLOAD_DIR / stored_name

    try:
        with dest_path.open("wb") as buf:
            shutil.copyfileobj(file.file, buf)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save file: {exc}")
    finally:
        await file.close()

    uploaded_at = datetime.utcnow().isoformat()

    with get_db() as conn:
        conn.execute(
            "INSERT INTO uploads (id, filename, filepath, uploaded_at) VALUES (?, ?, ?, ?)",
            (upload_id, stored_name, str(dest_path), uploaded_at),
        )
        conn.commit()

    return JSONResponse(
        status_code=201,
        content={
            "upload_id":     upload_id,
            "filename":      stored_name,
            "original_name": file.filename,
            "uploaded_at":   uploaded_at,
        },
    )
# ── GET /uploads ───────────────────────────────────────────────────────────────
@app.get("/uploads")
def list_uploads():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, filename, filepath, uploaded_at FROM uploads ORDER BY uploaded_at DESC"
        ).fetchall()
    return {"total": len(rows), "uploads": [dict(r) for r in rows]}
# ── POST /extract ──────────────────────────────────────────────────────────────
@app.post("/extract")
async def extract_records(file: UploadFile = File(...)):
    """
    Accept a JPEG or PNG machine-shop image, run EasyOCR, parse table rows
    into structured JSON, persist to extracted_data/, and return the records.
    """
    if file.content_type not in OCR_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"OCR extraction supports JPEG and PNG only. Got: '{file.content_type}'",
        )

    upload_id   = str(uuid.uuid4())
    safe_name   = Path(file.filename).name
    stored_name = f"{upload_id}_{safe_name}"
    img_path    = UPLOAD_DIR / stored_name

    try:
        with img_path.open("wb") as buf:
            shutil.copyfileobj(file.file, buf)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save image: {exc}")
    finally:
        await file.close()

    uploaded_at = datetime.utcnow().isoformat()

    with get_db() as conn:
        conn.execute(
            "INSERT INTO uploads (id, filename, filepath, uploaded_at) VALUES (?, ?, ?, ?)",
            (upload_id, stored_name, str(img_path), uploaded_at),
        )
        conn.commit()

    try:
        records = run_ocr_on_image(img_path)
        validation = validate_records(records)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR failed: {exc}")
    json_filename = f"{upload_id}_extracted.json"
    json_path     = EXTRACTED_DIR / json_filename
    payload       = {
            "upload_id":    upload_id,
            "source_file":  stored_name,
            "extracted_at": uploaded_at,
            "records":      records,
        }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    extraction_id = str(uuid.uuid4())
    with get_db() as conn:
            conn.execute(
                """INSERT INTO extracted_records
                (id, upload_id, filename, json_path, records, extracted_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    extraction_id,
                    upload_id,
                    stored_name,
                    str(json_path),
                    json.dumps(records),
                    uploaded_at,
                ),
            )
            conn.commit()

    return {
            "status": "success",
            "records_extracted": len(records),
            "upload_id": upload_id,
            "extraction_id": extraction_id,
            "json_saved_to": str(json_path),
            "records": records,
            "validation": validation
        }
# ── GET /records ───────────────────────────────────────────────────────────────
@app.get("/records")
def list_records():
    """Return all extracted records from every prior /extract call."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT id, upload_id, filename, json_path, records, extracted_at
               FROM extracted_records
               ORDER BY extracted_at DESC"""
        ).fetchall()

    result = []
    for row in rows:
        entry = dict(row)
        try:
            entry["records"] = json.loads(entry["records"])
        except (json.JSONDecodeError, TypeError):
            pass
        result.append(entry)

    return {
        "status":  "success",
        "total":   len(result),
        "extractions": result,
    }


@app.get("/dashboard")
def dashboard():

    with get_db() as conn:

        total_uploads = conn.execute(
            "SELECT COUNT(*) FROM uploads"
        ).fetchone()[0]

        total_extractions = conn.execute(
            "SELECT COUNT(*) FROM extracted_records"
        ).fetchone()[0]

        validation_failures = 0

        rows = conn.execute(
            "SELECT records FROM extracted_records"
        ).fetchall()

        for row in rows:
            try:
                records = json.loads(row["records"])
                results = validate_records(records)

                for r in results:
                    if not r["valid"]:
                        validation_failures += 1
            except:
                pass

    return {
        "total_uploads": total_uploads,
        "total_extractions": total_extractions,
        "validation_failures": validation_failures
    }