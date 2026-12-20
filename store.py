"""Penyimpanan submission: satu file JSON per submission di config.SUBMISSIONS_DIR.

Cukup untuk MVP: semua file dibaca ke memori saat start, dan setiap perubahan
langsung ditulis ulang ke disk, jadi data tetap ada walau server restart.
Isinya data pribadi mahasiswa (nama, NIM, transkrip); foldernya di-.gitignore.
File videonya disimpan terpisah di config.VIDEOS_DIR (lihat app.py).
"""
import copy
import json
import os
import threading
import uuid
from datetime import datetime

import config

_lock = threading.Lock()
_records = {}


def now():
    """Waktu lokal ISO 8601 dengan zona, mis. 2026-10-21T02:40:00+07:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _path(submission_id):
    return os.path.join(config.SUBMISSIONS_DIR, submission_id + ".json")


def _write(record):
    # Tulis ke file sementara lalu replace, supaya file tidak setengah jadi kalau proses mati.
    tmp = _path(record["id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _path(record["id"]))


def load():
    """Baca semua submission dari disk. Job yang terputus karena restart ditandai gagal,
    karena antrean job hanya ada di memori dan tidak dilanjutkan."""
    os.makedirs(config.SUBMISSIONS_DIR, exist_ok=True)
    with _lock:
        for name in os.listdir(config.SUBMISSIONS_DIR):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(config.SUBMISSIONS_DIR, name), encoding="utf-8") as f:
                record = json.load(f)
            if record["status"] in ("queued", "processing"):
                record.update(
                    status="failed", stage=None,
                    error="Server dimulai ulang sebelum penilaian selesai",
                )
                _write(record)
            _records[record["id"]] = record


def create(student, assessment_id, question_ids):
    with _lock:
        attempt = 1 + sum(
            1 for r in _records.values()
            if r["student"]["nim"] == student["nim"] and r["assessmentId"] == assessment_id
        )
        record = {
            "id": uuid.uuid4().hex,
            "status": "queued",
            "stage": None,
            "error": None,
            "student": student,
            "assessmentId": assessment_id,
            "questionIds": question_ids,
            # {"<no soal>": "<nama file>"} di config.VIDEOS_DIR/<id>/; diisi setelah upload tersimpan.
            "videos": {},
            "attempt": attempt,
            "submittedAt": now(),
            "assessedAt": None,
            "result": None,
        }
        _records[record["id"]] = record
        _write(record)
        return copy.deepcopy(record)


def update(submission_id, **fields):
    with _lock:
        record = _records[submission_id]
        record.update(fields)
        _write(record)


def get(submission_id):
    with _lock:
        record = _records.get(submission_id)
        return copy.deepcopy(record) if record else None


def all_records():
    """Semua submission, terbaru di atas."""
    with _lock:
        records = copy.deepcopy(list(_records.values()))
    # reversed dulu: submittedAt per detik, jadi yang masuk di detik sama tetap terbaru di atas.
    return sorted(reversed(records), key=lambda r: r["submittedAt"], reverse=True)
