"""API evaluasi pemahaman mahasiswa.

Alur mahasiswa: ambil daftar soal (GET /questions), isi data diri, pilih soal,
lalu unggah video jawaban (POST /review); frontend memantau hasilnya
(GET /review/{id}).
Alur dosen: daftar submission (GET /submissions), detailnya
(GET /submissions/{id}), dan video jawabannya (GET /submissions/{id}/videos/{no}).

Belum ada autentikasi: siapa pun yang bisa menjangkau API ini bisa membaca
data submission. Jangan buka ke internet tanpa menambahkan login.
"""
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import config
import pipeline
import rubrics
import store

app = FastAPI(title="Sistem Evaluasi Pemahaman Mahasiswa")
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=config.CORS_ORIGIN_REGEX or None,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Satu worker: detector mediapipe dipakai bersama dan pipeline berat di CPU,
# jadi job antre satu per satu. Status + hasil disimpan di store (disk).
executor = ThreadPoolExecutor(max_workers=1)
store.load()

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
# Format yang diterima frontend; ekstensi lain disimpan sebagai .mp4.
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/questions")
def questions():
    """Soal dari rubrics.py untuk dipilih mahasiswa."""
    return rubrics.public_questions()


def video_dir(submission_id):
    return os.path.join(config.VIDEOS_DIR, submission_id)


def save_upload(submission_id, question_id, file: UploadFile) -> str:
    """Simpan video ke <VIDEOS_DIR>/<id>/<no soal>.<ext>; balas nama filenya."""
    suffix = os.path.splitext(file.filename or "")[1].lower()
    name = "{}{}".format(question_id, suffix if suffix in VIDEO_TYPES else ".mp4")
    os.makedirs(video_dir(submission_id), exist_ok=True)
    with open(os.path.join(video_dir(submission_id), name), "wb") as out:
        shutil.copyfileobj(file.file, out)
    return name


def run_job(submission_id, answers, project_score):
    store.update(submission_id, status="processing")
    try:
        result = pipeline.review(
            answers, project_score,
            progress=lambda stage: store.update(submission_id, stage=stage),
        )
        store.update(submission_id, status="done", stage=None, result=result, assessedAt=store.now())
    except Exception as e:
        print("[ERROR] submission {} gagal: {}: {}".format(submission_id, type(e).__name__, e))
        store.update(submission_id, status="failed", error="{}: {}".format(type(e).__name__, e))


@app.post("/review", status_code=202)
def review(
    videos: list[UploadFile],
    question_ids: list[int] = Form(
        ..., description="Nomor soal di rubrics.py, satu per video, urutan sama dengan videos"
    ),
    student_name: str = Form(..., min_length=2, max_length=100),
    student_nim: str = Form(..., pattern=r"^[A-Za-z0-9.\-]{4,20}$"),
    student_program: str = Form(..., min_length=2, max_length=100, description="Program studi"),
    student_email: str | None = Form(None, max_length=254, pattern=EMAIL_PATTERN),
    assessment_id: str | None = Form(None, max_length=64),
    project_score: float | None = Form(None, ge=0, le=100),
):
    """Unggah data diri + video jawaban per soal yang dipilih. Balasan langsung berisi
    jobId (= id submission); hasil berformat review_result.json diambil lewat
    GET /review/{jobId} atau GET /submissions/{jobId}.
    """
    if len(question_ids) != len(videos):
        raise HTTPException(
            422,
            "Jumlah question_ids ({}) harus sama dengan jumlah videos ({})".format(
                len(question_ids), len(videos)
            ),
        )
    unknown = [q for q in question_ids if rubrics.get_question(q) is None]
    if unknown:
        raise HTTPException(422, "Soal tidak ditemukan di rubrics.py: {}".format(unknown))
    if len(set(question_ids)) != len(question_ids):
        raise HTTPException(422, "Satu soal hanya boleh punya satu video jawaban")

    student = {
        "name": " ".join(student_name.split()),
        "nim": student_nim.strip(),
        "program": " ".join(student_program.split()),
        "email": student_email.strip() if student_email else None,
    }
    if len(student["name"]) < 2 or len(student["program"]) < 2:
        raise HTTPException(422, "Nama dan program studi wajib diisi")

    record = store.create(student, assessment_id, question_ids)
    try:
        names = {q: save_upload(record["id"], q, video) for q, video in zip(question_ids, videos)}
    except OSError as e:
        shutil.rmtree(video_dir(record["id"]), ignore_errors=True)
        store.update(record["id"], status="failed", error="Video gagal disimpan: {}".format(e))
        raise HTTPException(500, "Video gagal disimpan di server")
    # Kunci JSON selalu string; frontend membaca nomor soal dari kuncinya.
    store.update(record["id"], videos={str(q): name for q, name in names.items()})
    answers = [
        {"question_id": q, "video_path": os.path.join(video_dir(record["id"]), name)}
        for q, name in names.items()
    ]
    executor.submit(run_job, record["id"], answers, project_score)
    return {"jobId": record["id"], "status": record["status"]}


def get_or_404(submission_id):
    record = store.get(submission_id)
    if record is None:
        raise HTTPException(404, "Submission tidak ditemukan")
    return record


@app.get("/review/{job_id}")
def review_status(job_id: str):
    """status: queued | processing | done | failed. stage: tahap yang sedang jalan."""
    return get_or_404(job_id)


def summarize(record):
    """Ringkasan untuk tabel dosen, tanpa transkrip dan hasil lengkap."""
    result = record["result"] or {}
    notes = result.get("notes", "")
    return {
        **{k: record[k] for k in (
            "id", "status", "stage", "error", "student", "assessmentId",
            "attempt", "submittedAt", "assessedAt",
        )},
        "decision": result.get("decision"),
        "scores": result.get("scoresOverview"),
        # pipeline menulis satu baris notes per pertanyaan yang perlu ditinjau.
        "flagCount": len([line for line in notes.split("\n") if line.strip()]),
    }


@app.get("/submissions")
def submissions():
    """Semua submission untuk dashboard dosen, terbaru di atas."""
    return [summarize(r) for r in store.all_records()]


@app.get("/submissions/{submission_id}")
def submission(submission_id: str):
    """Satu submission lengkap: data mahasiswa, status, dan hasil review."""
    record = get_or_404(submission_id)
    return {**record, "flagCount": summarize(record)["flagCount"]}


@app.get("/submissions/{submission_id}/videos/{question_id}")
def submission_video(submission_id: str, question_id: int):
    """Video jawaban satu soal. Mendukung header Range, jadi video bisa di-seek di browser."""
    record = get_or_404(submission_id)
    name = (record.get("videos") or {}).get(str(question_id))
    path = os.path.join(video_dir(submission_id), name) if name else None
    if path is None or not os.path.isfile(path):
        raise HTTPException(404, "Video untuk soal ini tidak tersimpan")
    return FileResponse(path, media_type=VIDEO_TYPES.get(os.path.splitext(name)[1], "video/mp4"))
