"""Pipeline review: video jawaban per pertanyaan masuk, satu dict review keluar.

Setiap video hanya berisi jawaban mahasiswa. Teks pertanyaannya diambil dari
rubrics.py berdasarkan nomor soal yang dipilih mahasiswa.
Bentuk output mengikuti review_result.json yang dibaca frontend
(lib/review.ts di ai-powered-interview-system-frontend).

Dijalankan berurutan per tahap (semua video diekstrak, lalu semua
ditranskripsi, dst.) supaya progres bisa dilaporkan ke frontend.
Tidak ada scheduler, queue, atau DAG — untuk skala MVP, urutan pemanggilan
fungsi biasa sudah cukup.
"""
import os
from datetime import datetime
from pathlib import Path

import config
import rubrics
from services import (
    eye_movement,
    media,
    object_detection,
    transcription,
)
from rag import RAG

# Urutan tahap yang dilaporkan lewat progress(); sama dengan stage di frontend.
STAGES = ["extract", "transcribe", "score", "integrity"]

# Field yang dikirim ke frontend. Service menghitung persen 0-100,
# frontend membaca rasio 0-1.
FACE_COUNTS = ["total_frames", "zero_face", "one_face", "multiple_face"]
FACE_PERCENTS = ["zero_face_percent", "one_face_percent", "multiple_face_percent"]
GAZE_COUNTS = ["total_frames", "frames_analyzed"]
GAZE_PERCENTS = [
    "face_detected_percent", "invalid_ratio_percent", "center_percent",
    "left_percent", "right_percent", "up_percent", "down_percent", "unknown_percent",
]
OFF_CENTER = ["left_percent", "right_percent", "up_percent", "down_percent"]


def safe(name, fn, *args, **kwargs):
    """Jalankan satu node. Kalau gagal, node lain tetap jalan."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print("[WARN] node '{}' gagal: {}: {}".format(name, type(e).__name__, e))
        return {"error": "{}: {}".format(type(e).__name__, e)}


def pick(summary, counts, percents):
    return {
        **{k: summary[k] for k in counts},
        **{k: round(summary[k] / 100, 4) for k in percents},
    }


def detect_faces(video_path):
    summary = object_detection.analyze_video(Path(video_path))
    if summary is None:
        raise RuntimeError("video tidak bisa dibuka")
    return pick(summary, FACE_COUNTS, FACE_PERCENTS)


def track_eyes(video_path):
    result = eye_movement.analyze_video(Path(video_path))
    if result is None:
        raise RuntimeError("video tidak bisa dibuka")
    summary, _timeline = result
    return pick(summary, GAZE_COUNTS, GAZE_PERCENTS)


def assess(question, transcript):
    """Nilai transkrip terhadap pertanyaan yang dipilih mahasiswa."""
    if not transcript.strip():
        # Tidak ada yang bisa dinilai, jadi LLM tidak perlu dipanggil.
        return {
            "feedback": "Tidak ada jawaban yang terdeteksi dari audio.",
            "strengths": [],
            "weaknesses": ["Pertanyaan tidak dijawab"],
            "recommendation": "Jawab pertanyaan secara lisan dan pastikan mikrofon aktif.",
            "score": 0,
        }
    return RAG.asses_answer(question["question"], transcript).model_dump()


def to_rubric_score(llm_score):
    for lower, level in config.RUBRIC_BANDS:
        if llm_score >= lower:
            return level
    return config.RUBRIC_MIN_SCORE


def integrity_flags(signals):
    """Alasan pertanyaan ini perlu dicek dosen. List kosong berarti aman."""
    flags = []
    face = signals.get("objectDetection")
    if face:
        if face["zero_face_percent"] > config.ZERO_FACE_MAX:
            flags.append("wajah tak terdeteksi di {:.0%} frame".format(face["zero_face_percent"]))
        if face["multiple_face_percent"] > config.MULTIPLE_FACE_MAX:
            flags.append("lebih dari satu wajah di {:.0%} frame".format(face["multiple_face_percent"]))
    gaze = signals.get("eyeTracking")
    if gaze:
        off_center = sum(gaze[k] for k in OFF_CENTER)
        if off_center > config.OFF_CENTER_MAX:
            flags.append("pandangan di luar tengah {:.0%}".format(off_center))
    return flags


def build_item(question_id, tr, assessment, signals):
    """Satu jawaban -> (item reviewChecklistResult.interviews.scores, flags)."""
    # Pesan error ikut dicatat supaya dosen tahu penyebabnya tanpa membuka log server.
    flags = ["{} gagal ({})".format(name, result["error"]) for name, result in [
        ("transkripsi", tr),
        ("penilaian", assessment),
        ("deteksi wajah", signals["objectDetection"]),
        ("eye tracking", signals["eyeTracking"]),
    ] if "error" in result]
    # Sinyal yang gagal tidak dikirim; frontend menganggap field yang tidak ada
    # sebagai "tidak tersedia", sedangkan {"error": ...} akan terbaca sebagai NaN.
    signals = {k: v for k, v in signals.items() if "error" not in v}
    flags += integrity_flags(signals)

    item = {
        "id": question_id,
        "score": to_rubric_score(assessment.get("score", 0)),
        "transcript": tr.get("text", ""),
        "aiAssessment": {
            # Ejaan "assesmentResult" sengaja mengikuti kontrak review_result.json.
            "assesmentResult": assessment,
            "cheatingSignals": signals,
        },
    }
    return item, flags


def review(answers, project_score=None, progress=None):
    """answers: list {"question_id", "video_path"}, urut sesuai pilihan mahasiswa.

    question_id = nomor soal di rubrics.py (sudah divalidasi di app.py).
    project_score (0-100) berasal dari penilaian proyek di luar pipeline ini.
    Kalau tidak ada, total = skor interview.
    progress(stage) dipanggil di awal setiap tahap di STAGES.
    """
    progress = progress or (lambda stage: None)
    questions = [rubrics.get_question(a["question_id"]) for a in answers]

    progress("extract")
    wavs = [safe("extract_audio", media.extract_audio, a["video_path"]) for a in answers]
    try:
        progress("transcribe")
        transcripts = [
            wav if isinstance(wav, dict) else safe("transcription", transcription.transcribe, wav)
            for wav in wavs
        ]
    finally:
        for wav in wavs:
            if isinstance(wav, str) and os.path.exists(wav):
                os.unlink(wav)

    progress("score")
    assessments = [
        {"error": "tidak dinilai karena transkripsi gagal"} if "error" in tr
        else safe("assessment", assess, q, tr["text"])
        for q, tr in zip(questions, transcripts)
    ]

    progress("integrity")
    signals = [
        {
            "objectDetection": safe("object_detection", detect_faces, a["video_path"]),
            "eyeTracking": safe("eye_movement", track_eyes, a["video_path"]),
        }
        for a in answers
    ]

    scores, notes = [], []
    for no, (answer, tr, assessment, signal) in enumerate(
        zip(answers, transcripts, assessments, signals), start=1
    ):
        item, flags = build_item(answer["question_id"], tr, assessment, signal)
        scores.append(item)
        if flags:
            notes.append("Q{} {}".format(no, ", ".join(flags)))

    max_total = len(scores) * config.RUBRIC_MAX_SCORE
    interview = round(sum(s["score"] for s in scores) / max_total * 100) if max_total else 0
    if project_score is None:
        total = interview
    else:
        project_score = round(project_score)
        total = round(
            config.PROJECT_WEIGHT * project_score
            + (1 - config.PROJECT_WEIGHT) * interview
        )

    return {
        "assessorProfile": {
            "id": config.ASSESSOR_ID,
            "name": config.ASSESSOR_NAME,
            "photoUrl": config.ASSESSOR_PHOTO_URL,
        },
        # Sinyal integritas atau node yang gagal -> dosen yang memutuskan.
        "decision": "Need Human" if notes else "Approved",
        "reviewedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scoresOverview": {
            "project": project_score,
            "interview": interview,
            "total": total,
        },
        "reviewChecklistResult": {
            "project": [],
            "interviews": {
                "minScore": config.RUBRIC_MIN_SCORE,
                "maxScore": config.RUBRIC_MAX_SCORE,
                "scores": scores,
            },
        },
        "notes": "\n".join(notes),
    }
