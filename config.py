"""Konfigurasi terpusat. Semua nilai yang mungkin di-tuning ada di sini."""
import os
from dotenv import load_dotenv

load_dotenv()

# ===== API =====
# Origin frontend yang boleh memanggil API, dipisah koma.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
# Tambahan: frontend port 3000 yang dibuka lewat IP jaringan lokal (mis. http://192.168.1.156:3000).
CORS_ORIGIN_REGEX = os.getenv(
    "CORS_ORIGIN_REGEX",
    r"http://(localhost|127\.0\.0\.1|192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}):3000",
)

# Folder penyimpanan submission (store.py). Berisi data pribadi mahasiswa.
SUBMISSIONS_DIR = os.getenv(
    "SUBMISSIONS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "submissions"),
)
# Folder video jawaban: <VIDEOS_DIR>/<id submission>/<nomor soal>.<ext>. Diputar ulang di
# halaman review dosen. Berisi wajah dan suara mahasiswa.
VIDEOS_DIR = os.getenv(
    "VIDEOS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "videos"),
)

# ===== LLM =====
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ===== Transcription =====
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# ===== Eye tracking =====
# Naikkan MAX_FRAMES untuk video panjang. Dengan FRAME_SKIP=2 dan video 30fps,
# nilai 1000 hanya menganalisis ~33 detik pertama.
EYE_MAX_FRAMES = int(os.getenv("EYE_MAX_FRAMES", "1000"))
EYE_FRAME_SKIP = int(os.getenv("EYE_FRAME_SKIP", "2"))

# ===== Audio =====
SAMPLE_RATE = 16000

# ===== Review (format review_result.json) =====
ASSESSOR_ID = int(os.getenv("ASSESSOR_ID", "47"))
ASSESSOR_NAME = os.getenv("ASSESSOR_NAME", "AI Interview Assessor")
ASSESSOR_PHOTO_URL = os.getenv("ASSESSOR_PHOTO_URL", "")

# Skor LLM 0-100 (rag/RAG.py) dipetakan ke skala rubrik 0-4 mengikuti kategori
# di system prompt: (batas bawah skor LLM, skor rubrik), dicek dari atas.
#   90+ Sangat Baik -> 4 | 70-89 Baik/Cukup -> 3 | 40-69 Kurang/Sangat Kurang -> 2
#   16-39 Salah konsep -> 1 | 0-15 Tidak menjawab -> 0
RUBRIC_MIN_SCORE = 0
RUBRIC_MAX_SCORE = 4
RUBRIC_BANDS = [(90, 4), (70, 3), (40, 2), (16, 1), (0, 0)]

# total = PROJECT_WEIGHT * project + (1 - PROJECT_WEIGHT) * interview.
# 0.4 sesuai contoh review_result.json: 0.4*100 + 0.6*75 = 85.
PROJECT_WEIGHT = float(os.getenv("PROJECT_WEIGHT", "0.4"))

# Ambang sinyal integritas (rasio frame 0-1), sama dengan integrityThresholds
# di frontend. Lewat salah satu -> decision "Need Human".
ZERO_FACE_MAX = float(os.getenv("ZERO_FACE_MAX", "0.20"))
MULTIPLE_FACE_MAX = float(os.getenv("MULTIPLE_FACE_MAX", "0.10"))
OFF_CENTER_MAX = float(os.getenv("OFF_CENTER_MAX", "0.30"))
