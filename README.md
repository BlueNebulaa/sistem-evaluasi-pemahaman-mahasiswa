# Sistem Evaluasi Pemahaman Mahasiswa

Aplikasi yang menilai pemahaman mahasiswa dari rekaman video wawancara teknis.
Satu video diunggah, sistem menjalankan seluruh analisis, lalu mengembalikan satu
JSON berisi skor jawaban sekaligus indikator kecurangan.

Dibangun sebagai MVP untuk keperluan tugas kuliah.

## Apa yang dianalisis

Dari satu video, sistem menghasilkan empat kelompok informasi:

| Analisis | Isi | Sumber |
|---|---|---|
| **Transkripsi** | Teks lengkap + segmen berwaktu | audio |
| **Penilaian** | Skor 0–4 per pertanyaan + justifikasi | transkrip + LLM |
| **Non-verbal** | Kecepatan bicara, jeda, stabilitas volume, filler word | audio |
| **Deteksi kecurangan** | Arah pandangan mata, jumlah pembicara | video + audio |

## Alur pipeline

```
                         ┌─ Transkripsi ──→ Penilaian (LLM) ─┐
                         │                                   │
 video.mp4 ─→ Ekstraksi ─┼─ Analisis non-verbal ─────────────┤
                audio                                        ├─→ JSON
                          ─ Object Detection             ────┤
                                                             │
 video.mp4 ─→ Eye tracking (arah pandangan) ─────────────────┘
```

Semua node berjalan berurutan. Kalau satu node gagal, node lain tetap jalan dan
hasilnya tetap keluar — node yang gagal muncul sebagai `{"error": "..."}` di JSON.
Ini disengaja: kegagalan deteksi wajah di menit ketiga tidak boleh membatalkan
transkrip dan skor yang sudah berhasil dihitung.

## Struktur project

```
.
├── app.py                  # FastAPI — titik masuk aplikasi
├── pipeline.py             # urutan pemanggilan semua node analisis
├── config.py               # konfigurasi terpusat, dibaca dari .env
├── rubrics.py              # daftar pertanyaan yang bisa dipilih mahasiswa
├── services/
│   ├── media.py            # mp4 → wav 16kHz (ffmpeg)
│   ├── transcription.py    # speech-to-text (faster-whisper)
│   ├── penilaian.py        # penilaian jawaban (Gemini)
│   ├── nonverbal.py        # WPM, jeda, volume, filler word (librosa)
│   ├── eye_tracking.py     # arah pandangan mata (mediapipe + opencv)
│   └── object_detection.py     
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

Prinsipnya: setiap file di `services/` berisi satu analisis dan tidak tahu-menahu
soal pipeline maupun HTTP. `pipeline.py` yang merangkainya, `app.py` yang mengurus
HTTP. Menambah analisis baru cukup tambah satu file di `services/` lalu daftarkan
satu baris di `pipeline.py`.

## Prasyarat

- Docker Desktop (cara yang disarankan), **atau** Python 3.12 + ffmpeg
- API key Google Gemini — bisa diambil gratis di <https://aistudio.google.com/apikey>

## Menjalankan dengan Docker

```bash
cp .env.example .env
# buka .env, isi GEMINI_API_KEY

docker compose up --build
```

Build pertama memakan waktu cukup lama karena mengunduh mediapipe dan dependensi
audio. Setelah selesai, buka:

**<http://localhost:8000/docs>**

Halaman itu menyediakan form upload langsung dari browser — tidak perlu Postman
atau curl untuk mencoba.

Menghentikan: `Ctrl+C`, lalu `docker compose down`.

## Menjalankan tanpa Docker

```bash
python -m venv venv
venv/Scripts/activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env           # lalu isi GEMINI_API_KEY

# --host 0.0.0.0 supaya bisa diakses lewat IP LAN (mis. http://192.168.1.156:8000)
uvicorn app:app --host 0.0.0.0 --reload --timeout-keep-alive 600
```

ffmpeg harus tersedia di PATH. Cek dengan `ffmpeg -version`; kalau belum ada, di
Windows bisa lewat `winget install ffmpeg`.

## Endpoint

| Method | Path | Keterangan |
|---|---|---|
| `GET` | `/health` | Cek aplikasi hidup |
| `GET` | `/questions` | Daftar soal dari `rubrics.py`: `[{"id": 1, "question": "..."}]` |
| `POST` | `/review` | Unggah video jawaban per soal yang dipilih, balas `{"jobId"}` (202) |
| `GET` | `/review/{jobId}` | Status job + hasil berformat review_result.json saat selesai |
| `GET` | `/submissions` | Ringkasan semua submission untuk dashboard dosen (terbaru di atas) |
| `GET` | `/submissions/{id}` | Satu submission lengkap: data mahasiswa, status, hasil review |
| `GET` | `/submissions/{id}/videos/{no}` | Video jawaban untuk soal nomor `no` (mendukung `Range`, bisa di-seek) |
| `GET` | `/docs` | Dokumentasi interaktif + form upload |

Video hanya berisi jawaban mahasiswa. Teks soal diambil dari `rubrics.py`
berdasarkan `question_ids`, lalu dipakai RAG untuk mencari referensi dan menilai
jawaban terhadap soal itu.

`POST /review` (multipart/form-data):

| Field | Isi |
|---|---|
| `videos` | Satu file video per soal (boleh diulang) |
| `question_ids` | Nomor soal di `rubrics.py`, satu per video, urutan sama dengan `videos` |
| `student_name` | Nama lengkap mahasiswa (wajib) |
| `student_nim` | NIM, 4–20 huruf/angka (wajib) |
| `student_program` | Program studi (wajib) |
| `student_email` | Email (opsional) |
| `assessment_id` | Id asesmen di frontend, mis. `etika-ai` (opsional) |
| `project_score` | Opsional, 0–100. Kalau kosong, `total` = skor interview |

`GET /review/{jobId}` membalas `status` (`queued` / `processing` / `done` / `failed`),
`stage` (`extract` / `transcribe` / `score` / `integrity`), `error`, dan `result`.
Job diproses satu per satu. Setiap submission (data mahasiswa, status, hasil) disimpan
sebagai satu file JSON di `data/submissions/` (ubah lewat `SUBMISSIONS_DIR`), jadi tetap
ada setelah restart. Video jawaban disimpan di `data/videos/<id>/<no soal>.<ext>`
(ubah lewat `VIDEOS_DIR`) supaya bisa diputar di halaman review dosen. Kedua folder
berisi data pribadi dan sudah di-`.gitignore`.

Menghapus submission: hentikan backend dulu (`docker compose stop`), hapus
`data/submissions/<id>.json` dan folder `data/videos/<id>/`, lalu jalankan lagi.
Backend memuat semua submission ke memori saat start, jadi menghapus file selagi
server jalan tidak langsung terlihat di dashboard.

**Belum ada autentikasi.** Siapa pun yang bisa menjangkau port 8000 bisa membaca data
submission. Cukup untuk jaringan lokal/demo; tambahkan login sebelum dibuka ke internet.

Contoh lewat curl:

```bash
curl -X POST http://localhost:8000/review \
  -F "student_name=Andi Pratama" -F "student_nim=2201045" -F "student_program=Informatika" \
  -F "videos=@jawaban-soal-4.mp4" -F "question_ids=4" \
  -F "videos=@jawaban-soal-5.mp4" -F "question_ids=5"
# -> {"jobId": "2ba0...", "status": "queued"}

curl http://localhost:8000/review/2ba0...
```

Frontend (`ai-powered-interview-system-frontend`) membaca URL backend dari
`NEXT_PUBLIC_API_URL`; origin frontend diizinkan lewat `CORS_ORIGINS`
(default `http://localhost:3000`).

## Contoh output

Formatnya sama dengan `data/review_result.json` di frontend. Per pertanyaan:
transkrip, hasil LLM (`assesmentResult`, skor 0–100), skor rubrik 0–4 (`score`),
dan sinyal kecurangan (rasio frame 0–1).

```json
{
  "assessorProfile": { "id": 47, "name": "AI Interview Assessor", "photoUrl": "" },
  "decision": "Need Human",
  "reviewedAt": "2026-10-03 10:42:15",
  "scoresOverview": { "project": 100, "interview": 75, "total": 85 },
  "reviewChecklistResult": {
    "project": [],
    "interviews": {
      "minScore": 0,
      "maxScore": 4,
      "scores": [
        {
          "id": 101,
          "score": 3,
          "transcript": "Pohon biner adalah ...",
          "aiAssessment": {
            "assesmentResult": {
              "feedback": "...", "strengths": ["..."], "weaknesses": ["..."],
              "recommendation": "...", "score": 80
            },
            "cheatingSignals": {
              "objectDetection": {
                "total_frames": 150, "zero_face": 2, "one_face": 28, "multiple_face": 0,
                "zero_face_percent": 0.07, "one_face_percent": 0.93, "multiple_face_percent": 0.0
              },
              "eyeTracking": {
                "total_frames": 150, "frames_analyzed": 30,
                "face_detected_percent": 0.93, "invalid_ratio_percent": 0.0,
                "center_percent": 0.8, "left_percent": 0.07, "right_percent": 0.03,
                "up_percent": 0.0, "down_percent": 0.03, "unknown_percent": 0.07
              }
            }
          }
        }
      ]
    }
  },
  "notes": "Q2 lebih dari satu wajah di 14% frame"
}
```

Aturan perhitungan (bisa diubah di `config.py` / `.env`):

- `score` per pertanyaan: skor LLM 0–100 dipetakan ke 0–4 lewat `RUBRIC_BANDS`.
- `id` per pertanyaan = nomor soal di `rubrics.py`.
- `interview` = jumlah `score` / (jumlah pertanyaan × 4) × 100.
- `total` = `PROJECT_WEIGHT` × `project` + (1 − `PROJECT_WEIGHT`) × `interview` (default 0,4).
- `decision` = `Need Human` kalau ada pertanyaan yang melewati `ZERO_FACE_MAX`,
  `MULTIPLE_FACE_MAX`, atau `OFF_CENTER_MAX`, atau ada node yang gagal; selain itu `Approved`.
  Alasannya ditulis di `notes`.

## Konfigurasi

Semua diatur lewat `.env`:

| Variabel | Default | Keterangan |
|---|---|---|
| `GEMINI_API_KEY` | — | **Wajib.** Tanpa ini, node penilaian error |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model penilai |
| `WHISPER_MODEL` | `small` | `tiny` / `base` / `small` / `medium`. Makin besar makin akurat tapi makin lambat |
| `WHISPER_DEVICE` | `cpu` | Isi `cuda` kalau punya GPU NVIDIA |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8` untuk CPU, `float16` untuk GPU |
| `EYE_MAX_FRAMES` | `1000` | Batas frame yang dianalisis (lihat keterbatasan di bawah) |
| `EYE_FRAME_SKIP` | `2` | Analisis tiap N frame |

Mengubah `.env` cukup restart container, tidak perlu rebuild.

## Mengubah soal

Semua ada di `rubrics.py` sebagai list `QUESTIONS` (`no` + `question`). Tambah atau
ubah entry di situ — `GET /questions`, halaman unggah di frontend, dan penilaian RAG
otomatis mengikuti. Jangan mengubah `no` soal yang sudah pernah dijawab, karena
`no` dipakai sebagai `id` di hasil review.

## Keterbatasan yang perlu diketahui

Beberapa hal sengaja disederhanakan karena ini MVP. Pahami sebelum demo:

1. **Proses berjalan sinkron.** Satu request menunggu sampai seluruh analisis
   selesai — bisa beberapa menit untuk video panjang. Gunakan video pendek (2–3
   menit) saat demo. Untuk produksi, pola yang benar adalah antrian job dengan
   endpoint status terpisah.

2. **Eye tracking hanya menganalisis frame awal.** Dengan default
   `EYE_MAX_FRAMES=1000` dan `EYE_FRAME_SKIP=2`, pada video 30fps hanya sekitar
   **33 detik pertama** yang dianalisis. Naikkan nilainya untuk video lebih
   panjang, dengan konsekuensi waktu proses bertambah.

3. **Object detection belum diimplementasikan.** Node ini ada di rancangan awal
   (deteksi HP atau orang kedua di frame) tapi belum dikerjakan.

4. **Pemetaan jawaban ke pertanyaan dilakukan oleh LLM.** Transkrip dikirim utuh
   dan LLM yang mencari bagian mana menjawab pertanyaan mana. Sederhana dan murah,
   tapi akurasinya belum diukur. Kalau hasilnya meleset, alternatifnya memecah
   transkrip per pertanyaan lebih dulu.

5. **Belum diuji dengan video sungguhan.** Rangkaian pipeline sudah diverifikasi,
   tapi jalur end-to-end dengan file mp4 nyata belum pernah dijalankan.

## Troubleshooting

**`ffmpeg tidak ditemukan di PATH`**
Pakai Docker, atau install ffmpeg manual dan pastikan masuk PATH.

**`GEMINI_API_KEY belum diisi di .env`**
Salin `.env.example` ke `.env` lalu isi. Error ini sengaja dimunculkan sebagai
pesan jelas, bukan disamarkan jadi skor 0.

**Build Docker gagal di `mediapipe`**
Kemungkinan wheel untuk versi yang di-pin tidak tersedia di platform Anda. Ganti
pin di `requirements.txt` menjadi `mediapipe==0.10.14` lalu build ulang.

**Request timeout / koneksi putus**
Video terlalu panjang untuk mode sinkron. Perpendek videonya, atau turunkan
`WHISPER_MODEL` ke `base`.
