# Sistem Evaluasi Pemahaman Mahasiswa

Backend yang menilai pemahaman mahasiswa dari video jawaban lisan (studi kasus:
mata kuliah Etika AI). Mahasiswa memilih soal dan mengunggah satu video jawaban per
soal. Sistem mentranskripsi jawaban, menilainya dengan LLM berbasis RAG, memeriksa
sinyal integritas dari video, lalu menghasilkan satu JSON hasil review untuk
ditinjau dosen.

Frontend-nya ada di `ai-powered-interview-system-frontend` (Next.js). Dibangun
sebagai MVP untuk proyek sains data.

## Apa yang dianalisis

Untuk setiap video jawaban:

| Analisis | Isi | Teknologi |
|---|---|---|
| **Transkripsi** | Teks jawaban | faster-whisper |
| **Penilaian** | Feedback, kelebihan, kekurangan, rekomendasi, skor 0–100, lalu dipetakan ke rubrik 0–4 | LLM (Ollama/OpenRouter) + RAG (Qdrant) |
| **Deteksi wajah** | Rasio frame tanpa wajah, satu wajah, lebih dari satu wajah | MediaPipe Face Detector |
| **Arah pandangan** | Rasio pandangan tengah, kiri, kanan, atas, bawah, tidak diketahui | MediaPipe Face Landmarker (posisi iris) |

Sinyal visual **tidak mengurangi skor**. Sinyal ini hanya menentukan apakah hasil
perlu ditinjau dosen (`decision: "Need Human"`).

## Alur pipeline

```
                 ┌─ extract ─→ transcribe ─→ score (RAG + LLM) ─┐
 video per soal ─┤                                              ├─→ gabung per soal ─→ JSON
                 └─ integrity: deteksi wajah + arah pandangan ──┘
```

`pipeline.py` menjalankan empat tahap secara berurutan untuk semua video:
`extract` → `transcribe` → `score` → `integrity`. Tahap yang sedang berjalan disimpan
sebagai `stage`, sehingga frontend bisa menampilkan progres.

Kalau satu node gagal, node lain tetap jalan (`safe()` di `pipeline.py`):

- Transkripsi gagal: penilaian soal itu dilewati.
- Transkrip kosong: LLM tidak dipanggil dan skornya langsung 0.
- Sinyal visual gagal: tidak dikirim ke frontend.

Setiap kegagalan dicatat di `notes` dan membuat `decision` menjadi `Need Human`.

## Struktur project

```
.
├── app.py                  # FastAPI: endpoint, validasi upload, antrean job
├── pipeline.py             # urutan tahap, penggabungan hasil, skor, decision
├── store.py                # penyimpanan submission (satu file JSON per submission)
├── config.py               # konfigurasi terpusat, dibaca dari .env
├── rubrics.py              # daftar soal yang bisa dipilih mahasiswa
├── services/
│   ├── media.py            # video → wav mono 16 kHz (ffmpeg)
│   ├── transcription.py    # speech-to-text (faster-whisper)
│   ├── object_detection.py # jumlah wajah per frame (MediaPipe Face Detector)
│   ├── eye_movement.py     # arah pandangan (MediaPipe Face Landmarker)
│   └── models/             # face_detector.tflite, face_landmarker.task
├── rag/
│   ├── RAG.py              # prompt, pemilihan LLM, asses_answer()
│   ├── schemas.py          # skema output LLM (Pydantic AssessmentResult)
│   ├── qdrant.py           # koneksi Qdrant + retrieval
│   ├── embed.py            # embedding (fastembed, multilingual MiniLM, 384 dimensi)
│   ├── reference/          # PDF sumber: Pedoman Etika KA & Modul 3 Etika dan Risiko KA
│   ├── ingesting/          # notebook ekstraksi PDF → chunk → embedding → Qdrant
│   └── chunking_etika/     # hasil chunking (jsonl)
├── data/                   # submissions/ dan videos/ (dibuat otomatis, di-.gitignore)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

Setiap file di `services/` berisi satu analisis dan tidak tahu-menahu soal pipeline
maupun HTTP. `pipeline.py` merangkainya, dan `app.py` mengurus HTTP.

## Prasyarat

- **Docker Desktop** (disarankan), **atau** Python 3.12 + ffmpeg di PATH.
- **LLM**, pilih salah satu:
  - [Ollama](https://ollama.com) di host, lalu `ollama pull qwen3.5:4b` (default), atau
  - API key [OpenRouter](https://openrouter.ai) (`LLM_PROVIDER=openrouter`).
- **Qdrant Cloud**: cluster dengan collection `interview_knowledge` yang sudah berisi
  knowledge base (lihat [Knowledge base RAG](#knowledge-base-rag)).

## Menjalankan dengan Docker

```bash
cp .env.example .env
# isi cluster_endpoint, api_qdrant_interview, dan pengaturan LLM

docker compose up --build
```

Di dalam container, `OLLAMA_BASE_URL` otomatis diarahkan ke
`http://host.docker.internal:11434`, sehingga Ollama cukup dijalankan di host.
Model Whisper dan model embedding disimpan di volume `whisper-cache`, jadi tidak
diunduh ulang setiap container dibuat ulang. Zona waktu container adalah
`Asia/Jakarta`.

Setelah jalan, buka **<http://localhost:8000/docs>** untuk dokumentasi interaktif
dan form upload.

Menghentikan: `Ctrl+C`, lalu `docker compose down`.

## Menjalankan tanpa Docker

```bash
python -m venv venv
venv/Scripts/activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cp .env.example .env           # lalu isi nilainya

# --host 0.0.0.0 supaya bisa diakses lewat IP LAN (mis. http://192.168.1.156:8000)
uvicorn app:app --host 0.0.0.0 --reload --timeout-keep-alive 600
```

ffmpeg harus tersedia di PATH. Cek dengan `ffmpeg -version`. Kalau belum ada, di
Windows bisa dipasang lewat `winget install ffmpeg`.

## Endpoint

| Method | Path | Keterangan |
|---|---|---|
| `GET` | `/health` | Cek aplikasi hidup |
| `GET` | `/questions` | Daftar soal dari `rubrics.py`: `[{"id": 1, "question": "..."}]` |
| `POST` | `/review` | Unggah data mahasiswa + video jawaban per soal; balas `{"jobId", "status"}` (202) |
| `GET` | `/review/{jobId}` | Status job + hasil review saat selesai |
| `GET` | `/submissions` | Ringkasan semua submission untuk dashboard dosen (terbaru di atas) |
| `GET` | `/submissions/{id}` | Satu submission lengkap: data mahasiswa, status, hasil review |
| `GET` | `/submissions/{id}/videos/{no}` | Video jawaban soal nomor `no` (mendukung `Range`, bisa di-seek) |
| `GET` | `/docs` | Dokumentasi interaktif + form upload |

`POST /review` (multipart/form-data):

| Field | Isi |
|---|---|
| `videos` | Satu file video per soal (boleh diulang). Format: `.mp4`, `.mov`, `.webm` |
| `question_ids` | Nomor soal di `rubrics.py`, satu per video, urutan sama dengan `videos`. Tidak boleh duplikat |
| `student_name` | Nama lengkap mahasiswa (wajib) |
| `student_nim` | NIM, 4–20 karakter huruf/angka/titik/strip (wajib) |
| `student_program` | Program studi (wajib) |
| `student_email` | Email (opsional) |
| `assessment_id` | Id asesmen di frontend, mis. `etika-ai` (opsional) |
| `project_score` | Opsional, 0–100. Kalau kosong, `total` = skor interview |

Video hanya berisi jawaban mahasiswa. Teks soal diambil dari `rubrics.py`
berdasarkan `question_ids`, lalu dipakai untuk retrieval RAG dan penilaian.

### Status job

Request `POST /review` langsung dibalas dengan `jobId`. Pemrosesan berjalan di
latar belakang dengan **satu worker**, sehingga job diproses satu per satu.

- `status`: `queued` → `processing` → `done` / `failed`
- `stage` (selama `processing`): `extract` → `transcribe` → `score` → `integrity`
- `result`: hasil review (lihat [Contoh output](#contoh-output)) saat `done`
- `error`: pesan kesalahan saat `failed`

Contoh lewat curl:

```bash
curl -X POST http://localhost:8000/review \
  -F "student_name=Andi Pratama" -F "student_nim=2201045" -F "student_program=Sains Data" \
  -F "videos=@jawaban-soal-4.mp4" -F "question_ids=4" \
  -F "videos=@jawaban-soal-5.mp4" -F "question_ids=5"
# -> {"jobId": "2ba0...", "status": "queued"}

curl http://localhost:8000/review/2ba0...
```

### Penyimpanan

- Submission (data mahasiswa, status, hasil): `data/submissions/<id>.json`, bisa
  diubah lewat `SUBMISSIONS_DIR`. File ditulis atomik (`.tmp` lalu replace).
- Video jawaban: `data/videos/<id>/<no soal>.<ext>`, bisa diubah lewat `VIDEOS_DIR`.
  Video ini diputar ulang di halaman review dosen.
- Semua submission dimuat ke memori saat server start. Job yang masih `queued` atau
  `processing` saat server mati ditandai `failed`, karena antrean hanya ada di memori.

Menghapus submission: hentikan backend dulu, hapus `data/submissions/<id>.json` dan
folder `data/videos/<id>/`, lalu jalankan lagi.

Kedua folder berisi **data pribadi** mahasiswa (nama, NIM, wajah, suara, transkrip)
dan sudah di-`.gitignore`. Jangan di-commit atau dibagikan.

## Contoh output

Formatnya mengikuti kontrak `review_result.json` milik frontend. Ejaan
`assesmentResult` sengaja dipertahankan sesuai kontrak tersebut.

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
          "id": 1,
          "score": 3,
          "transcript": "Kecerdasan artifisial generatif adalah ...",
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

Field `*_percent` berisi rasio 0–1, meskipun namanya "percent".

### Aturan perhitungan

Nilai-nilai berikut bisa diubah di `config.py` atau `.env`:

- **`score` per soal**: skor LLM 0–100 dipetakan ke rubrik 0–4 lewat `RUBRIC_BANDS`:
  ≥90 → 4, 70–89 → 3, 40–69 → 2, 16–39 → 1, 0–15 → 0.
- **`id` per soal** = nomor soal di `rubrics.py`.
- **`interview`** = jumlah `score` / (jumlah soal × 4) × 100.
- **`total`** = `PROJECT_WEIGHT` × `project` + (1 − `PROJECT_WEIGHT`) × `interview`
  (default bobot proyek 0,4).
- **`decision`** = `Need Human` kalau ada node yang gagal, atau ada soal yang melewati
  salah satu ambang berikut. Selain itu `Approved`.
  - `ZERO_FACE_MAX` (0,20): rasio frame tanpa wajah
  - `MULTIPLE_FACE_MAX` (0,10): rasio frame dengan lebih dari satu wajah
  - `OFF_CENTER_MAX` (0,30): kiri + kanan + atas + bawah

  Alasannya ditulis di `notes`, satu baris per soal.

Ambang ini disamakan dengan `integrityThresholds` di frontend. Kalau salah satunya
diubah, ubah juga yang lain.

## Penilaian dengan RAG

Untuk setiap soal, `rag/RAG.py` menjalankan langkah berikut:

1. Teks soal di-embed dengan `paraphrase-multilingual-MiniLM-L12-v2` (fastembed).
2. `RAG_TOP_K` chunk teratas (default 3) diambil dari collection Qdrant
   `interview_knowledge` (cosine similarity).
3. Soal, transkrip, dan referensi dikirim ke LLM bersama rubrik di system prompt.
4. Output LLM dipaksa mengikuti skema `AssessmentResult` (structured output). Field
   `score` diletakkan paling akhir agar model menganalisis dulu sebelum memberi angka.

`LLM_TEMPERATURE=0` dipakai supaya jawaban yang sama mendapat skor yang konsisten.
Panggilan LLM dicoba ulang sampai 4 kali kalau gagal.

### Knowledge base RAG

Sumbernya ada di `rag/reference/`, yaitu *Pedoman Etika Kecerdasan Artifisial* dan
*Modul 3 Etika dan Risiko Kecerdasan Artifisial*. Proses ekstraksi PDF, chunking per
bab/subbab, embedding, dan unggah ke Qdrant ada di
`rag/ingesting/extract_chunk_embed_load.ipynb`. Hasil chunking tersimpan di
`rag/chunking_etika/`.

Langkah ini cukup dijalankan sekali per cluster Qdrant. Saat start, `rag/qdrant.py`
hanya membuat collection kosong kalau belum ada. Isinya tidak diisi otomatis.

## Mengubah soal

Semua soal ada di `rubrics.py` sebagai list `QUESTIONS` (`no` + `question`). Tambah
atau ubah entry di situ, maka `GET /questions`, halaman unggah di frontend, dan
penilaian RAG otomatis mengikuti. Jangan mengubah `no` soal yang sudah pernah
dijawab, karena `no` dipakai sebagai `id` di hasil review.

Kalau soal baru membahas materi di luar dua dokumen referensi, tambahkan juga
materinya ke knowledge base.

## Konfigurasi

Semua diatur lewat `.env` (contoh lengkap di `.env.example`):

| Variabel | Default | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` atau `openrouter` |
| `LLM_TEMPERATURE` | `0` | Temperature LLM penilai |
| `RAG_TOP_K` | `3` | Jumlah referensi yang diambil dari Qdrant |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Model Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Di Docker ditimpa ke `host.docker.internal` |
| `OLLAMA_NUM_CTX` | `8192` | Panjang konteks. Kalau terlalu kecil, prompt terpotong tanpa error |
| `OLLAMA_REASONING` | `false` | Mode thinking Qwen3: lebih lambat, untuk perbandingan kualitas |
| `OPENROUTER_API_KEY` | — | Wajib kalau `LLM_PROVIDER=openrouter` |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | Model OpenRouter |
| `cluster_endpoint` | — | **Wajib.** URL cluster Qdrant Cloud |
| `api_qdrant_interview` | — | **Wajib.** API key Qdrant |
| `QDRANT_PORT` | `443` | Port REST Qdrant. 443 lolos firewall kampus/kantor |
| `WHISPER_MODEL` | `small` | `tiny` / `base` / `small` / `medium`. Makin besar makin akurat tapi makin lambat |
| `WHISPER_DEVICE` | `cpu` | Isi `cuda` kalau punya GPU NVIDIA |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8` untuk CPU, `float16` untuk GPU |
| `PROJECT_WEIGHT` | `0.4` | Bobot skor proyek di `total` |
| `ZERO_FACE_MAX` | `0.20` | Ambang rasio frame tanpa wajah |
| `MULTIPLE_FACE_MAX` | `0.10` | Ambang rasio frame dengan lebih dari satu wajah |
| `OFF_CENTER_MAX` | `0.30` | Ambang rasio pandangan di luar tengah |
| `SAVE_DEBUG_FRAMES` | `true` | Simpan frame contoh ke `results/`. **Set `false`** untuk API (berisi wajah mahasiswa) |
| `ASSESSOR_ID` / `ASSESSOR_NAME` / `ASSESSOR_PHOTO_URL` | `47` / `AI Interview Assessor` / kosong | Isi `assessorProfile` |
| `CORS_ORIGINS` | `http://localhost:3000` | Origin frontend, dipisah koma |
| `CORS_ORIGIN_REGEX` | localhost & IP LAN port 3000 | Origin tambahan berbasis regex |
| `SUBMISSIONS_DIR` / `VIDEOS_DIR` | `data/submissions` / `data/videos` | Lokasi penyimpanan |

Setelah mengubah `.env`, cukup restart container. Tidak perlu rebuild.

Frontend membaca URL backend dari `NEXT_PUBLIC_API_URL`.

## Keterbatasan

Beberapa hal sengaja disederhanakan karena ini MVP:

1. **Belum ada autentikasi.** Siapa pun yang bisa menjangkau port 8000 bisa membaca
   data dan video submission. Cukup untuk jaringan lokal/demo; tambahkan login sebelum
   dibuka ke internet.
2. **Antrean job hanya di memori, dengan satu worker.** Job diproses satu per satu,
   dan job yang belum selesai hilang (ditandai `failed`) kalau server restart.
   Mahasiswa harus mengunggah ulang.
3. **Persetujuan dosen belum disimpan.** Keputusan dosen di frontend (setujui hasil,
   tandai sinyal aman/tindak lanjuti, koreksi skor) belum punya endpoint di backend.
4. **Kualitas skor bergantung pada transkripsi.** LLM hanya membaca teks. Salah
   dengar dari Whisper, misalnya karena bising, logat, atau istilah teknis, bisa
   menurunkan skor. Dosen perlu membandingkan transkrip dengan video.
5. **Deteksi kecurangan terbatas pada wajah dan arah pandangan.** Belum ada deteksi
   objek lain (mis. ponsel atau catatan) maupun analisis suara orang lain. Kedua
   modul memproses 1 dari setiap 5 frame (`FRAME_SKIP` di `services/`).
6. **Ambang arah pandangan bersifat heuristik.** Batas 0,40/0,60 pada posisi iris
   belum dikalibrasi per mahasiswa atau per posisi kamera, sehingga bisa memberi
   *false positive*. Karena itu sinyal hanya memicu tinjauan dosen, bukan vonis.

## Troubleshooting

**`ffmpeg tidak ditemukan di PATH`**
Pakai Docker, atau install ffmpeg manual dan pastikan masuk PATH.

**Penilaian gagal dengan error koneksi ke Ollama**
Pastikan Ollama berjalan (`ollama list`) dan modelnya sudah di-pull. Di Docker,
Ollama harus berjalan di host, bukan di container.

**`OpenRouter API key belum diset`**
Isi `OPENROUTER_API_KEY` di `.env`, atau kembali ke `LLM_PROVIDER=ollama`.

**`[WARN] Qdrant belum bisa dihubungi saat start`**
API tetap jalan, dan retrieval dicoba lagi per request. Cek `cluster_endpoint`,
`api_qdrant_interview`, dan `QDRANT_PORT`.

**Skor terasa asal-asalan atau feedback tidak menyebut materi modul**
Kemungkinan collection Qdrant masih kosong. Jalankan notebook di `rag/ingesting/`.

**Build Docker gagal di `mediapipe`**
Kemungkinan wheel untuk versi yang di-pin tidak tersedia di platform Anda. Sesuaikan
pin `mediapipe` di `requirements.txt` lalu build ulang.

**Status job tidak ditemukan setelah restart**
Antrean ada di memori. Job yang terputus ditandai `failed`, jadi unggah ulang videonya.
