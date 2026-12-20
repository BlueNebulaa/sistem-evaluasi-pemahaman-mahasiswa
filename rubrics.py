"""Data soal yang bisa dipilih mahasiswa.

Ini data, bukan logic. Nanti bisa dipindah ke DB tanpa mengubah pipeline.py.
"""

QUESTIONS = [
    {
        "no": 1,
        "question": """Apa yang dimaksud dengan Kecerdasan Artifisial generatif?""",
    },
    {
        "no": 2,
        "question": """Mengapa kualitas data penting dalam pengembangan sistem Kecerdasan Artifisial? """,
    },
    {
        "no": 3,
        "question": """Bagaimana prinsip keadilan dapat diterapkan dalam penggunaan sistem Kecerdasan Artifisial? """,
    },
    {
        "no": 4,
        "question": """Mengapa perlindungan data pribadi penting ketika menggunakan Kecerdasan Artifisial? """,
    },
    {
        "no": 5,
        "question": """Apa yang dimaksud dengan deepfake? """,
    },
]


def get_question(no: int):
    """Satu soal berdasarkan nomornya, atau None kalau tidak ada."""
    return next((q for q in QUESTIONS if q["no"] == no), None)


def public_questions() -> list[dict]:
    """Daftar soal untuk frontend."""
    return [{"id": q["no"], "question": q["question"].strip()} for q in QUESTIONS]
