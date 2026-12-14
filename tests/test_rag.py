"""Tests for the University Academic & Hostel Policy Advisor RAG pipeline."""

from ingest import chunk_text, build_or_load_collection
from rag import answer


def test_chunk_text_overlap():
    text = ("Sentence one. " * 60) + "\n" + ("Sentence two. " * 60)
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) >= 2
    assert all(len(c) <= 500 for c in chunks)


def test_chromadb_persistence_reloads():
    col = build_or_load_collection(force_rebuild=False)
    assert col.count() > 0


def test_q1_attendance():
    res = answer(
        "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?"
    )
    assert isinstance(res, dict)
    assert "4" in res["answer"]
    assert any(w in res["answer"].lower() for w in ["not eligible", "debarred", "ineligible"])
    assert any("Page 7" in s for s in res["sources"])


def test_q2_medical_leave():
    res = answer(
        "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?"
    )
    assert "7" in res["answer"]
    assert any("Page 24" in s for s in res["sources"])


def test_q3_not_found_swimming_squash():
    res = answer(
        "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?"
    )
    assert res["answer"] == "[not found]"
    assert res["sources"] == []


def test_q4_student_club():
    res = answer(
        "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?"
    )
    assert "40%" in res["answer"]
    assert "faculty coordinator" in res["answer"].lower()
    assert any("Page 38" in s for s in res["sources"])


def test_q5_not_found_wifi_password():
    res = answer("What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?")
    assert res["answer"] == "[not found]"
    assert res["sources"] == []
