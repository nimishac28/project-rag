from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health_check():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

def test_ingest_file_not_found():
    r = client.post("/ingest",json={"file_path": "data/non_existent_file.txt"})
    assert r.status_code == 404

def test_ingest_file_sucess():
    r = client.post("/ingest",json={"file_path": "data/Expense_Tracker_Project_Report_Nimisha.docx"})
    assert r.status_code ==200
    assert "chunks" in r.json()
    assert "seconds" in r.json()

def test_ask_question_too_short():
    r= client.post("/query",json={"question": "Hi"})
    assert r.status_code == 422

