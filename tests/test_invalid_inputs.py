"""Invalid inputs must produce a clear message, never a crash.  Run:  python tests/test_invalid_inputs.py"""
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app

client = app.test_client()
cases = [
    ("no file selected",                 {}),
    ("empty .edf file",                  {"file": (io.BytesIO(b""), "empty.edf")}),
    ("wrong file type (.txt)",           {"file": (io.BytesIO(b"hello"), "notes.txt")}),
    ("text renamed to .edf",             {"file": (io.BytesIO(b"this is not an EDF file" * 50), "fake.edf")}),
    ("EDF header but corrupted content", {"file": (io.BytesIO(b"0       " + b"\x00garbage" * 200), "broken.edf")}),
]
failed = 0
for name, data in cases:
    r = client.post("/predict?format=json", data=data, content_type="multipart/form-data")
    body = r.get_json()
    ok = r.status_code in (400, 500) and body and "error" in body and "Traceback" not in body["error"]
    # a corrupted-but-EDF-looking file is the only case that needs the model; accept a clean message either way
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<36} HTTP {r.status_code} -> {body.get('error') if body else r.data[:80]}")
    failed += (not ok)
sys.exit(1 if failed else 0)
