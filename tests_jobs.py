"""اختبار parsers الجلب بدون إنترنت. python tests_jobs.py"""
import pandas as pd

from jobs import parse_hn, parse_remoteok

now = pd.Timestamp.now(tz="UTC")
iso = lambda d: (now - pd.Timedelta(days=d)).isoformat()

rok = [
    {"legal": "ملاحظة قانونية"},
    {"position": "Data Analyst", "company": "A", "description": "<p>Need <b>SQL</b></p>", "tags": ["python"], "url": "http://x/1", "date": iso(1)},
    {"position": "Old Job", "company": "B", "description": "x", "tags": [], "url": "http://x/2", "date": iso(45)},
    {"position": "No Date", "company": "C", "description": "x", "tags": [], "url": "http://x/3"},
]
r = parse_remoteok(rok, 30)
assert len(r) == 1 and r[0]["title"] == "Data Analyst" and r[0]["source"] == "remoteok"
assert "SQL" in r[0]["description"] and "<b>" not in r[0]["description"]
assert len(parse_remoteok(rok, 0)) == 0
print("remoteok OK")

hn = {"children": [
    {"id": 1, "created_at": iso(2), "text": "Acme | Data Analyst | Remote<p>We use SQL and Python"},
    {"id": 2, "created_at": iso(50), "text": "Old | Dev"},
    {"id": 3, "created_at": iso(1), "text": None},
    {"id": 4, "created_at": "garbage", "text": "Bad date"},
]}
h = parse_hn(hn, 30)
assert len(h) == 1, h
assert h[0]["title"] == "Acme | Data Analyst | Remote" and h[0]["company"] == "Acme"
assert h[0]["url"].endswith("id=1") and "SQL" in h[0]["description"]
print("hn OK")
print("jobs tests OK")
