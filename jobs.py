"""جلب الوظايف من RemoteOK وHacker News بتاريخ النشر. مفيش scraping لـ LinkedIn."""
import html
import os
import re

import pandas as pd
import requests

COLUMNS = ["title", "company", "description", "url", "posted_at", "source"]
HEADERS = {"User-Agent": "HireReady/1.0 (educational project)"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jobs.csv")


def _cutoff(days):
    return pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)


def _clean(text):
    text = re.sub(r"<(br|p)\s*/?>", "\n", text or "", flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text).strip()


def parse_remoteok(data, days=30):
    """أول عنصر في الرد ملاحظة قانونية فبنتخطاه."""
    cutoff = _cutoff(days)
    rows = []
    for j in data[1:]:
        posted = pd.to_datetime(j.get("date"), utc=True, errors="coerce")
        if pd.isna(posted) or posted < cutoff:
            continue  # أقدم من الفترة المطلوبة
        rows.append({
            "title": j.get("position") or "",
            "company": j.get("company") or "",
            "description": _clean(j.get("description", "")) + " " + " ".join(j.get("tags") or []),
            "url": j.get("url") or "",
            "posted_at": posted.isoformat(),
            "source": "remoteok",
        })
    return rows


def parse_hn(story, days=30):
    """عنوان الوظيفة = أول سطر في التعليق."""
    cutoff = _cutoff(days)
    rows = []
    for c in story.get("children", []):
        text = _clean(c.get("text") or "")
        if not text:
            continue
        posted = pd.to_datetime(c.get("created_at"), utc=True, errors="coerce")
        if pd.isna(posted) or posted < cutoff:
            continue
        first = text.split("\n")[0].strip()
        rows.append({
            "title": first[:200],
            "company": first.split("|")[0].strip()[:100],
            "description": text,
            "url": f"https://news.ycombinator.com/item?id={c.get('id')}",
            "posted_at": posted.isoformat(),
            "source": "hackernews",
        })
    return rows


def fetch_remoteok(days=30):
    r = requests.get("https://remoteok.com/api", headers=HEADERS, timeout=30)
    r.raise_for_status()
    return parse_remoteok(r.json(), days)


def fetch_hn(days=30):
    s = requests.get(
        "https://hn.algolia.com/api/v1/search_by_date",
        params={"query": "Ask HN: Who is hiring?", "tags": "story,author_whoishiring", "hitsPerPage": 5},
        headers=HEADERS, timeout=30,
    )
    s.raise_for_status()
    hits = [h for h in s.json().get("hits", []) if "who is hiring" in (h.get("title") or "").lower()]
    if not hits:
        return []
    story = requests.get(
        f"https://hn.algolia.com/api/v1/items/{hits[0]['objectID']}", headers=HEADERS, timeout=60
    )
    story.raise_for_status()
    return parse_hn(story.json(), days)


def fetch_jobs(days=30):
    rows = []
    for name, fn in (("RemoteOK", fetch_remoteok), ("Hacker News", fetch_hn)):
        try:
            got = fn(days)
            print(f"{name}: {len(got)} وظيفة")
            rows += got
        except Exception as e:  # لو مصدر فشل التاني بيكمّل
            print(f"{name}: فشل ({e})")
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    df = fetch_jobs(30)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if df.empty:
        print("مفيش وظايف اتجابت، مش هكتب فوق الملف الحالي.")
    else:
        df.to_csv(OUT, index=False)
        print(f"اتحفظ {len(df)} وظيفة في {OUT}")
