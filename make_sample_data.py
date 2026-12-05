"""داتا تجريبية للتجربة بدون إنترنت. source='sample' عشان الواجهة تنبّه."""
import os
import random

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jobs.csv")

# (مسمى, عدد, {مهارة: نسبة})
ROLES = [
    ("Data Analyst", 60, {"SQL": .80, "Excel": .60, "Python": .40, "Tableau": .30,
                          "Power BI": .30, "statistics": .25, "dbt": .08}),
    ("Senior Data Analyst", 20, {"SQL": .90, "Python": .60, "Tableau": .30, "statistics": .40}),
    ("Data Engineer", 30, {"SQL": .90, "Python": .85, "Airflow": .50, "Spark": .45,
                           "AWS": .50, "Docker": .35}),
    ("Backend Developer", 30, {"Python": .5, "Docker": .5, "PostgreSQL": .5, "AWS": .4, "Git": .6}),
    ("Machine Learning Engineer", 20, {"Python": .95, "PyTorch": .5, "Docker": .4, "AWS": .4}),
]


def make(n_days=30, seed=7):
    rng = random.Random(seed)
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for title, n, mix in ROLES:
        # عدد ثابت لكل مهارة عشان النسب تطلع مظبوطة
        picks = {s: set(rng.sample(range(n), round(p * n))) for s, p in mix.items()}
        for i in range(n):
            skills = [s for s in mix if i in picks[s]]
            # dbt بيظهر أكتر في آخر 7 أيام عشان رادار السوق
            recent = i % 4 == 0
            if title == "Data Analyst" and recent and i < 20 and "dbt" not in skills:
                skills.append("dbt")
            days_ago = rng.uniform(0, 6.5) if recent else rng.uniform(7.5, n_days - 0.5)
            text = (
                f"We are hiring a {title} to work with our team. "
                f"Requirements: experience with {', '.join(skills) or 'data'}. "
                "Good communication in a fast team."
            )
            rows.append({
                "title": title,
                "company": f"Sample Co {rng.randint(1, 40)}",
                "description": text,
                "url": f"https://example.com/jobs/{title.replace(' ', '-').lower()}-{i}",
                "posted_at": (now - pd.Timedelta(days=days_ago)).isoformat(),
                "source": "sample",
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = make()
    df.to_csv(OUT, index=False)
    print(f"اتكتب {len(df)} وظيفة تجريبية في {OUT}")
