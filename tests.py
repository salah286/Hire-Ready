"""اختبارات المهارات والتواريخ والإحصاء. python tests.py"""
import os
import tempfile

import pandas as pd

import make_sample_data
from analyzer import CORE, EXTRA, USEFUL, gap_report, load_jobs, select_jobs, skill_stats, tier_of, trending
from skills import extract_skills

# --- المهارات
assert extract_skills("We use MySQL daily") == ["mysql"], extract_skills("We use MySQL daily")
assert "sql" in extract_skills("Strong SQL required.")
assert "sql" not in extract_skills("MySQL only")
assert "javascript" not in extract_skills("Node.js backend")
assert "node.js" in extract_skills("Node.js backend")
assert "kubernetes" in extract_skills("Deploy on k8s")
assert "c++" in extract_skills("Experience in C++ and Python")
assert "java" not in extract_skills("JavaScript only")
assert extract_skills(None) == [] and extract_skills("") == []
print("skills OK")

# --- التصنيف
assert tier_of(51) == CORE and tier_of(50) == USEFUL and tier_of(20) == USEFUL and tier_of(19.9) == EXTRA

# --- التواريخ
now = pd.Timestamp.now(tz="UTC")
d = tempfile.mkdtemp()
p = os.path.join(d, "j.csv")
pd.DataFrame([
    {"title": "Data Analyst", "company": "a", "description": "SQL Python", "url": "u1", "posted_at": (now - pd.Timedelta(days=2)).isoformat(), "source": "t"},
    {"title": "Data Analyst", "company": "b", "description": "SQL", "url": "u2", "posted_at": (now - pd.Timedelta(days=20)).isoformat(), "source": "t"},
    {"title": "Data Analyst", "company": "c", "description": "SQL", "url": "u3", "posted_at": (now - pd.Timedelta(days=60)).isoformat(), "source": "t"},
    {"title": "Data Analyst", "company": "d", "description": "SQL", "url": "u4", "posted_at": "not a date", "source": "t"},
]).to_csv(p, index=False)
assert len(load_jobs(p, 7)) == 1
assert len(load_jobs(p, 30)) == 2
assert len(load_jobs(p, 90)) == 3
print("dates OK")

# --- الإحصاء والفجوة
df = load_jobs(p, 30)
st = skill_stats(df)
assert st.iloc[0]["skill"] == "sql" and st.iloc[0]["pct"] == 100.0
assert st.set_index("skill").loc["python", "pct"] == 50.0
_, miss, ready = gap_report(st, ["SQL"])
assert ready == round(100 * 100 / 150, 1), ready
assert list(miss["skill"]) == ["python"]
_, miss, ready = gap_report(st, ["sql", "python"])
assert ready == 100.0 and miss.empty
assert gap_report(skill_stats(df.iloc[0:0]), [])[2] == 0.0
assert len(select_jobs(df, "data analyst")) == 2
assert len(select_jobs(df, "data scientist")) == 0
tr = trending(df, 7)
assert tr.iloc[0]["skill"] == "python" and tr.iloc[0]["delta"] == 100.0
print("stats OK")

# --- الداتا التجريبية: SQL ~80% لـ Data Analyst
make_sample_data.OUT = os.path.join(d, "s.csv")
make_sample_data.make().to_csv(make_sample_data.OUT, index=False)
sj = load_jobs(make_sample_data.OUT, 30)
da = select_jobs(sj, "Data Analyst")
s = skill_stats(da)
assert s.iloc[0]["skill"] == "sql" and 75 <= s.iloc[0]["pct"] <= 85, s.head()
print("sample OK")

# --- تصنيف العناوين واستبعاد الملتبس والفئات القليلة
from analyzer import recommend_roles
from role_labels import explain_title_label, label_jobs, label_title
from train_models import build_feature_matrix, select_best_model

assert label_title("Senior Data Analyst") == "Data Analyst"
assert label_title("Machine Learning Engineer") == "Data Scientist/ML"
assert label_title("Backend Developer") == "Backend"
assert explain_title_label("Full Stack Backend Developer") == (None, "ambiguous")
assert explain_title_label("Data Scientist & Data Engineer") == (None, "ambiguous")
assert explain_title_label("Software Engineer") == (None, "unmatched")
assert explain_title_label("") == (None, "empty")

sample_raw = make_sample_data.make()
labeled, lbl_summary = label_jobs(sample_raw, min_samples=30)
assert "Data Scientist/ML" in lbl_summary["excluded_small_classes"]
assert lbl_summary["excluded_small_classes"]["Data Scientist/ML"] == 20
assert set(labeled["role_family"].unique()) == {"Data Analyst", "Data Engineer", "Backend"}
assert len(labeled) == 140

# --- التحقق من عدم تسريب الوصف للـ label أو العنوان للـ features
leak_df = pd.DataFrame([
    {"title": "Software Engineer", "description": "Data Analyst SQL Excel Tableau"} for _ in range(35)
])
leak_labeled, leak_sum = label_jobs(leak_df, min_samples=30)
assert len(leak_labeled) == 0 and leak_sum["unmatched_titles"] == 35

X_test = build_feature_matrix(pd.Series(["SQL and Python required"]))
assert X_test.shape[0] == 1 and X_test.sum() == 2
print("labeling OK")

# --- توصية المسميات (مع الموديل وبدونه)
empty_model_dir = os.path.join(d, "no_models")
os.makedirs(empty_model_dir, exist_ok=True)
assert recommend_roles(["sql", "excel"], model_dir=empty_model_dir) == []
assert recommend_roles([]) == []

real_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
if os.path.isfile(os.path.join(real_models_dir, "best_model.joblib")):
    recs = recommend_roles(["sql", "excel", "tableau"], top_k=3, model_dir=real_models_dir)
    assert len(recs) == 3
    assert recs[0]["role"] == "Data Analyst", recs
    assert all(0.0 <= r["probability"] <= 1.0 for r in recs)
    assert recs == sorted(recs, key=lambda r: -r["probability"])

# --- قاعدة اختيار الأفضل (كسر التعادل وشرط التفوق على الـ baseline)
tie_res = select_best_model([
    {"model": "DummyClassifier (most_frequent)", "is_baseline": True, "simplicity_rank": 0, "macro_f1_mean": 0.25, "macro_f1_std": 0.01, "predict_ms_per_sample_mean": 0.01},
    {"model": "RandomForestClassifier", "is_baseline": False, "simplicity_rank": 5, "macro_f1_mean": 0.85, "macro_f1_std": 0.05, "predict_ms_per_sample_mean": 0.50},
    {"model": "LogisticRegression", "is_baseline": False, "simplicity_rank": 1, "macro_f1_mean": 0.82, "macro_f1_std": 0.05, "predict_ms_per_sample_mean": 0.03},
])
assert tie_res["winner"]["model"] == "LogisticRegression"
assert tie_res["beats_baseline_clearly"] is True

weak_res = select_best_model([
    {"model": "DummyClassifier (most_frequent)", "is_baseline": True, "simplicity_rank": 0, "macro_f1_mean": 0.50, "macro_f1_std": 0.02, "predict_ms_per_sample_mean": 0.01},
    {"model": "LogisticRegression", "is_baseline": False, "simplicity_rank": 1, "macro_f1_mean": 0.52, "macro_f1_std": 0.04, "predict_ms_per_sample_mean": 0.02},
])
assert weak_res["beats_baseline_clearly"] is False
print("ml & recommend_roles OK")
print("all tests OK")
