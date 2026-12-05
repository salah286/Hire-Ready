"""قلب المشروع: اختيار الوظايف، النسب، التصنيف، الفجوة، الاتجاه، واقتراح المسميات."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from skills import SKILLS, extract_skills

CORE, USEFUL, EXTRA = "أساسي", "مفيد", "ميزة إضافية"
# --- تحميل الموديل المحفوظ واقتراح المسميات من المهارات
DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_MODEL_CACHE: dict[tuple[str, float], tuple[object, list[str]]] = {}


def _resolve_model_paths(model_dir=None):
    base_dir = model_dir or os.environ.get("HIREREADY_MODELS_DIR") or DEFAULT_MODELS_DIR
    return (
        os.path.join(base_dir, "best_model.joblib"),
        os.path.join(base_dir, "best_model.json"),
    )


def model_is_available(model_dir=None) -> bool:
    joblib_path, json_path = _resolve_model_paths(model_dir)
    return os.path.isfile(joblib_path) and os.path.isfile(json_path)


def _load_role_model(model_dir=None):
    joblib_path, json_path = _resolve_model_paths(model_dir)
    if not (os.path.isfile(joblib_path) and os.path.isfile(json_path)):
        return None, None
    mtime = os.path.getmtime(joblib_path)
    cache_key = (joblib_path, mtime)  # كاش بوقت التعديل لإعادة التحميل لو اتحدث
    if cache_key not in _MODEL_CACHE:
        model = joblib.load(joblib_path)
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        features = list(meta.get("features") or sorted(SKILLS.keys()))
        _MODEL_CACHE[cache_key] = (model, features)
    return _MODEL_CACHE[cache_key]


def recommend_roles(skills, top_k=3, model_dir=None):
    """ترجّع أعلى top_k مسميات وظيفية مع احتمالاتها، أو [] لو الموديل مش موجود."""
    if top_k is None or top_k <= 0 or not skills:
        return []
    try:
        model, features = _load_role_model(model_dir)
    except OSError:
        return []
    if model is None:
        return []

    normalized = {str(s).strip().lower() for s in skills if isinstance(s, str) and s.strip()}
    if not normalized:
        return []

    X = np.zeros((1, len(features)), dtype=np.float64)
    for idx, feat in enumerate(features):
        if feat.lower() in normalized:
            X[0, idx] = 1.0

    probs = model.predict_proba(X)[0]
    classes = [str(c) for c in model.classes_]
    ranked = sorted(zip(classes, probs), key=lambda item: (-float(item[1]), item[0]))
    return [
        {"role": role, "probability": round(float(prob), 4)}
        for role, prob in ranked[:top_k]
    ]


def tier_of(pct):
    return CORE if pct > 50 else USEFUL if pct >= 20 else EXTRA


def load_jobs(path, days=30):
    """بيقرا الـ CSV، يفلتر بالتاريخ، ويضيف عمود skills (قائمة) لكل وظيفة."""
    df = pd.read_csv(path)
    df["posted_at"] = pd.to_datetime(df["posted_at"], utc=True, errors="coerce")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    df = df[df["posted_at"].notna() & (df["posted_at"] >= cutoff)].copy()
    df["title"] = df["title"].fillna("")
    df["description"] = df["description"].fillna("")
    df["skills"] = [
        extract_skills(f"{t}\n{d}") for t, d in zip(df["title"], df["description"])
    ]
    return df.reset_index(drop=True)


def _semantic_mask(df, query, threshold=0.45):
    from sentence_transformers import SentenceTransformer, util  # اختياري

    model = SentenceTransformer("all-MiniLM-L6-v2")
    q = model.encode(query, convert_to_tensor=True)
    t = model.encode(df["title"].tolist(), convert_to_tensor=True)
    sims = util.cos_sim(q, t)[0].cpu().numpy()
    return pd.Series(sims >= threshold, index=df.index)


def select_jobs(df, query, semantic=False):
    """الوظايف اللي عنوانها فيه كل كلمات المسمى (والدلالي اختياري)."""
    words = [w for w in (query or "").lower().split() if w]
    if not words or df.empty:
        return df.iloc[0:0] if words else df
    titles = df["title"].str.lower()
    mask = pd.Series(True, index=df.index)
    for w in words:
        mask &= titles.str.contains(w, regex=False)
    if semantic:
        mask |= _semantic_mask(df, query)
    return df[mask].reset_index(drop=True)


def skill_stats(jobs):
    """لكل مهارة: عدد الوظايف ونسبتها والتصنيف، مرتبة تنازلياً."""
    n = len(jobs)
    cols = ["skill", "count", "pct", "tier"]
    if n == 0:
        return pd.DataFrame(columns=cols)
    counts = {}
    for sk in jobs["skills"]:
        for s in set(sk):
            counts[s] = counts.get(s, 0) + 1
    rows = [
        {"skill": s, "count": c, "pct": round(100 * c / n, 1), "tier": tier_of(100 * c / n)}
        for s, c in counts.items()
    ]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["count", "skill"], ascending=[False, True]).reset_index(drop=True)


def gap_report(stats, have):
    have = {h.lower() for h in have}
    out = stats.copy()
    out["have"] = out["skill"].isin(have)
    imp = out[out["tier"] != EXTRA]
    total = imp["pct"].sum()
    readiness = round(100 * imp.loc[imp["have"], "pct"].sum() / total, 1) if total else 0.0
    missing = out[~out["have"] & (out["tier"] != EXTRA)].reset_index(drop=True)
    return out, missing, readiness


def trending(jobs, recent_days=7):
    """المهارات الصاعدة: نسبتها في آخر N يوم مقابل باقي الفترة."""
    cols = ["skill", "recent_pct", "earlier_pct", "delta"]
    if jobs.empty:
        return pd.DataFrame(columns=cols)
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=recent_days)
    recent = jobs[jobs["posted_at"] >= cutoff]
    earlier = jobs[jobs["posted_at"] < cutoff]
    if recent.empty or earlier.empty:
        return pd.DataFrame(columns=cols)
    r = skill_stats(recent).set_index("skill")["pct"]
    e = skill_stats(earlier).set_index("skill")["pct"]
    df = pd.DataFrame({"recent_pct": r, "earlier_pct": e}).fillna(0.0)
    df["delta"] = (df["recent_pct"] - df["earlier_pct"]).round(1)
    df = df.reset_index().rename(columns={"index": "skill"})
    return df.sort_values("delta", ascending=False).reset_index(drop=True)
