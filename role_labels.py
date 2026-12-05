"""اشتقاق العائلة الوظيفية (role_family) من عنوان الوظيفة فقط."""
import re
from typing import Optional

import pandas as pd

MIN_SAMPLES_PER_CLASS = 30

# --- قاموس الكلمات المفتاحية لكل عائلة وظيفية
ROLE_KEYWORDS: dict[str, list[str]] = {
    "Data Analyst": [
        "data analyst",
        "business analyst",
        "bi analyst",
        "business intelligence analyst",
        "product analyst",
        "marketing analyst",
        "operations analyst",
        "reporting analyst",
    ],
    "Data Scientist/ML": [
        "data scientist",
        "machine learning",
        "ml engineer",
        "ml",
        "ai engineer",
        "ai scientist",
        "deep learning",
        "nlp engineer",
        "computer vision",
        "applied scientist",
        "research scientist",
        "mlops",
    ],
    "Data Engineer": [
        "data engineer",
        "analytics engineer",
        "etl engineer",
        "etl developer",
        "big data engineer",
        "data platform engineer",
        "bi engineer",
        "data warehouse engineer",
    ],
    "Backend": [
        "backend",
        "back-end",
        "back end",
        "server-side",
        "api engineer",
        "api developer",
        "python developer",
        "python engineer",
        "java developer",
        "java engineer",
        "golang developer",
        "go developer",
        "node.js developer",
        "nodejs developer",
        "php developer",
        "laravel developer",
        "ruby developer",
        "rails developer",
        ".net developer",
        "c# developer",
        "rust developer",
        "django developer",
    ],
    "Frontend": [
        "frontend",
        "front-end",
        "front end",
        "react developer",
        "react engineer",
        "vue developer",
        "angular developer",
        "ui developer",
        "ui engineer",
    ],
    "Full Stack": [
        "full stack",
        "full-stack",
        "fullstack",
    ],
    "DevOps": [
        "devops",
        "site reliability",
        "sre",
        "platform engineer",
        "infrastructure engineer",
        "cloud engineer",
        "release engineer",
        "kubernetes engineer",
    ],
    "Mobile": [
        "mobile developer",
        "mobile engineer",
        "ios developer",
        "ios engineer",
        "android developer",
        "android engineer",
        "flutter developer",
        "react native",
    ],
    "QA": [
        "qa engineer",
        "quality assurance",
        "test engineer",
        "sdet",
        "automation tester",
    ],
    "Security": [
        "security engineer",
        "cybersecurity",
        "infosec",
        "application security",
        "appsec",
        "penetration tester",
        "soc analyst",
    ],
}

# --- تجميع الـ regex بحدود كلمات لمنع التطابق الجزئي (مثل ml داخل html)
_ROLE_PATTERNS: dict[str, re.Pattern] = {
    role: re.compile(
        r"(?<![a-z0-9+#])(?:" + "|".join(re.escape(kw) for kw in kws) + r")(?![a-z0-9+#])"
    )
    for role, kws in ROLE_KEYWORDS.items()
}


# --- تصنيف العنوان واستبعاد الملتبس (أكتر من فئة) أو غير المطابق
def matching_roles(title: str) -> list[str]:
    if not isinstance(title, str) or not title.strip():
        return []
    text = title.lower()
    return [role for role, pattern in _ROLE_PATTERNS.items() if pattern.search(text)]


def explain_title_label(title: str) -> tuple[Optional[str], str]:
    if not isinstance(title, str) or not title.strip():
        return None, "empty"
    matches = matching_roles(title)
    if not matches:
        return None, "unmatched"
    if len(matches) > 1:
        return None, "ambiguous"  # طابق أكتر من عائلة فبيُستبعد
    return matches[0], "matched"


def label_title(title: str) -> Optional[str]:
    role, _ = explain_title_label(title)
    return role


# --- تطبيق التصنيف على الداتا واستبعاد الفئات الأقل من min_samples
def label_jobs(
    df: pd.DataFrame,
    min_samples: int = MIN_SAMPLES_PER_CLASS,
) -> tuple[pd.DataFrame, dict]:
    work = df.copy()
    titles = work["title"].fillna("") if "title" in work.columns else pd.Series("", index=work.index)  # العنوان فقط لمنع التسريب

    results = [explain_title_label(t) for t in titles]
    work["role_family"] = [r for r, _ in results]
    statuses = pd.Series([s for _, s in results], index=work.index)

    matched_mask = statuses == "matched"
    matched_df = work[matched_mask].copy()

    raw_class_counts = matched_df["role_family"].value_counts().to_dict()
    kept_classes = sorted(
        role for role, cnt in raw_class_counts.items() if cnt >= min_samples
    )
    excluded_small_classes = {
        role: int(cnt) for role, cnt in raw_class_counts.items() if cnt < min_samples
    }

    final_df = matched_df[matched_df["role_family"].isin(kept_classes)].reset_index(drop=True)

    summary = {
        "total_rows": int(len(df)),
        "empty_titles": int((statuses == "empty").sum()),
        "unmatched_titles": int((statuses == "unmatched").sum()),
        "ambiguous_titles": int((statuses == "ambiguous").sum()),
        "matched_before_min_filter": int(matched_mask.sum()),
        "min_samples_threshold": int(min_samples),
        "raw_class_counts": {k: int(v) for k, v in raw_class_counts.items()},
        "excluded_small_classes": excluded_small_classes,
        "kept_classes": kept_classes,
        "final_rows": int(len(final_df)),
        "final_class_counts": {
            k: int(v) for k, v in final_df["role_family"].value_counts().to_dict().items()
        },
    }
    return final_df, summary
