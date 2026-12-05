"""تدريب ومقارنة الموديلات واختيار الأفضل. python train_models.py"""
import argparse
import io
import json
import os
import time
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from role_labels import MIN_SAMPLES_PER_CLASS, label_jobs
from skills import SKILLS, extract_skills

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- ثوابت التجربة ومسارات المخرجات
RANDOM_STATE = 42
MIN_BASELINE_MARGIN = 0.05
OVERFIT_DROP_THRESHOLD = 0.05
SMALL_DATA_THRESHOLD = 300
IMBALANCE_RATIO_THRESHOLD = 2.5

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(ROOT_DIR, "data", "jobs.csv")
DEFAULT_REPORTS_DIR = os.path.join(ROOT_DIR, "reports")
DEFAULT_MODELS_DIR = os.path.join(ROOT_DIR, "models")

FEATURE_SKILLS = sorted(SKILLS.keys())  # ترتيب ثابت للـ features وقت التدريب والتنبؤ


# --- تجهيز مصفوفة المهارات (من الوصف فقط لمنع التسريب) ومقياس Top-K
def build_feature_matrix(descriptions: pd.Series, feature_skills: list[str] = FEATURE_SKILLS) -> np.ndarray:
    skill_to_idx = {skill: i for i, skill in enumerate(feature_skills)}
    X = np.zeros((len(descriptions), len(feature_skills)), dtype=np.float64)
    for row_idx, desc in enumerate(descriptions.fillna("")):
        for skill in extract_skills(desc):
            col_idx = skill_to_idx.get(skill)
            if col_idx is not None:
                X[row_idx, col_idx] = 1.0
    return X


def compute_top_k_accuracy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
    k: int = 3,
) -> float:
    if len(y_true) == 0:
        return 0.0
    eff_k = min(k, len(classes))  # يجنب خطأ sklearn لو عدد الفئات <= k
    class_to_idx = {c: i for i, c in enumerate(classes)}
    true_indices = np.array([class_to_idx[y] for y in y_true])
    top_k_idx = np.argsort(y_proba, axis=1)[:, -eff_k:]
    hits = [true_indices[i] in top_k_idx[i] for i in range(len(y_true))]
    return float(np.mean(hits))


# --- تعريف الموديلات المرشحة ورتبة البساطة والـ GridSearch (3-6 تركيبات لكل موديل)
def get_candidate_models(random_state: int = RANDOM_STATE) -> list[dict]:
    candidates = [
        {
            "name": "DummyClassifier (most_frequent)",
            "is_baseline": True,
            "simplicity_rank": 0,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]),
            "param_grid": [{}],
        },
        {
            "name": "LogisticRegression",
            "is_baseline": False,
            "simplicity_rank": 1,  # الأقل = أبسط وأسهل تفسيراً عند التعادل
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "BernoulliNB",
            "is_baseline": False,
            "simplicity_rank": 2,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", BernoulliNB()),
            ]),
            "param_grid": {
                "clf__alpha": [0.1, 0.5, 1.0, 2.0],
            },
        },
        {
            "name": "LinearSVC (Calibrated)",
            "is_baseline": False,
            "simplicity_rank": 3,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(  # معيرة احتمالات لأن LinearSVC لا يخرج predict_proba
                        estimator=LinearSVC(random_state=random_state, max_iter=5000),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]),
            "param_grid": {
                "clf__estimator__C": [0.1, 1.0, 10.0],
                "clf__estimator__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "KNeighborsClassifier",
            "is_baseline": False,
            "simplicity_rank": 4,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            "param_grid": {
                "clf__n_neighbors": [3, 5, 7],
                "clf__weights": ["uniform", "distance"],
            },
        },
        {
            "name": "RandomForestClassifier",
            "is_baseline": False,
            "simplicity_rank": 5,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", RandomForestClassifier(random_state=random_state)),
            ]),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 8, 16],
            },
        },
        {
            "name": "HistGradientBoostingClassifier",
            "is_baseline": False,
            "simplicity_rank": 6,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", HistGradientBoostingClassifier(random_state=random_state)),
            ]),
            "param_grid": [
                {
                    "clf__learning_rate": [0.05, 0.1],
                    "clf__max_depth": [3, 6],
                    "clf__min_samples_leaf": [5],
                },
                {
                    "clf__learning_rate": [0.1],
                    "clf__max_depth": [3, 6],
                    "clf__min_samples_leaf": [15],
                },
            ],
        },
    ]

    # إضافة XGBoost وLightGBM لو متثبتين فقط
    try:
        from xgboost import XGBClassifier  # type: ignore

        candidates.append({
            "name": "XGBClassifier",
            "is_baseline": False,
            "simplicity_rank": 7,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", XGBClassifier(random_state=random_state, eval_metric="mlogloss")),
            ]),
            "param_grid": {
                "clf__n_estimators": [50, 100],
                "clf__max_depth": [3, 5],
            },
        })
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier  # type: ignore

        candidates.append({
            "name": "LGBMClassifier",
            "is_baseline": False,
            "simplicity_rank": 8,
            "pipeline": Pipeline([
                ("var", VarianceThreshold()),
                ("clf", LGBMClassifier(random_state=random_state, verbose=-1)),
            ]),
            "param_grid": {
                "clf__n_estimators": [50, 100],
                "clf__max_depth": [3, 6],
            },
        })
    except ImportError:
        pass

    return candidates


def serialized_size_kb(estimator) -> float:
    buf = io.BytesIO()
    joblib.dump(estimator, buf)
    return round(len(buf.getvalue()) / 1024.0, 2)


# --- تقييم موديل واحد عبر Nested CV على نفس الـ folds وتجهيز نسخة مدرّبة على Train
def evaluate_candidate(
    spec: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_STATE,
) -> tuple[dict, object]:
    macro_f1s, bal_accs, accs, top3_accs = [], [], [], []
    fit_times, predict_ms_list = [], []

    n_grid_combos = sum(
        int(np.prod([len(v) for v in g.values()])) if g else 1
        for g in (spec["param_grid"] if isinstance(spec["param_grid"], list) else [spec["param_grid"]])
    )

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_splits):
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        if n_grid_combos > 1:
            inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state + fold_idx)
            gs = GridSearchCV(
                estimator=clone(spec["pipeline"]),
                param_grid=spec["param_grid"],
                scoring="f1_macro",
                cv=inner_cv,
                n_jobs=1,
                refit=False,  # اختيار المعاملات من train fold فقط لمنع التسريب
            )
            gs.fit(X_tr, y_tr)
            fold_model = clone(spec["pipeline"]).set_params(**gs.best_params_)
        else:
            fold_model = clone(spec["pipeline"])

        t_fit_start = time.perf_counter()
        fold_model.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t_fit_start)

        t_pred_start = time.perf_counter()
        proba = fold_model.predict_proba(X_val)
        pred_elapsed = time.perf_counter() - t_pred_start
        predict_ms_list.append((pred_elapsed / max(1, len(X_val))) * 1000.0)

        preds = fold_model.classes_[np.argmax(proba, axis=1)]

        macro_f1s.append(f1_score(y_val, preds, average="macro", zero_division=0))
        bal_accs.append(balanced_accuracy_score(y_val, preds))
        accs.append(accuracy_score(y_val, preds))
        top3_accs.append(compute_top_k_accuracy(y_val, proba, fold_model.classes_, k=3))

    # --- تدريب النسخة النهائية على كامل 80% Train (لقياس الحجم والتقييم النهائي)
    if n_grid_combos > 1:
        full_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        final_gs = GridSearchCV(
            estimator=clone(spec["pipeline"]),
            param_grid=spec["param_grid"],
            scoring="f1_macro",
            cv=full_cv,
            n_jobs=1,
            refit=True,
        )
        final_gs.fit(X_train, y_train)
        fitted_train_model = final_gs.best_estimator_
        best_params = final_gs.best_params_
    else:
        fitted_train_model = clone(spec["pipeline"])
        fitted_train_model.fit(X_train, y_train)
        best_params = {}

    row = {
        "model": spec["name"],
        "is_baseline": spec["is_baseline"],
        "simplicity_rank": spec["simplicity_rank"],
        "grid_size": n_grid_combos,
        "best_params": json.dumps(best_params, ensure_ascii=False),
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s, ddof=1)),  # انحراف معياري للعينة
        "balanced_accuracy_mean": float(np.mean(bal_accs)),
        "balanced_accuracy_std": float(np.std(bal_accs, ddof=1)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)),
        "top3_accuracy_mean": float(np.mean(top3_accs)),
        "top3_accuracy_std": float(np.std(top3_accs, ddof=1)),
        "fit_time_s_mean": float(np.mean(fit_times)),
        "fit_time_s_std": float(np.std(fit_times, ddof=1)),
        "predict_ms_per_sample_mean": float(np.mean(predict_ms_list)),
        "predict_ms_per_sample_std": float(np.std(predict_ms_list, ddof=1)),
        "model_size_kb": serialized_size_kb(fitted_train_model),
    }
    return row, fitted_train_model


# --- قاعدة اختيار الأفضل: أعلى macro-F1 مع كسر التعادل للأبسط ضمن 1 SD
def select_best_model(results: list[dict]) -> dict:
    baseline = next(r for r in results if r["is_baseline"])
    candidates = sorted(
        [r for r in results if not r["is_baseline"]],
        key=lambda r: (-r["macro_f1_mean"], r["simplicity_rank"]),
    )

    top = candidates[0]
    top_mean = top["macro_f1_mean"]
    top_std = top["macro_f1_std"]

    tied = [r for r in candidates if (top_mean - r["macro_f1_mean"]) < top_std]  # فرق < 1 SD يُعد تعادلاً
    winner = min(
        tied,
        key=lambda r: (r["simplicity_rank"], r["predict_ms_per_sample_mean"], -r["macro_f1_mean"]),
    )

    margin = winner["macro_f1_mean"] - baseline["macro_f1_mean"]
    min_required_separation = max(baseline["macro_f1_std"], winner["macro_f1_std"])
    beats_baseline_clearly = (margin >= MIN_BASELINE_MARGIN) and (margin > min_required_separation)

    if len(tied) > 1:
        tied_names = ", ".join(r["model"] for r in tied)
        reason = (
            f"تعادل {len(tied)} موديلات ضمن أقل من 1 SD ({top_std:.4f}) من الأعلى "
            f"({top['model']}: {top_mean:.4f}): [{tied_names}]، "
            f"فاختير **{winner['model']}** لأنه الأبسط والأسرع والأسهل تفسيراً (رتبة البساطة {winner['simplicity_rank']})."
        )
    else:
        reason = (
            f"اختير **{winner['model']}** لأنه حقق أعلى متوسط macro-F1 في الـ CV "
            f"({winner['macro_f1_mean']:.4f} ± {winner['macro_f1_std']:.4f}) بفارق ≥ 1 SD عن التالي."
        )

    if not beats_baseline_clearly:
        reason += (
            f" لكنه لم يتفوق على الـ baseline ({baseline['macro_f1_mean']:.4f}) بفرق واضح "
            f"(الفرق = {margin:.4f})، لذا المهارات لوحدها غير كافية للتمييز ولا يُنشر موديل."
        )

    return {
        "top_model": top["model"],
        "tied_models": [r["model"] for r in tied],
        "winner": winner,
        "baseline": baseline,
        "margin_over_baseline": float(margin),
        "beats_baseline_clearly": bool(beats_baseline_clearly),
        "reason": reason,
    }


# --- توليد الرسوم البيانية (CV macro-F1 ومصفوفة الالتباس)
def save_cv_chart(df_res: pd.DataFrame, winner_name: str, is_sample: bool, out_path: str) -> None:
    ordered = df_res.sort_values("macro_f1_mean", ascending=True).reset_index(drop=True)
    colors = [
        "#2b8cbe" if row["model"] == winner_name
        else "#969696" if row["is_baseline"]
        else "#a6bddb"
        for _, row in ordered.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    y_pos = np.arange(len(ordered))
    ax.barh(
        y_pos,
        ordered["macro_f1_mean"],
        xerr=ordered["macro_f1_std"],
        color=colors,
        edgecolor="#252525",
        linewidth=0.6,
        capsize=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered["model"])
    ax.set_xlim(0.0, 1.16)
    ax.set_xlabel("CV Macro-F1 (mean ± 1 SD across 5x3 folds)")
    title = "Model Comparison — CV Macro-F1"
    if is_sample:
        title += " [SAMPLE DATA — NOT REAL]"
    ax.set_title(title)

    for i, row in ordered.iterrows():
        label = f"{row['macro_f1_mean']:.3f} ± {row['macro_f1_std']:.3f}"
        ax.text(
            min(1.01, row["macro_f1_mean"] + row["macro_f1_std"] + 0.015),
            i,
            label,
            va="center",
            fontsize=8.5,
        )

    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_chart(
    cm: np.ndarray,
    labels: list[str],
    winner_name: str,
    holdout_macro_f1: float,
    is_sample: bool,
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True role_family",
        xlabel="Predicted role_family",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    title = f"Hold-out Confusion Matrix — {winner_name}\nMacro-F1 = {holdout_macro_f1:.3f}"
    if is_sample:
        title += " [SAMPLE DATA]"
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_mean_std(mean: float, std: float, decimals: int = 3) -> str:
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


# --- مسار التشغيل الكامل: تحضير الداتا، التقسيم، المقارنة، التقييم، وحفظ المخرجات
def run_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    reports_dir: str = DEFAULT_REPORTS_DIR,
    models_dir: str = DEFAULT_MODELS_DIR,
    min_samples: int = MIN_SAMPLES_PER_CLASS,
    random_state: int = RANDOM_STATE,
) -> dict:
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # --- قراءة الداتا واشتقاق التصنيفات والـ features بدون تسريب
    raw_df = pd.read_csv(data_path)
    source_counts = {str(k): int(v) for k, v in raw_df["source"].fillna("unknown").value_counts().items()}
    is_sample = (not raw_df.empty) and bool((raw_df["source"] == "sample").all())

    labeled_df, label_summary = label_jobs(raw_df, min_samples=min_samples)
    if len(labeled_df) == 0 or len(label_summary["kept_classes"]) < 2:
        raise RuntimeError(
            f"بيانات غير كافية للتدريب بعد التصنيف والفلترة: {label_summary}"
        )

    X = build_feature_matrix(labeled_df["description"], FEATURE_SKILLS)
    y = labeled_df["role_family"].to_numpy()
    labels = sorted(label_summary["kept_classes"])

    # --- فحص جودة الداتا وتسجيل التحذيرات
    warnings_list: list[str] = []
    if is_sample:
        warnings_list.append(
            "البيانات بالكامل من source='sample' (بيانات تجريبية مصطنعة)؛ كل الأرقام للتجربة البرمجية وليست أرقام سوق حقيقية."
        )
    if len(labeled_df) < SMALL_DATA_THRESHOLD:
        warnings_list.append(
            f"حجم الداتا بعد التنظيف قليل ({len(labeled_df)} عينة < {SMALL_DATA_THRESHOLD})، ما قد يؤثر على ثبات النتائج."
        )
    counts = list(label_summary["final_class_counts"].values())
    imbalance_ratio = max(counts) / max(1, min(counts))
    if imbalance_ratio >= IMBALANCE_RATIO_THRESHOLD:
        warnings_list.append(
            f"الفئات غير متوازنة (نسبة الأكبر للأصغر = {imbalance_ratio:.2f}:1)."
        )
    if len(labels) <= 3:
        warnings_list.append(
            f"عدد الفئات بعد استبعاد الفئات الأقل من {min_samples} عينة هو {len(labels)} فقط، لذا top-3 accuracy تساوي 1.000 تلقائياً."
        )

    # --- تقسيم 80/20 ومقارنة كل الموديلات على نفس الـ folds
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=random_state)
    outer_splits = list(rskf.split(X_train, y_train))  # توحيد الـ folds لكل الموديلات

    candidates = get_candidate_models(random_state=random_state)
    rows = []
    train_models = {}
    for spec in candidates:
        row, fitted_model = evaluate_candidate(
            spec, X_train, y_train, outer_splits, random_state=random_state
        )
        rows.append(row)
        train_models[spec["name"]] = fitted_model

    results_df = pd.DataFrame(rows).sort_values(
        ["macro_f1_mean", "simplicity_rank"], ascending=[False, True]
    ).reset_index(drop=True)

    selection = select_best_model(rows)
    winner_row = selection["winner"]
    winner_name = winner_row["model"]
    winner_model = train_models[winner_name]

    csv_path = os.path.join(reports_dir, "model_comparison.csv")
    results_df.to_csv(csv_path, index=False)

    cv_chart_path = os.path.join(reports_dir, "cv_macro_f1.png")
    save_cv_chart(results_df, winner_name, is_sample, cv_chart_path)

    # --- تقييم الفائز على الـ hold-out مرة واحدة وحفظ الموديل لو تفوق على الـ baseline
    holdout_metrics = None
    overfit_warning = None
    cm_path = os.path.join(reports_dir, "confusion_matrix.png")
    joblib_path = os.path.join(models_dir, "best_model.joblib")
    json_path = os.path.join(models_dir, "best_model.json")

    if selection["beats_baseline_clearly"]:
        proba_ho = winner_model.predict_proba(X_holdout)
        preds_ho = winner_model.classes_[np.argmax(proba_ho, axis=1)]

        ho_macro_f1 = float(f1_score(y_holdout, preds_ho, average="macro", zero_division=0))
        ho_bal_acc = float(balanced_accuracy_score(y_holdout, preds_ho))
        ho_acc = float(accuracy_score(y_holdout, preds_ho))
        ho_top3 = compute_top_k_accuracy(y_holdout, proba_ho, winner_model.classes_, k=3)
        cm = confusion_matrix(y_holdout, preds_ho, labels=labels)
        overfit_drop = float(winner_row["macro_f1_mean"] - ho_macro_f1)

        if overfit_drop > OVERFIT_DROP_THRESHOLD:
            overfit_warning = (
                f"تحذير Overfitting: macro-F1 على الـ hold-out ({ho_macro_f1:.3f}) "
                f"أقل من الـ CV ({winner_row['macro_f1_mean']:.3f}) بمقدار {overfit_drop * 100:.1f} نقطة (> 5 نقاط)."
            )
            warnings_list.append(overfit_warning)

        holdout_metrics = {
            "macro_f1": ho_macro_f1,
            "balanced_accuracy": ho_bal_acc,
            "accuracy": ho_acc,
            "top3_accuracy": ho_top3,
            "overfit_drop": overfit_drop,
            "confusion_matrix": cm.tolist(),
        }

        save_confusion_matrix_chart(
            cm, labels, winner_name, ho_macro_f1, is_sample, cm_path
        )

        joblib.dump(winner_model, joblib_path)
        metadata = {
            "selected_model": winner_name,
            "selection_reason": selection["reason"],
            "best_params": json.loads(winner_row["best_params"]),
            "features": FEATURE_SKILLS,
            "labels": labels,
            "random_state": random_state,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "is_sample": is_sample,
            "data_size": {
                "raw_rows": int(len(raw_df)),
                "source_counts": source_counts,
                "labeled_rows": int(len(labeled_df)),
                "train_rows": int(len(X_train)),
                "holdout_rows": int(len(X_holdout)),
                "class_counts": label_summary["final_class_counts"],
                "excluded_small_classes": label_summary["excluded_small_classes"],
                "ambiguous_titles_excluded": label_summary["ambiguous_titles"],
                "unmatched_titles_excluded": label_summary["unmatched_titles"],
            },
            "metrics": {
                "cv": {
                    "macro_f1_mean": winner_row["macro_f1_mean"],
                    "macro_f1_std": winner_row["macro_f1_std"],
                    "balanced_accuracy_mean": winner_row["balanced_accuracy_mean"],
                    "balanced_accuracy_std": winner_row["balanced_accuracy_std"],
                    "accuracy_mean": winner_row["accuracy_mean"],
                    "accuracy_std": winner_row["accuracy_std"],
                    "top3_accuracy_mean": winner_row["top3_accuracy_mean"],
                    "top3_accuracy_std": winner_row["top3_accuracy_std"],
                    "fit_time_s_mean": winner_row["fit_time_s_mean"],
                    "predict_ms_per_sample_mean": winner_row["predict_ms_per_sample_mean"],
                    "model_size_kb": winner_row["model_size_kb"],
                },
                "holdout": holdout_metrics,
            },
            "warnings": warnings_list,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    else:
        for stale in (joblib_path, json_path, cm_path):  # حذف أي موديل قديم لو الحالي فشل يتفوق على الـ baseline
            if os.path.exists(stale):
                os.remove(stale)

    # --- كتابة تقرير المقارنة بصيغة Markdown
    md_lines = ["# مقارنة الموديلات (Model Comparison)", ""]
    if is_sample:
        md_lines.append(
            "> **تنبيه مهم:** البيانات الحالية كلها `source=sample` (تجريبية)، والأرقام التالية للتأكد من عمل الكود وليست أرقام سوق حقيقية."
        )
        md_lines.append("")

    md_lines.append(f"**الموديل المختار:** {selection['reason']}")
    md_lines.append("")

    md_lines.append(
        "| Model | Macro-F1 (CV) | Balanced Acc (CV) | Accuracy (CV) | Top-3 Acc (CV) | Fit Time (s) | Predict (ms/sample) | Size (KB) |"
    )
    md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in results_df.iterrows():
        md_lines.append(
            "| {model} | {f1} | {bal} | {acc} | {top3} | {fit} | {pred} | {size:.2f} |".format(
                model=f"**{r['model']}**" if r["model"] == winner_name and selection["beats_baseline_clearly"] else r["model"],
                f1=format_mean_std(r["macro_f1_mean"], r["macro_f1_std"]),
                bal=format_mean_std(r["balanced_accuracy_mean"], r["balanced_accuracy_std"]),
                acc=format_mean_std(r["accuracy_mean"], r["accuracy_std"]),
                top3=format_mean_std(r["top3_accuracy_mean"], r["top3_accuracy_std"]),
                fit=format_mean_std(r["fit_time_s_mean"], r["fit_time_s_std"], decimals=4),
                pred=format_mean_std(r["predict_ms_per_sample_mean"], r["predict_ms_per_sample_std"], decimals=4),
                size=r["model_size_kb"],
            )
        )

    md_lines.extend([
        "",
        "## تفاصيل البيانات والتنظيف",
        f"- إجمالي الصفوف في `data/jobs.csv`: **{len(raw_df)}** (توزيع `source`: {source_counts})",
        f"- عناوين غير مطابقة مستبعدة: **{label_summary['unmatched_titles']}** | عناوين ملتبسة (أكتر من فئة) مستبعدة: **{label_summary['ambiguous_titles']}**",
        f"- فئات مستبعدة لكونها أقل من {min_samples} عينة: **{label_summary['excluded_small_classes'] or 'لا يوجد'}**",
        f"- العينات النهائية للتدريب والتقييم: **{len(labeled_df)}** (Train 80%: **{len(X_train)}**، Hold-out 20%: **{len(X_holdout)}**)",
        f"- توزيع الفئات النهائي: {label_summary['final_class_counts']}",
        "- التقييم: `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)` على بيانات الـ Train فقط مع GridSearch داخلي (3-fold).",
    ])

    if holdout_metrics is not None:
        md_lines.extend([
            "",
            "## تقييم الفائز على الـ Hold-out (مرة واحدة)",
            f"- **Macro-F1:** {holdout_metrics['macro_f1']:.4f}",
            f"- **Balanced Accuracy:** {holdout_metrics['balanced_accuracy']:.4f}",
            f"- **Accuracy:** {holdout_metrics['accuracy']:.4f}",
            f"- **Top-3 Accuracy:** {holdout_metrics['top3_accuracy']:.4f}",
            f"- **الفرق عن متوسط الـ CV (CV - Hold-out):** {holdout_metrics['overfit_drop']:+.4f}",
        ])

    if warnings_list:
        md_lines.extend(["", "## تحذيرات وملاحظات"])
        for w in warnings_list:
            md_lines.append(f"- {w}")

    md_path = os.path.join(reports_dir, "model_comparison.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return {
        "is_sample": is_sample,
        "source_counts": source_counts,
        "label_summary": label_summary,
        "results_df": results_df,
        "selection": selection,
        "holdout_metrics": holdout_metrics,
        "warnings": warnings_list,
    }


# --- نقطة التشغيل من سطر الأوامر
def main():
    parser = argparse.ArgumentParser(description="Train and compare HireReady role recommendation models.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to jobs.csv")
    parser.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR, help="Directory for report outputs")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory for saved model outputs")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES_PER_CLASS, help="Min samples per role_family")
    args = parser.parse_args()

    out = run_pipeline(
        data_path=args.data,
        reports_dir=args.reports_dir,
        models_dir=args.models_dir,
        min_samples=args.min_samples,
    )
    print(out["selection"]["reason"])
    if out["holdout_metrics"]:
        print(f"Hold-out Macro-F1: {out['holdout_metrics']['macro_f1']:.4f}")
    for w in out["warnings"]:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
