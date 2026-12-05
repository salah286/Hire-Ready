"""HireReady: واجهة Streamlit بتبويبين."""
import html
import os

import pandas as pd
import streamlit as st

from analyzer import (
    CORE,
    USEFUL,
    gap_report,
    load_jobs,
    model_is_available,
    recommend_roles,
    select_jobs,
    skill_stats,
    trending,
)
from skills import SKILLS, project_for
from ui_theme import apply_modern_theme

DATA = os.environ.get("HIREREADY_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jobs.csv"))

st.set_page_config(page_title="HireReady", page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def get_jobs(path, days, mtime):
    return load_jobs(path, days)


# --- إعداد السايدبار: الفترة والمظهر (فاتح / داكن / تلقائي)
days = st.sidebar.radio("الفترة (آخر كام يوم)", [7, 30], index=1)
theme_mode = st.sidebar.radio("المظهر", ["تلقائي", "فاتح", "داكن"], index=0, horizontal=True)
apply_modern_theme(theme_mode)

st.markdown(
    '<div class="hr-hero"><h1>🎯 HireReady</h1>'
    '<p>اعرف ناقصك إيه للسوق، بالأرقام — واكتشف أنسب مسمى لمهاراتك.</p></div>',
    unsafe_allow_html=True,
)

# --- تحميل الداتا وتنبيه البيانات التجريبية
if not os.path.exists(DATA):
    st.error("مفيش داتا. شغّل `python make_sample_data.py` للتجربة أو `python jobs.py` للداتا الحقيقية.")
    st.stop()

jobs = get_jobs(DATA, days, os.path.getmtime(DATA))
is_sample = (not jobs.empty) and bool((jobs["source"] == "sample").all())
if is_sample:
    st.warning("بيانات تجريبية: الأرقام دي مش من السوق الحقيقي. شغّل `python jobs.py` للداتا الحقيقية.")
st.sidebar.write(f"وظايف في الفترة: {len(jobs)}")

tab1, tab2 = st.tabs(["محلل الفجوة", "رادار السوق"])

# ---  Hire ready
# 
with tab1:
    query = st.text_input("المسمى الوظيفي", value="Data Analyst")
    have = st.multiselect("مهاراتك الحالية", sorted(SKILLS), default=[])
    matched = select_jobs(jobs, query)
    stats = skill_stats(matched)
    full, missing, readiness = gap_report(stats, have)
    core_missing = int(((missing["tier"] == CORE)).sum()) if not missing.empty else 0

    c1, c2, c3 = st.columns(3)
    c2.metric("جاهزيتك للسوق", f"{readiness}%")
    c1.metric("وظايف مطابقة", len(matched))
    c3.metric("أساسي ناقص", core_missing)

    if len(matched) < 20:
        st.warning(f"الوظايف المطابقة ({len(matched)}) أقل من 20، النسب ممكن تكون مش دقيقة.")
    if stats.empty:
        st.info("مفيش وظايف مطابقة للمسمى ده في الفترة دي.")
    else:
        st.bar_chart(stats.head(15).set_index("skill")["pct"])
        show = full.rename(columns={"skill": "المهارة", "count": "عدد", "pct": "%", "tier": "التصنيف", "have": "عندك"})
        st.dataframe(show, hide_index=True)
        st.subheader("خطة التعلم (أول 5 ناقصين)")
        if missing.empty:
            st.success("عندك كل المهارات الأساسية والمفيدة.")
        for i, r in missing.head(5).iterrows():
            st.markdown(f"**{i + 1}. {r['skill']}** ({r['pct']}% من الوظايف، {r['tier']})  \nمشروع: {project_for(r['skill'])}")

    # --- اقتراح أنسب المسميات من المهارات (يختفي لو مفيش موديل)
    if model_is_available():
        st.subheader("أنسب مسميات من مهاراتك")
        if not have:
            st.info("اختار مهاراتك الحالية لعرض أنسب المسميات الوظيفية.")
        else:
            recs = recommend_roles(have, top_k=3)
            for rec in recs:
                pct = round(rec["probability"] * 100, 1)
                width = min(100.0, max(0.0, pct))
                role_safe = html.escape(str(rec["role"]))
                st.markdown(
                    f'<div class="hr-role-card">'
                    f'<div class="hr-role-head"><span>{role_safe}</span>'
                    f'<span class="hr-role-pct">{pct}%</span></div>'
                    f'<div class="hr-role-bar"><div class="hr-role-fill" style="width:{width}%"></div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

# ---  رادار السوق
with tab2:
    st.subheader("أكتر 20 مهارة مطلوبة")
    top = skill_stats(jobs).head(20)
    if top.empty:
        st.info("مفيش وظايف في الفترة دي.")
    else:
        st.bar_chart(top.set_index("skill")["pct"])
    st.subheader("المهارات الصاعدة (آخر 7 أيام مقابل باقي الفترة)")
    tr = trending(jobs, 7)
    if tr.empty:
        st.info("مفيش داتا كفاية للمقارنة، اختار فترة 30 يوم.")
    else:
        st.dataframe(tr.head(10), hide_index=True)
