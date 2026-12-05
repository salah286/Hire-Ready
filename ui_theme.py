"""تنسيق الواجهة الحديثة ودعم الوضع الفاتح والداكن وتلقائي النظام."""
import streamlit as st

# --- ألوان التصميم للوضعين (تباين >= 4.5:1 للنصوص)
_LIGHT_VARS = """
  --hr-bg: #f8fafc;
  --hr-surface: #ffffff;
  --hr-surface-2: #f1f5f9;
  --hr-text: #0f172a;
  --hr-muted: #475569;
  --hr-border: #cbd5e1;
  --hr-accent: #2563eb;
  --hr-accent-2: #0ea5e9;
  --hr-accent-soft: rgba(37, 99, 235, 0.10);
  --hr-shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.04);
  --hr-scroll-track: #e2e8f0;
  --hr-scroll-thumb: #64748b;
"""

_DARK_VARS = """
  --hr-bg: #0b1120;
  --hr-surface: #111827;
  --hr-surface-2: #1e293b;
  --hr-text: #f1f5f9;
  --hr-muted: #94a3b8;
  --hr-border: #334155;
  --hr-accent: #60a5fa;
  --hr-accent-2: #38bdf8;
  --hr-accent-soft: rgba(96, 165, 250, 0.16);
  --hr-shadow: 0 1px 3px rgba(0, 0, 0, 0.35), 0 10px 28px rgba(0, 0, 0, 0.28);
  --hr-scroll-track: #1e293b;
  --hr-scroll-thumb: #64748b;
"""


def _root_theme_block(mode: str) -> str:
    if mode == "فاتح":
        return f":root {{ color-scheme: light; {_LIGHT_VARS} }}"
    if mode == "داكن":
        return f":root {{ color-scheme: dark; {_DARK_VARS} }}"
    # تلقائي: يتبع تفضيل النظام عبر prefers-color-scheme
    return f"""
    :root {{
      color-scheme: light dark;
      {_LIGHT_VARS}
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        {_DARK_VARS}
      }}
    }}
    """


def apply_modern_theme(mode: str = "تلقائي") -> None:
    """حقن CSS حديث متجاوب مع الوضع المختار (فاتح / داكن / تلقائي)."""
    css = f"""
    <style>
    {_root_theme_block(mode)}

    html, body {{
      accent-color: var(--hr-accent);
      scrollbar-color: var(--hr-scroll-thumb) var(--hr-scroll-track);
    }}

    /* --- خلفية التطبيق والسايدبار */
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main {{
      background-color: var(--hr-bg) !important;
      color: var(--hr-text) !important;
      font-family: "Segoe UI", "Tahoma", system-ui, -apple-system, sans-serif;
    }}
    [data-testid="stHeader"] {{
      background-color: transparent !important;
    }}
    [data-testid="stSidebar"] {{
      background-color: var(--hr-surface) !important;
      border-inline-end: 1px solid var(--hr-border);
    }}
    [data-testid="stSidebar"] * {{
      color: var(--hr-text);
    }}

    /* --- بانر العنوان العلوي */
    .hr-hero {{
      background: linear-gradient(135deg, var(--hr-accent-soft), transparent 70%), var(--hr-surface);
      border: 1px solid var(--hr-border);
      border-radius: 16px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 1.2rem;
      box-shadow: var(--hr-shadow);
    }}
    .hr-hero h1 {{
      margin: 0 0 0.25rem 0;
      font-size: 1.9rem;
      font-weight: 700;
      color: var(--hr-text);
      letter-spacing: -0.02em;
    }}
    .hr-hero p {{
      margin: 0;
      color: var(--hr-muted);
      font-size: 0.98rem;
    }}

    /* --- كروت المقاييس (Metrics) */
    [data-testid="stMetric"] {{
      background-color: var(--hr-surface);
      border: 1px solid var(--hr-border);
      border-radius: 14px;
      padding: 0.95rem 1.1rem;
      box-shadow: var(--hr-shadow);
      transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    [data-testid="stMetric"]:hover {{
      transform: translateY(-2px);
      border-color: var(--hr-accent);
    }}
    [data-testid="stMetricLabel"] p {{
      color: var(--hr-muted) !important;
      font-weight: 600;
    }}
    [data-testid="stMetricValue"] {{
      color: var(--hr-text) !important;
    }}

    /* --- التبويبات الحديثة (Tabs) */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {{
      gap: 0.5rem;
      background-color: var(--hr-surface-2);
      padding: 0.35rem;
      border-radius: 12px;
      border: 1px solid var(--hr-border);
    }}
    [data-testid="stTabs"] [data-baseweb="tab"] {{
      border-radius: 9px;
      padding: 0.45rem 1rem;
      color: var(--hr-muted);
      font-weight: 600;
    }}
    [data-testid="stTabs"] [aria-selected="true"] {{
      background-color: var(--hr-surface) !important;
      color: var(--hr-accent) !important;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
      display: none;
    }}

    /* --- حقول الإدخال والجداول والتنبيهات */
    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div {{
      background-color: var(--hr-surface) !important;
      border-color: var(--hr-border) !important;
      border-radius: 10px !important;
      color: var(--hr-text) !important;
    }}
    [data-baseweb="input"] input,
    [data-baseweb="select"] input,
    [data-baseweb="select"] span {{
      color: var(--hr-text) !important;
    }}
    [data-testid="stDataFrame"],
    [data-testid="stAlert"] {{
      border-radius: 12px;
    }}
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {{
      color: var(--hr-text);
    }}

    /* --- كارت توصية المسمى الوظيفي */
    .hr-role-card {{
      background-color: var(--hr-surface);
      border: 1px solid var(--hr-border);
      border-radius: 12px;
      padding: 0.75rem 1rem;
      margin-bottom: 0.55rem;
      box-shadow: var(--hr-shadow);
    }}
    .hr-role-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-weight: 600;
      color: var(--hr-text);
      margin-bottom: 0.4rem;
    }}
    .hr-role-pct {{
      background-color: var(--hr-accent-soft);
      color: var(--hr-accent);
      padding: 0.15rem 0.55rem;
      border-radius: 999px;
      font-size: 0.85rem;
    }}
    .hr-role-bar {{
      height: 7px;
      border-radius: 999px;
      background-color: var(--hr-surface-2);
      overflow: hidden;
    }}
    .hr-role-fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--hr-accent), var(--hr-accent-2));
    }}

    /* --- دعم وضع التباين العالي (Forced Colors) */
    @media (forced-colors: active) {{
      .hr-hero,
      .hr-role-card,
      [data-testid="stMetric"] {{
        border: 1px solid CanvasText;
        box-shadow: none;
      }}
      .hr-role-fill {{
        background: Highlight;
      }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
