"""قائمة المهارات واستخراجها من نص الوظيفة بـ regex بحدود كلمات."""
import re

# اسم أساسي -> أسماء بديلة (بحروف صغيرة)
SKILLS = {
    "sql": ["sql", "t-sql", "pl/sql", "postgresql", "postgres", "sql server"],
    "python": ["python"],
    "r": ["rstudio", "r programming", "r language"],
    "excel": ["excel", "spreadsheets"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "looker": ["looker"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "llm": ["llm", "llms", "large language models"],
    "statistics": ["statistics", "statistical"],
    "a/b testing": ["a/b testing", "a/b tests", "ab testing", "experimentation"],
    "etl": ["etl", "elt"],
    "airflow": ["airflow"],
    "dbt": ["dbt"],
    "spark": ["spark", "pyspark"],
    "kafka": ["kafka"],
    "hadoop": ["hadoop"],
    "snowflake": ["snowflake"],
    "bigquery": ["bigquery"],
    "redshift": ["redshift"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "git": ["git", "github", "gitlab"],
    "linux": ["linux"],
    "ci/cd": ["ci/cd", "cicd", "jenkins", "github actions"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript"],
    "node.js": ["node.js", "nodejs", "node js"],
    "react": ["react", "react.js", "reactjs"],
    "vue": ["vue", "vue.js"],
    "angular": ["angular"],
    "html/css": ["html", "css", "html5", "css3"],
    "java": ["java"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "c++": ["c++"],
    "c#": ["c#", ".net", "dotnet"],
    "go": ["golang"],
    "rust": ["rust"],
    "php": ["php", "laravel"],
    "ruby": ["ruby", "rails", "ruby on rails"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "rest api": ["rest", "restful", "rest api", "rest apis"],
    "graphql": ["graphql"],
    "microservices": ["microservices"],
    "agile": ["agile", "scrum"],
    "jira": ["jira"],
    "figma": ["figma"],
    "data visualization": ["data visualization", "data visualisation", "dashboards"],
    "data modeling": ["data modeling", "data modelling"],
    "data warehouse": ["data warehouse", "data warehousing"],
    "communication": ["communication skills", "stakeholder management", "stakeholders"],
    "google analytics": ["google analytics", "ga4"],
    "security": ["cybersecurity", "infosec", "penetration testing"],
}

_PATTERNS = {
    name: re.compile(
        r"(?<![a-z0-9+#.])(?:" + "|".join(re.escape(a) for a in alts) + r")(?![a-z0-9+#])"
    )
    for name, alts in SKILLS.items()
}

# مشروع مقترح لكل مهارة (للمهارات اللي مش هنا بيتولّد اقتراح عام)
PROJECTS = {
    "sql": "حلّل داتا مبيعات في PostgreSQL: 10 استعلامات بـ JOIN وwindow functions.",
    "python": "سكربت يسحب داتا من API وينضّفها ويطلّع تقرير CSV.",
    "excel": "لوحة Excel بجداول Pivot ودوال XLOOKUP لداتا مصاريف حقيقية.",
    "tableau": "لوحة Tableau Public من داتا عامة وانشرها.",
    "power bi": "تقرير Power BI بمقاييس DAX من داتا مبيعات.",
    "pandas": "نضّف داتا مزدحمة بـ pandas ووثّق كل خطوة في Notebook.",
    "statistics": "حلّل اختبار فرضيات (t-test) على داتا حقيقية واشرح النتيجة.",
    "a/b testing": "حاكي تجربة A/B واحسب الدلالة الإحصائية وحجم العينة.",
    "machine learning": "موديل تنبؤ بسيط بـ scikit-learn مع تقييم وCross-validation.",
    "scikit-learn": "قارن 3 موديلات تصنيف على نفس الداتا بمقاييس واضحة.",
    "airflow": "DAG يومي يسحب داتا ويحمّلها في قاعدة بيانات.",
    "dbt": "حوّل استعلامات SQL لموديلات dbt مع اختبارات.",
    "spark": "عالج ملف كبير بـ PySpark وقارن الزمن مع pandas.",
    "docker": "غلّف مشروعك في Docker وشغّله بأمر واحد.",
    "git": "ارفع مشروعك على GitHub بـ README وcommits مرتبة.",
    "aws": "انشر تطبيق صغير على AWS (S3 + Lambda أو EC2).",
    "data visualization": "ارسم 5 رسومات تحكي قصة من داتا واحدة.",
    "etl": "خط ETL صغير: استخراج من API وتحويل وتحميل في SQLite.",
}


def project_for(skill):
    return PROJECTS.get(skill, f"ابنِ مشروع صغير يستخدم {skill} فعلاً وانشره على GitHub.")


def extract_skills(text):
    """بترجع قائمة مرتبة بأسماء المهارات الأساسية الموجودة في النص."""
    if not isinstance(text, str) or not text:
        return []
    t = text.lower()
    return sorted(name for name, pat in _PATTERNS.items() if pat.search(t))
