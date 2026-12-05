"""بيشغّل الواجهة بدون متصفح ويجرّب سيناريوهات. python tests_app.py"""
import os
import tempfile

import make_sample_data

d = tempfile.mkdtemp()
path = os.path.join(d, "jobs.csv")
make_sample_data.make().to_csv(path, index=False)
os.environ["HIREREADY_DATA"] = path

from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file("app.py", default_timeout=60).run()
assert not at.exception, at.exception
assert len(at.tabs) == 2, len(at.tabs)
assert [t.label for t in at.tabs] == ["محلل الفجوة", "رادار السوق"]
assert any("بيانات تجريبية" in w.value for w in at.warning)
m = {x.label: x.value for x in at.metric}
assert m["وظايف مطابقة"] == "80" or int(m["وظايف مطابقة"]) >= 60, m
assert m["جاهزيتك للسوق"] == "0.0%", m

# --- اختيار مهارات والتحقق من الجاهزية وقسم المسميات
at.multiselect[0].set_value(["sql", "excel"]).run()
assert not at.exception, at.exception
ready = float({x.label: x.value for x in at.metric}["جاهزيتك للسوق"].rstrip("%"))
assert ready > 40, ready
if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "best_model.joblib")):
    assert any("أنسب مسميات من مهاراتك" in sh.value for sh in at.subheader)
    assert any("Data Analyst" in m.value and "%" in m.value for m in at.markdown)

# --- مسمى بدون وظائف مطابقة وفترة 7 أيام
at.text_input[0].set_value("Astronaut").run()
assert not at.exception, at.exception
assert any("أقل من 20" in w.value for w in at.warning)

at.radio[0].set_value(7).run()
assert not at.exception, at.exception

# --- التبديل بين المظهر الفاتح والداكن والتلقائي
for mode, expected_scheme in [("فاتح", "color-scheme: light;"), ("داكن", "color-scheme: dark;"), ("تلقائي", "color-scheme: light dark;")]:
    at.radio[1].set_value(mode).run()
    assert not at.exception, at.exception
    assert any(expected_scheme in m.value for m in at.markdown), mode

# --- اختفاء قسم المسميات عند غياب الموديل المحفوظ
empty_models = os.path.join(d, "empty_models")
os.makedirs(empty_models, exist_ok=True)
os.environ["HIREREADY_MODELS_DIR"] = empty_models  # توجيه لمجلد فاضي لتجربة غياب الموديل
at_no_model = AppTest.from_file("app.py", default_timeout=60).run()
assert not at_no_model.exception, at_no_model.exception
assert not any("أنسب مسميات من مهاراتك" in sh.value for sh in at_no_model.subheader)

print("app OK")
