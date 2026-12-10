from pathlib import Path

from streamlit.testing.v1 import AppTest

from agents import load_users

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "app.py")


def test_app_login_real_user_and_search(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    users_by_id = {u.user_id: u for u in load_users(ROOT / "data" / "users.csv")}
    target_uid = "U003"

    at = AppTest.from_file(APP_PATH, default_timeout=45).run()
    assert not at.exception
    assert at.session_state["active_user"] is None

    at.selectbox(key="login_profile").select(target_uid)
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["active_user"] == target_uid
    assert at.session_state["category_choice"] == users_by_id[target_uid].preferred_category

    at.text_input(key="preferences").set_value("mascara")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert not at.error
    assert not at.warning
    assert len(at.metric) == 3

    at.toggle(key="only_selected_category").set_value(True).run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) == 3
