from pathlib import Path

from streamlit.testing.v1 import AppTest

from agents.store import ensure_store_ready

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(ROOT / "app.py")


def test_guest_browse_search_cart_register_checkout_and_review(monkeypatch, tmp_path: Path):
    test_db = tmp_path / "test_app.db"
    ensure_store_ready(db_path=test_db, data_dir=ROOT / "data")

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setattr("agents.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("agents.database.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("agents.store.DEFAULT_DB_PATH", test_db)

    # 1. Guest lands directly on Home without login wall
    at = AppTest.from_file(APP_PATH, default_timeout=45).run()
    assert not at.exception
    assert at.session_state["active_user"] is None
    assert at.session_state["active_section"] == "Home"

    # 2. Guest searches for "mascara"
    at.text_input(key="preferences").set_value("mascara")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Recommendations"
    assert not at.error
    assert len(at.metric) == 3

    # 3. Guest opens product detail and adds to bag
    detail_buttons = [btn for btn in at.button if (btn.key or "").startswith("detail_rec_")]
    assert detail_buttons
    detail_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Detail"

    add_detail_btn = next(btn for btn in at.button if (btn.key or "").startswith("detail_add_"))
    add_detail_btn.click().run()
    assert not at.exception
    assert sum(at.session_state["guest_cart"].values()) == 1

    # 4. Guest opens Cart and clicks "Sign in to checkout" -> redirected to Login
    at.button(key="open_cart").click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Cart"

    at.button(key="guest_checkout_btn").click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Login"
    assert at.session_state["post_login_section"] == "Checkout"

    # 5. User registers a new account -> merges cart and proceeds to Checkout
    at.text_input(key="reg_name").set_value("Guest Buyer")
    at.text_input(key="reg_user").set_value("guest_buyer_1")
    at.text_input(key="reg_pass").set_value("pass1234")
    at.text_input(key="reg_confirm").set_value("pass1234")
    at.form_submit_button[2].click().run()
    assert not at.exception
    assert at.session_state["active_user"] is not None
    assert at.session_state["active_section"] == "Checkout"
    assert at.session_state["guest_cart"] == {}

    # 6. Place order -> Account -> Confirm received -> Submit review -> Sign out
    at.text_input(key="checkout_phone").set_value("0901234567")
    at.text_area(key="checkout_address").set_value("123 Nguyen Trai, District 1")
    at.form_submit_button[1].click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Account"
    assert at.session_state["last_order_id"].startswith("ORD-")

    deliver_btn = next(btn for btn in at.button if (btn.key or "").startswith("deliver_"))
    deliver_btn.click().run()
    assert not at.exception

    rtitle_input = next(inp for inp in at.text_input if (inp.key or "").startswith("rtitle_"))
    rtitle_input.set_value("Very satisfied")
    submit_rev_btn = next(btn for btn in at.form_submit_button if btn.label == "Submit review")
    submit_rev_btn.click().run()
    assert not at.exception
    assert not at.error

    at.button(key="logout_btn").click().run()
    assert not at.exception
    assert at.session_state["active_user"] is None
    assert at.session_state["active_section"] == "Home"


def test_quick_demo_profile_login_and_search_history(monkeypatch, tmp_path: Path):
    test_db = tmp_path / "test_demo_profile.db"
    ensure_store_ready(db_path=test_db, data_dir=ROOT / "data")

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setattr("agents.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("agents.database.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr("agents.store.DEFAULT_DB_PATH", test_db)

    at = AppTest.from_file(APP_PATH, default_timeout=45).run()
    at.button(key="open_login").click().run()
    assert at.session_state["active_section"] == "Login"

    at.selectbox(key="login_profile").select("U003")
    demo_btn = next(
        btn for btn in at.form_submit_button if btn.label == "Continue with demo profile"
    )
    demo_btn.click().run()
    assert not at.exception
    assert at.session_state["active_user"] == "U003"
    assert at.session_state["active_section"] == "Home"

    at.text_input(key="preferences").set_value("eyeshadow")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert not at.error

    at.button(key="open_account").click().run()
    assert not at.exception
    assert at.session_state["active_section"] == "Account"
    assert any((btn.key or "").startswith("re_search_") for btn in at.button)
