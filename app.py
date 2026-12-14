from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from textwrap import shorten

import streamlit as st

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    DEFAULT_DB_PATH,
    CoordinatorAgent,
    Product,
    QueryParser,
    Recommendation,
    StructuredQuery,
    User,
    get_user_interactions,
    load_products_from_db,
    load_users_from_db,
)
from agents.evaluation_agent import EvaluationMetrics
from agents.store import (
    authenticate_account,
    ensure_store_ready,
    get_account_by_user_id,
    get_cart,
    get_product_reviews,
    get_reviewed_product_ids_for_user,
    get_search_history,
    get_user_orders,
    mark_order_delivered,
    merge_guest_cart,
    place_order,
    record_search,
    register_account,
    set_cart_item,
    submit_product_review,
)

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ASSET_DIR = ROOT / "assets"
DB_PATH = DEFAULT_DB_PATH
HERO_IMAGE = ASSET_DIR / "hero-store.png"
PRODUCT_IMAGE_FALLBACK = ASSET_DIR / "product-placeholder.png"

ANY_CATEGORY = "Any category"
MODEL_OPTIONS = {"Current model": False, "Baseline model": True}


@st.cache_resource
def init_database_once(db_path_str: str) -> bool:
    ensure_store_ready(db_path=db_path_str, data_dir=DATA_DIR)
    return True


@st.cache_data
def get_catalog(db_path_str: str) -> tuple[Product, ...]:
    init_database_once(db_path_str)
    return tuple(load_products_from_db(db_path_str))


@st.cache_data
def get_users(db_path_str: str) -> tuple[User, ...]:
    init_database_once(db_path_str)
    return tuple(load_users_from_db(db_path_str))


@st.cache_resource
def get_coordinator(use_baseline: bool, db_path_str: str) -> CoordinatorAgent:
    config = BASELINE_CONFIG if use_baseline else DEFAULT_CONFIG
    return CoordinatorAgent(list(get_catalog(db_path_str)), config=config)


@st.cache_resource
def get_query_parser(db_path_str: str) -> QueryParser:
    return QueryParser(list(get_catalog(db_path_str)))


def refresh_catalog_caches() -> None:
    get_catalog.clear()
    get_users.clear()


def shorten_text(text: str, width: int) -> str:
    return shorten(text, width=width, placeholder="…")


def format_price(price_vnd: int) -> str:
    return "Price unavailable" if price_vnd <= 0 else f"₫{price_vnd:,.0f}"


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def display_explanation(text: str) -> str:
    """Translate the current explanation templates for the English storefront."""
    translations = (
        ("Cùng danh mục ", "Same category: "),
        (", đúng danh mục bạn ưu tiên", " and matches your preferred category"),
        ("Khớp danh mục ưu tiên ", "Matches your preferred category: "),
        ("Cùng thương hiệu ", "Same brand: "),
        ("Chung chủ đề: ", "Shared topics: "),
        ("Khớp từ khóa: ", "Matched keywords: "),
        ("Nội dung rất gần với sản phẩm bạn chọn", "Product details closely match your selected item"),
        ("Nội dung có liên quan với sản phẩm bạn chọn", "Product details relate to your selected item"),
        (
            "Nội dung có một số điểm tương đồng với sản phẩm bạn chọn",
            "Product details share a few features with your selected item",
        ),
        ("Nội dung rất gần với mô tả sở thích của bạn", "Product details closely match your search"),
        ("Nội dung có liên quan với mô tả sở thích của bạn", "Product details relate to your search"),
        (
            "Nội dung có một số điểm tương đồng với mô tả sở thích của bạn",
            "Product details share a few features with your search",
        ),
        ("độ tương đồng TF-IDF", "TF-IDF similarity"),
    )
    translated = text
    for source, target in translations:
        translated = translated.replace(source, target)
    if translated == text and re.search(r"[À-ỹĐđ]", text):
        return "Recommended because its product details match your search."
    return translated


def init_session_state(default_user_id: str) -> None:
    defaults = {
        "active_user": None,
        "login_profile": default_user_id,
        "active_section": "Home",
        "post_login_section": "Home",
        "selected_product_id": "",
        "preferences": "",
        "seed_choice": "",
        "category_choice": ANY_CATEGORY,
        "result_filter_category": ANY_CATEGORY,
        "only_selected_category": False,
        "sort_mode": "Best match",
        "limit": 6,
        "model_mode": "Current model",
        "has_submitted": False,
        "guest_cart": {},
        "guest_search_history": [],
        "last_order_id": "",
        "flash_message": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _complete_login(user_id: str, users_by_id: dict[str, User]) -> None:
    guest_cart: dict[str, int] = st.session_state.get("guest_cart") or {}
    if guest_cart:
        merge_guest_cart(user_id, guest_cart, db_path=DB_PATH)
        st.session_state["guest_cart"] = {}

    st.session_state["active_user"] = user_id
    st.session_state["login_profile"] = user_id
    user = users_by_id.get(user_id)
    if user and user.preferred_category:
        st.session_state["category_choice"] = user.preferred_category
    else:
        st.session_state["category_choice"] = ANY_CATEGORY
    st.session_state["result_filter_category"] = ANY_CATEGORY
    target = st.session_state.get("post_login_section") or "Home"
    st.session_state["post_login_section"] = "Home"
    st.session_state["active_section"] = target


def login_demo_profile(users_by_id: dict[str, User]) -> None:
    user_id = st.session_state["login_profile"]
    _complete_login(user_id, users_by_id)


def logout_user() -> None:
    st.session_state["active_user"] = None
    st.session_state["active_section"] = "Home"
    st.session_state["post_login_section"] = "Home"
    st.session_state["flash_message"] = "Signed out. You are now browsing as a guest."


def submit_search() -> None:
    query = (st.session_state.get("preferences") or "").strip()
    active_user = st.session_state.get("active_user")
    if query:
        if active_user:
            record_search(
                active_user,
                query_text=query,
                seed_product_id=st.session_state.get("seed_choice") or "",
                category_filter=st.session_state.get("category_choice") or "",
                db_path=DB_PATH,
            )
        else:
            history: list[str] = list(st.session_state.get("guest_search_history") or [])
            if not history or history[0] != query:
                st.session_state["guest_search_history"] = [query, *history][:5]
    st.session_state["has_submitted"] = True
    st.session_state["active_section"] = "Recommendations"


def select_category(category: str) -> None:
    st.session_state["preferences"] = category
    st.session_state["category_choice"] = category
    st.session_state["result_filter_category"] = category
    st.session_state["only_selected_category"] = True
    st.session_state["has_submitted"] = True
    st.session_state["active_section"] = "Recommendations"


def select_seed(product_id: str) -> None:
    st.session_state["seed_choice"] = product_id
    st.session_state["preferences"] = ""
    st.session_state["result_filter_category"] = ANY_CATEGORY
    st.session_state["only_selected_category"] = False
    st.session_state["has_submitted"] = True
    st.session_state["active_section"] = "Recommendations"


def open_product_detail(product_id: str) -> None:
    st.session_state["selected_product_id"] = product_id
    st.session_state["active_section"] = "Detail"


def select_home() -> None:
    st.session_state["active_section"] = "Home"


def open_catalog() -> None:
    st.session_state["active_section"] = "Catalog"


def open_cart() -> None:
    st.session_state["active_section"] = "Cart"


def open_login(next_section: str = "Home") -> None:
    st.session_state["post_login_section"] = next_section
    st.session_state["active_section"] = "Login"


def open_account() -> None:
    if st.session_state.get("active_user"):
        st.session_state["active_section"] = "Account"
    else:
        open_login("Account")


def get_active_cart() -> dict[str, int]:
    active_user = st.session_state.get("active_user")
    if active_user:
        return get_cart(active_user, db_path=DB_PATH)
    return dict(st.session_state.get("guest_cart") or {})


def add_to_cart(product_id: str, quantity: int = 1) -> None:
    qty = max(1, int(quantity))
    active_user = st.session_state.get("active_user")
    if active_user:
        current = get_cart(active_user, db_path=DB_PATH)
        set_cart_item(active_user, product_id, current.get(product_id, 0) + qty, db_path=DB_PATH)
    else:
        cart = dict(st.session_state.get("guest_cart") or {})
        cart[product_id] = cart.get(product_id, 0) + qty
        st.session_state["guest_cart"] = cart


def update_cart_quantity(product_id: str, new_quantity: int) -> None:
    active_user = st.session_state.get("active_user")
    if active_user:
        set_cart_item(active_user, product_id, new_quantity, db_path=DB_PATH)
    else:
        cart = dict(st.session_state.get("guest_cart") or {})
        if new_quantity <= 0:
            cart.pop(product_id, None)
        else:
            cart[product_id] = int(new_quantity)
        st.session_state["guest_cart"] = cart


def buy_now(product_id: str, quantity: int = 1) -> None:
    add_to_cart(product_id, quantity=quantity)
    if st.session_state.get("active_user"):
        st.session_state["active_section"] = "Checkout"
    else:
        open_login("Checkout")


def inject_storefront_styles() -> None:
    st.html(
        """
        <style>
          .stApp { background: #f6f7fb; color: #1c2037; }
          [data-testid="stHeader"] { background: transparent; }
          [data-testid="stMainBlockContainer"] { max-width: 1440px; padding-top: .3rem; }
          .st-key-top_strip { background: #1d2142; color: #fff; border-radius: 8px 8px 0 0; padding: 0 1rem; }
          .st-key-top_strip p { color: #f6f5ff; font-size: .78rem; margin: .15rem 0; }
          .st-key-store_header { background: #fff; padding: .25rem .75rem; border-bottom: 1px solid #e8eaf1; }
          .st-key-store_header h2 { margin: 0; color: #222541; }
          .nova-logo { display: flex; align-items: center; justify-content: flex-start; gap: .65rem; height: 3.5rem; width: 100%; margin: 0; padding: 0; color: #20233d; font-weight: 800; font-size: 1.35rem; letter-spacing: -.04em; line-height: 1; }
          .nova-logo-mark { display: flex; flex: 0 0 2.55rem; align-items: center; justify-content: center; width: 2.55rem; height: 2.55rem; margin: 0; padding: 0; border-radius: .8rem; color: #fff; background: linear-gradient(135deg,#7768ff,#5144d5); font-size: 1.55rem; line-height: 1; box-shadow: 0 4px 10px rgba(92,78,220,.2); }
          .nova-logo-word { display: flex; flex-direction: column; justify-content: center; min-width: 0; line-height: 1; }
          .nova-logo-word small { display: block; margin: .3rem 0 0; padding: 0; font-size: .43rem; line-height: 1; letter-spacing: .16em; color: #83879a; font-weight: 700; }
          .st-key-search_shell { background: #fafbfe; border: 1px solid #dfe2ec; border-radius: 14px; padding: .25rem .65rem; }
          .st-key-search_shell [data-testid="stTextInput"] input { border: 0; background: transparent; }
          .st-key-category_nav { background: #fff; border-bottom: 1px solid #e7e9f0; padding: 0 .5rem .25rem; }
          .st-key-category_nav button { background: transparent; border: 0; border-radius: 0; color: #73778c; font-size: .82rem; }
          .st-key-category_nav button:hover { color: #6556e8; background: #f5f3ff; }
          .st-key-nova_hero { background: linear-gradient(112deg, #202341 0%, #34376f 57%, #514c9c 100%); color: #fff; border-radius: 20px; padding: 2.2rem 2.6rem; margin: 1.4rem 0 2.2rem; }
          .st-key-nova_hero h1, .st-key-nova_hero p, .st-key-nova_hero [data-testid="stCaptionContainer"] { color: #fff !important; }
          .st-key-nova_hero h1 { font-size: clamp(2rem, 3.2vw, 3.15rem); line-height: 1.08; }
          .st-key-nova_hero [data-testid="stImage"] img { border-radius: 18px; }
          [class*="st-key-category_tile_"] { background: #fff; border: 1px solid #e7e9f1; border-radius: 14px; padding: .55rem; }
          [class*="st-key-product_card_"] { background: #fff; border: 1px solid #e5e8f0; border-radius: 16px; padding: .7rem; box-shadow: 0 3px 12px rgba(31, 36, 69, .035); }
          [class*="st-key-product_card_"] [data-testid="stImage"] img { border-radius: 12px; aspect-ratio: 1 / .88; object-fit: cover; }
          [class*="st-key-product_card_"] h3 { font-size: 1rem; line-height: 1.3; min-height: 2.5rem; }
          [class*="st-key-product_card_"] [data-testid="stButton"] button { border-radius: 10px; }
          .st-key-feature_band { background: #eceaff; border-radius: 16px; padding: .8rem 1.1rem; margin: 1.5rem 0; }
          .st-key-feature_band p { margin-bottom: 0; }
          .st-key-store_footer { border-top: 1px solid #e5e8f0; margin-top: 2.5rem; padding-top: .8rem; color: #797d90; }
          [data-testid="stSidebar"] { background: #fff; }
          @media (max-width: 760px) {
            .st-key-nova_hero { padding: 1.3rem; }
            .st-key-nova_hero h1 { font-size: 2rem; }
            [class*="st-key-product_card_"] { padding: .45rem; }
          }
        </style>
        """
    )


def run_recommendation(
    coordinator: CoordinatorAgent,
    user_id: str | None,
    seed_product_id: str | None,
    preferences: str,
    preferred_category: str | None,
    limit: int,
    only_selected_category: bool,
    result_filter_category: str,
) -> tuple[list[Recommendation], EvaluationMetrics, bool, dict]:
    parse_result = get_query_parser(str(DB_PATH)).parse(
        preferences,
        seed_product_id=seed_product_id,
    )
    if not parse_result.understood:
        if parse_result.reason == "unsupported_language":
            message = "Please search in English; this demo currently supports English queries."
        elif parse_result.reason == "no_product_terms":
            message = "I couldn’t identify a product or catalog term. Try naming a product, category, or feature."
        else:
            message = "Enter a search request or choose a starting product."
        raise ValueError(message)

    hard_category = result_filter_category != ANY_CATEGORY
    if hard_category:
        category = result_filter_category
    elif only_selected_category and preferred_category is not None:
        category = preferred_category
    else:
        category = parse_result.query.category or preferred_category
    strict_filter = hard_category or (only_selected_category and category is not None)
    query = replace(parse_result.query, category=category)

    interactions = get_user_interactions(user_id, db_path=DB_PATH) if user_id else []
    recommendations, metrics, trace = coordinator.recommend_for_user(
        user_id=user_id or "GUEST",
        query=query,
        interactions=interactions,
        limit=limit,
        only_in_category=strict_filter,
    )
    trace_extra = {
        **trace.extra,
        "parser_status": parse_result.status,
        "parser_warnings": list(parse_result.warnings),
    }
    return recommendations, metrics, strict_filter, trace_extra


def get_home_recommendations(
    coordinator: CoordinatorAgent,
    products: tuple[Product, ...],
    current_user: User | None,
    limit: int = 4,
) -> tuple[list[Recommendation], str]:
    """Build personalized or content-based home page recommendations."""
    if current_user is not None:
        interactions = get_user_interactions(current_user.user_id, db_path=DB_PATH)
        recent_searches = get_search_history(current_user.user_id, limit=1, db_path=DB_PATH)
        if recent_searches and recent_searches[0].query_text:
            query = StructuredQuery(
                keywords=recent_searches[0].query_text,
                category=current_user.preferred_category or None,
            )
            recs, _, _ = coordinator.recommend_for_user(
                user_id=current_user.user_id,
                query=query,
                interactions=interactions,
                limit=limit,
            )
            return recs, f"Based on your recent search “{recent_searches[0].query_text}”"

        positives = [i for i in interactions if i.rating >= 4.0]
        if positives:
            query = StructuredQuery(category=current_user.preferred_category or None)
            recs, _, _ = coordinator.recommend_for_user(
                user_id=current_user.user_id,
                query=query,
                interactions=interactions,
                limit=limit,
            )
            return recs, f"Tailored to your positive ratings in {current_user.preferred_category or 'the catalog'}"

        fallback_cat = current_user.preferred_category or "Hair Care"
        recs, _, _ = coordinator.recommend_for_user(
            user_id=current_user.user_id,
            query=StructuredQuery(keywords=fallback_cat, category=current_user.preferred_category or None),
            interactions=interactions,
            limit=limit,
        )
        return recs, f"Suggested for your preferred category ({fallback_cat})"

    guest_searches: list[str] = st.session_state.get("guest_search_history") or []
    if guest_searches:
        parse_res = get_query_parser(str(DB_PATH)).parse(guest_searches[0])
        if parse_res.understood:
            recs, _, _ = coordinator.recommend_for_user(
                user_id="GUEST",
                query=parse_res.query,
                interactions=[],
                limit=limit,
            )
            return recs, f"Because you searched for “{guest_searches[0]}”"

    top_seed = sorted(products, key=lambda item: (item.rating, item.review_count), reverse=True)[0]
    recs, _, _ = coordinator.recommend_for_user(
        user_id="GUEST",
        query=StructuredQuery(seed_product_id=top_seed.product_id),
        interactions=[],
        limit=limit,
    )
    return recs, f"Similar to top-rated {shorten_text(top_seed.title, 42)}"


def render_top_strip(current_user: User | None) -> None:
    with st.container(key="top_strip"):
        left, right = st.columns([2.5, 1], vertical_alignment="center")
        with left:
            st.caption("✦ NOVA SMART COMMERCE — Discover a smarter shopping experience")
        with right:
            if current_user is not None:
                acc = get_account_by_user_id(current_user.user_id, db_path=DB_PATH)
                label = acc.display_name if acc else current_user.user_id
                st.caption(f"Signed in as {label} ({current_user.user_id})")
            else:
                st.caption("Browsing as Guest · Sign in when ready to checkout")


def render_header(
    current_user: User | None,
    products: tuple[Product, ...],
) -> None:
    render_top_strip(current_user)
    cart_count = sum(get_active_cart().values())

    with st.container(key="store_header"):
        if current_user is not None:
            brand_col, search_col, cart_col, account_col, logout_col = st.columns(
                [1.1, 4.0, 0.9, 1.15, 0.85], vertical_alignment="center"
            )
        else:
            brand_col, search_col, cart_col, login_col = st.columns(
                [1.1, 4.4, 0.95, 1.35], vertical_alignment="center"
            )

        with brand_col:
            st.html(
                '<div class="nova-logo"><span class="nova-logo-mark">✦</span>'
                '<span class="nova-logo-word">nova.<small>SMART COMMERCE</small></span></div>'
            )

        with search_col:
            with st.container(key="search_shell"):
                with st.form("product_search_form", border=False):
                    input_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
                    with input_col:
                        st.text_input(
                            "Search products",
                            placeholder="Search products, brands, or describe what you need…",
                            key="preferences",
                            label_visibility="collapsed",
                        )
                    with button_col:
                        st.form_submit_button(
                            "Search",
                            type="primary",
                            icon=":material/arrow_forward:",
                            width="stretch",
                            on_click=submit_search,
                        )

        with cart_col:
            st.button(
                f"Cart · {cart_count}",
                key="open_cart",
                help="View your shopping bag",
                icon=":material/shopping_bag:",
                on_click=open_cart,
                width="stretch",
            )

        if current_user is not None:
            acc = get_account_by_user_id(current_user.user_id, db_path=DB_PATH)
            acc_label = acc.display_name if acc else current_user.user_id
            with account_col:
                st.button(
                    shorten_text(acc_label, 14),
                    key="open_account",
                    help=f"Account, orders & reviews ({current_user.user_id})",
                    icon=":material/person:",
                    on_click=open_account,
                    width="stretch",
                )
            with logout_col:
                st.button(
                    "Sign out",
                    key="logout_btn",
                    icon=":material/logout:",
                    on_click=logout_user,
                    width="stretch",
                )
        else:
            with login_col:
                st.button(
                    "Sign in / Register",
                    key="open_login",
                    type="primary",
                    icon=":material/login:",
                    on_click=open_login,
                    args=("Home",),
                    width="stretch",
                )

    category_counts: dict[str, int] = {}
    for product in products:
        category_counts[product.category] = category_counts.get(product.category, 0) + 1
    top_categories = sorted(category_counts, key=category_counts.get, reverse=True)[:4]
    with st.container(key="category_nav"):
        nav_columns = st.columns(6, vertical_alignment="center")
        with nav_columns[0]:
            st.button(
                "Home",
                key="nav_home",
                type="primary" if st.session_state["active_section"] == "Home" else "secondary",
                on_click=select_home,
                width="stretch",
            )
        with nav_columns[1]:
            st.button(
                "All products",
                key="nav_catalog",
                type="primary" if st.session_state["active_section"] == "Catalog" else "secondary",
                on_click=open_catalog,
                width="stretch",
            )
        for index, category in enumerate(top_categories, start=2):
            with nav_columns[index]:
                nav_slug = re.sub(r"[^a-z0-9]+", "_", category.casefold())
                st.button(
                    category,
                    key=f"nav_{nav_slug}",
                    on_click=select_category,
                    args=(category,),
                    width="stretch",
                )


def render_login(users_by_id: dict[str, User], categories: list[str]) -> None:
    st.caption("Home  ›  Account access")
    if st.session_state.get("post_login_section") == "Checkout":
        st.info(
            "Please sign in or create an account to complete checkout. Your temporary bag items will be kept.",
            title="Sign in required for checkout",
            icon=":material/lock:",
        )

    left, right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
    with left:
        st.badge("NOVA ACCOUNT", icon=":material/auto_awesome:")
        st.title("Sign in or join\nNOVA Store.")
        st.write(
            "Keep your shopping bag across sessions, track orders, rate delivered products, "
            "and unlock personalized recommendations from your shopping activity."
        )
        st.image(HERO_IMAGE, alt="Product discovery illustration", width="stretch")
        st.button(
            "Continue browsing as Guest",
            key="back_to_store_guest",
            icon=":material/arrow_back:",
            on_click=select_home,
        )

    with right:
        with st.container(border=True):
            tab_signin, tab_register, tab_demo = st.tabs(
                [
                    ":material/login: Sign in",
                    ":material/person_add: Register",
                    ":material/badge: Quick demo profile",
                ]
            )

            with tab_signin:
                st.caption("Sign in with an account created via Register.")
                with st.form("account_signin_form", border=False):
                    username = st.text_input("Username", key="signin_username")
                    password = st.text_input("Password", type="password", key="signin_password")
                    submitted_signin = st.form_submit_button(
                        "Sign in",
                        type="primary",
                        icon=":material/login:",
                        width="stretch",
                    )
                if submitted_signin:
                    auth = authenticate_account(username, password, db_path=DB_PATH)
                    if auth is None:
                        st.error("Invalid username or password.", icon=":material/error:")
                    else:
                        user, account = auth
                        refresh_catalog_caches()
                        updated_users = {u.user_id: u for u in get_users(str(DB_PATH))}
                        _complete_login(user.user_id, updated_users)
                        st.session_state["flash_message"] = f"Welcome back, {account.display_name}!"
                        st.rerun()

            with tab_register:
                st.caption("Create a new shopper account stored in local SQLite.")
                with st.form("account_register_form", border=False):
                    reg_name = st.text_input("Full name", placeholder="e.g. Alex Nguyen", key="reg_name")
                    reg_user = st.text_input("Username", placeholder="e.g. alex_beauty", key="reg_user")
                    reg_pass = st.text_input("Password", type="password", key="reg_pass")
                    reg_confirm = st.text_input("Confirm password", type="password", key="reg_confirm")
                    reg_pref_cat = st.selectbox(
                        "Preferred category (optional)",
                        options=["", *categories],
                        format_func=lambda c: "No preference yet" if not c else c,
                        key="reg_pref_cat",
                    )
                    submitted_reg = st.form_submit_button(
                        "Create account",
                        type="primary",
                        icon=":material/person_add:",
                        width="stretch",
                    )
                if submitted_reg:
                    if reg_pass != reg_confirm:
                        st.error("Passwords do not match.", icon=":material/error:")
                    else:
                        try:
                            new_user, new_account = register_account(
                                username=reg_user,
                                password=reg_pass,
                                display_name=reg_name,
                                preferred_category=reg_pref_cat,
                                db_path=DB_PATH,
                            )
                        except ValueError as err:
                            st.error(str(err), icon=":material/error:")
                        else:
                            refresh_catalog_caches()
                            updated_users = {u.user_id: u for u in get_users(str(DB_PATH))}
                            _complete_login(new_user.user_id, updated_users)
                            st.session_state["flash_message"] = (
                                f"Account created ({new_account.user_id}). Happy shopping, {new_account.display_name}!"
                            )
                            st.rerun()

            with tab_demo:
                st.caption("Select one of the existing Amazon dataset demo profiles (U001–U052).")
                with st.form("demo_login_form", border=False):
                    st.selectbox(
                        f"Available profiles · {len(users_by_id)}",
                        options=list(users_by_id),
                        format_func=lambda user_id: (
                            f"{user_id} · {users_by_id[user_id].preferred_category or 'General'}"
                        ),
                        key="login_profile",
                    )
                    st.form_submit_button(
                        "Continue with demo profile",
                        type="primary",
                        icon=":material/arrow_forward:",
                        width="stretch",
                        on_click=login_demo_profile,
                        args=(users_by_id,),
                    )


def render_category_tiles(products: tuple[Product, ...]) -> None:
    category_counts: dict[str, int] = {}
    for product in products:
        category_counts[product.category] = category_counts.get(product.category, 0) + 1
    categories = sorted(category_counts, key=category_counts.get, reverse=True)
    visible_categories = categories[:4]
    category_icons = {
        "hair care": "content_cut",
        "skin care": "face",
        "makeup": "brush",
        "personal care": "spa",
        "nail care": "palette",
        "fragrance": "local_florist",
    }
    st.caption("START EXPLORING")
    st.subheader("Shop by category", anchor=False)
    columns = st.columns(4, gap="small")
    for index, category in enumerate(visible_categories):
        slug = re.sub(r"[^a-z0-9]+", "_", category.casefold()).strip("_")
        with columns[index]:
            with st.container(key=f"category_tile_{slug}"):
                category_icon = category_icons.get(category.casefold(), "category")
                st.markdown(f":material/{category_icon}:")
                st.markdown(f"**{category}**")
                st.caption(f"{category_counts[category]} products")
                st.button(
                    "Explore",
                    key=f"category_{slug}",
                    icon=":material/chevron_right:",
                    width="stretch",
                    on_click=select_category,
                    args=(category,),
                )
    remaining = categories[4:]
    if remaining:
        with st.expander("View more categories"):
            extra_columns = st.columns(len(remaining))
            for index, category in enumerate(remaining):
                with extra_columns[index]:
                    st.button(
                        f"{category} · {category_counts[category]}",
                        key=f"extra_category_{index}",
                        on_click=select_category,
                        args=(category,),
                        width="stretch",
                    )


def render_product_card(
    product: Product,
    index: int,
    recommendation: Recommendation | None = None,
    preferred_category: str | None = None,
    search_terms: set[str] | None = None,
    key_prefix: str = "grid",
) -> None:
    product_slug = re.sub(r"[^a-zA-Z0-9]+", "_", product.product_id)
    with st.container(border=True, height="stretch", key=f"product_card_{key_prefix}_{product_slug}_{index}"):
        image_source = getattr(product, "image_url", None) or PRODUCT_IMAGE_FALLBACK
        st.image(image_source, alt=f"Product image: {product.title}", width="stretch")
        if preferred_category and product.category == preferred_category:
            st.markdown(":green-badge[Preferred category]")
        st.caption(f"{product.category} · {product.brand}")
        st.subheader(shorten_text(product.title, 60), anchor=False)
        st.markdown(f"**{format_price(product.price_vnd)}**")
        st.caption(f"★ {product.rating:.1f} · {product.review_count:,} reviews")
        if recommendation is not None and key_prefix == "rec":
            st.caption(f":material/auto_awesome: {shorten_text(display_explanation(recommendation.explanation), 90)}")

        st.button(
            "View details",
            key=f"detail_{key_prefix}_{product_slug}_{index}",
            icon=":material/visibility:",
            width="stretch",
            on_click=open_product_detail,
            args=(product.product_id,),
        )
        cart_col, similar_col = st.columns(2)
        with cart_col:
            st.button(
                "Add to bag",
                key=f"add_to_cart_{key_prefix}_{product_slug}_{index}",
                icon=":material/add_shopping_cart:",
                width="stretch",
                on_click=add_to_cart,
                args=(product.product_id,),
            )
        with similar_col:
            st.button(
                "Find similar",
                key=f"seed_{key_prefix}_{product_slug}_{index}",
                icon=":material/auto_awesome:",
                width="stretch",
                on_click=select_seed,
                args=(product.product_id,),
            )


def render_product_grid(
    products: list[Product] | tuple[Product, ...],
    *,
    preferred_category: str | None = None,
    search_terms: set[str] | None = None,
    recommendations_by_id: dict[str, Recommendation] | None = None,
    columns_per_row: int = 4,
    key_prefix: str = "grid",
) -> None:
    """Start a fresh Streamlit columns row for every batch to keep card rows aligned."""
    for row_start in range(0, len(products), columns_per_row):
        row_products = products[row_start : row_start + columns_per_row]
        columns = st.columns(columns_per_row, gap="medium")
        for col_index, product in enumerate(row_products):
            with columns[col_index]:
                render_product_card(
                    product,
                    row_start + col_index,
                    recommendation=(recommendations_by_id or {}).get(product.product_id),
                    preferred_category=preferred_category,
                    search_terms=search_terms,
                    key_prefix=key_prefix,
                )


def render_home(
    products: tuple[Product, ...],
    coordinator: CoordinatorAgent,
    current_user: User | None,
) -> None:
    with st.container(key="nova_hero"):
        hero_copy, hero_art = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")
        with hero_copy:
            st.caption("✦ NOVA AI SHOPPING EXPERIENCE")
            st.title("Shop for what\nyou love.")
            st.write(
                "Browse beauty products freely as a guest or sign in to save your bag, "
                "place orders, and get personalized Content-Based recommendations."
            )
            st.caption("✓ Guest browsing & search　　 ✓ Smart Content-Based recommendations")
        with hero_art:
            st.image(HERO_IMAGE, alt="Illustration of product discovery and recommendations", width="stretch")

    render_category_tiles(products)

    st.space("small")
    recommended, rec_subtitle = get_home_recommendations(coordinator, products, current_user, limit=4)
    st.caption("FOR YOU · CONTENT-BASED FILTERING")
    st.subheader("Recommended for you", anchor=False)
    st.caption(rec_subtitle)
    if recommended:
        render_product_grid(
            [item.product for item in recommended],
            preferred_category=current_user.preferred_category if current_user else None,
            recommendations_by_id={item.product.product_id: item for item in recommended},
            key_prefix="home_rec",
        )

    st.space("small")
    popular = sorted(products, key=lambda item: (item.rating, item.review_count), reverse=True)[:8]
    st.caption("NOVA PICKS")
    heading_col, link_col = st.columns([3, 1], vertical_alignment="bottom")
    with heading_col:
        st.subheader("Featured products", anchor=False)
        st.caption("Top-rated products across the catalog.")
    with link_col:
        st.button(
            "View all",
            key="view_all_catalog",
            icon=":material/arrow_forward:",
            on_click=open_catalog,
            width="stretch",
        )
    render_product_grid(popular, key_prefix="home_feat")

    with st.container(border=True, key="feature_band"):
        feature, action = st.columns([3, 1], vertical_alignment="center")
        with feature:
            st.markdown("**Natural language product search**")
            st.caption(
                "Try “moisturizer for sensitive skin” or “shampoo for dry hair” in the search bar above."
            )
        with action:
            st.button(
                "Open catalog",
                key="start_search",
                icon=":material/storefront:",
                width="stretch",
                on_click=open_catalog,
            )


def render_filters(categories: list[str], current_user: User | None) -> tuple[str | None, bool, int, str]:
    with st.sidebar:
        st.markdown("## :material/tune: Filters")
        viewer_label = current_user.user_id if current_user else "Guest"
        st.caption(f"Browsing as {viewer_label}")
        preferred = st.selectbox(
            "Prioritize category",
            options=[ANY_CATEGORY, *categories],
            key="category_choice",
            help="Products in this category receive a ranking boost; related products from other categories may still appear.",
        )
        st.toggle(
            "Only show this category",
            key="only_selected_category",
            disabled=(preferred == ANY_CATEGORY),
            help="When enabled, recommendations are restricted to the selected category.",
        )
        st.selectbox(
            "Category filter",
            options=[ANY_CATEGORY, *categories],
            key="result_filter_category",
            help="Choose a category to strictly filter the recommendation list.",
        )
        sort_mode = st.selectbox(
            "Sort by",
            options=["Best match", "Price: low to high", "Price: high to low", "Top rated"],
            key="sort_mode",
        )
        count = st.selectbox(
            "Recommendations",
            options=[4, 6, 8, 10],
            key="limit",
        )
        with st.expander("Model settings", icon=":material/settings:"):
            st.selectbox(
                "Model version",
                options=list(MODEL_OPTIONS),
                key="model_mode",
                help="Compare the current model with the original baseline.",
            )
        preferred_category = None if preferred == ANY_CATEGORY else preferred
        return preferred_category, st.session_state["only_selected_category"], count, sort_mode


def sort_recommendations(
    recommendations: list[Recommendation], sort_mode: str
) -> list[Recommendation]:
    if sort_mode == "Price: low to high":
        return sorted(recommendations, key=lambda item: (item.product.price_vnd <= 0, item.product.price_vnd))
    if sort_mode == "Price: high to low":
        return sorted(recommendations, key=lambda item: item.product.price_vnd, reverse=True)
    if sort_mode == "Top rated":
        return sorted(recommendations, key=lambda item: (item.product.rating, item.product.review_count), reverse=True)
    return recommendations


def render_recommendations(
    coordinator: CoordinatorAgent,
    products: tuple[Product, ...],
    current_user: User | None,
) -> None:
    categories = sorted({product.category for product in products})
    preferred, only_preferred, count, sort_mode = render_filters(categories, current_user)
    filter_category = st.session_state["result_filter_category"]
    query = st.session_state["preferences"].strip()
    seed_id = st.session_state["seed_choice"] or None

    st.caption("Home  ›  Search results")
    st.badge("NOVA AI DISCOVERY", icon=":material/auto_awesome:")
    title_query = query or ("similar products" if seed_id else "your search")
    st.title(f"Results for “{title_query}”")
    st.caption("Products are ranked by content, tags, and your selected category preference.")

    if not st.session_state["has_submitted"]:
        st.info(
            "Enter a search in the bar above or choose a category from the home page.",
            title="Add a search to see recommendations",
            icon=":material/search:",
        )
        return
    if not query and not seed_id:
        st.warning(
            "Enter a search request or choose a starting product.",
            title="Add a search to see recommendations",
            icon=":material/info:",
        )
        return

    selected_category = filter_category
    strict = filter_category != ANY_CATEGORY
    if not strict and only_preferred and preferred:
        selected_category = preferred
        strict = True
    elif not strict:
        selected_category = preferred or (current_user.preferred_category if current_user else None)

    try:
        with st.spinner("Finding products that match your search…"):
            recommendations, metrics, strict, trace_extra = run_recommendation(
                coordinator=coordinator,
                user_id=current_user.user_id if current_user else None,
                seed_product_id=seed_id,
                preferences=query,
                preferred_category=selected_category,
                limit=count,
                only_selected_category=only_preferred,
                result_filter_category=filter_category,
            )
    except ValueError as error:
        st.error(str(error), title="Search unavailable", icon=":material/warning:")
        if st.button("Try again", icon=":material/refresh:"):
            st.rerun()
        return

    parser_warning_text = {
        "assumed_currency_usd": "An unmarked price was interpreted as USD.",
        "assumed_currency_vnd": "An unmarked price was interpreted as VND.",
        "unknown_terms": "Some words were not found in the catalog; recognized terms were used.",
        "swapped_price_bounds": "The price bounds appeared reversed, so they were reordered.",
        "conflicting_price_bounds": "The price limits conflict; please revise your budget.",
        "vague_price_ignored": "A vague price description was ignored; try a specific amount.",
        "multiple_product_types": "Multiple product types were mentioned; the closest catalog match was used.",
        "product_type_not_in_catalog": "The requested product type is not present in this catalog.",
        "multiple_categories": "Multiple categories were mentioned; the closest catalog match was used.",
        "category_conflicts_with_product_type": "The product type and category differ; the product type category was used.",
        "unknown_seed_product_id": "An unknown product ID was ignored.",
        "ignored_product_id_in_message": "The selected product took precedence over an ID in the message.",
        "multiple_product_ids": "Multiple product IDs were found; the first valid one was used.",
    }
    parser_warnings = [
        parser_warning_text.get(warning, warning.replace("_", " "))
        for warning in trace_extra.get("parser_warnings", [])
    ]
    if parser_warnings:
        st.caption("Search interpretation: " + " ".join(parser_warnings))

    positive_count = trace_extra.get("positive_count", 0)
    if current_user is None:
        st.caption("Guest search mode: recommendations are driven by your search query and product content.")
    elif trace_extra.get("history_fallback"):
        st.info(
            "No positive purchase history was found for this profile. These results use your current search or selected product.",
            icon=":material/person_search:",
        )
    else:
        st.caption(
            f"Personalized using {positive_count} positive interactions from profile {current_user.user_id}."
        )

    recommendations = sort_recommendations(recommendations, sort_mode)
    filter_text = selected_category if strict else "All related categories"
    info_col, count_col = st.columns([3, 1], vertical_alignment="center")
    with info_col:
        st.markdown(f"**{len(recommendations)} products found** · Category: {filter_text}")
    with count_col:
        st.caption(f"Sort: {sort_mode}")

    if not recommendations:
        st.info(
            "Try another search or change the category filter.",
            title="No products found",
            icon=":material/search_off:",
        )
        return

    search_terms = tokens(query)
    render_product_grid(
        [item.product for item in recommendations],
        preferred_category=selected_category,
        search_terms=search_terms,
        recommendations_by_id={item.product.product_id: item for item in recommendations},
        key_prefix="rec",
    )

    with st.expander("Technical evaluation", icon=":material/analytics:"):
        metric_columns = st.columns(3)
        metric_columns[0].metric(
            "Catalog coverage",
            f"{metrics.catalog_coverage:.1%}",
            border=True,
            help="Share of catalog products included in this recommendation list.",
        )
        metric_columns[1].metric(
            "Intra-list diversity",
            f"{metrics.intra_list_diversity:.3f}",
            border=True,
            help="How different the recommended products are from each other. Closer to 1 means more variety.",
        )
        metric_columns[2].metric(
            "Mean relevance",
            f"{metrics.mean_relevance:.3f}",
            border=True,
            help="Average text similarity between your search and the recommended products.",
        )


def render_product_detail(
    products: tuple[Product, ...],
    coordinator: CoordinatorAgent,
    current_user: User | None,
) -> None:
    products_by_id = {p.product_id: p for p in products}
    product = products_by_id.get(st.session_state.get("selected_product_id") or "")
    if product is None:
        st.warning("Product not found.", icon=":material/warning:")
        st.button("Back to home", on_click=select_home)
        return

    st.caption(f"Home  ›  {product.category}  ›  {product.product_id}")
    st.button("Back to catalog", key="detail_back_btn", icon=":material/arrow_back:", on_click=open_catalog)

    with st.container(border=True):
        img_col, info_col = st.columns([1, 1.4], gap="large", vertical_alignment="top")
        with img_col:
            image_source = getattr(product, "image_url", None) or PRODUCT_IMAGE_FALLBACK
            st.image(image_source, alt=f"Product image: {product.title}", width="stretch")
        with info_col:
            st.badge(product.category, icon=":material/category:")
            st.title(product.title)
            st.caption(f"Brand: **{product.brand}** · Product ID: `{product.product_id}`")
            st.markdown(f"### {format_price(product.price_vnd)}")
            st.markdown(f"**★ {product.rating:.1f}** · {product.review_count:,} reviews")
            st.write(product.description)
            if product.tags:
                st.markdown(" ".join(f":gray-badge[{tag.replace('-', ' ')}]" for tag in product.tags))

            st.space("small")
            qty_col, add_col, buy_col = st.columns([0.9, 1.2, 1.2], vertical_alignment="bottom")
            with qty_col:
                qty = st.number_input("Quantity", min_value=1, max_value=20, value=1, key=f"detail_qty_{product.product_id}")
            with add_col:
                st.button(
                    "Add to bag",
                    key=f"detail_add_{product.product_id}",
                    icon=":material/add_shopping_cart:",
                    width="stretch",
                    on_click=add_to_cart,
                    args=(product.product_id, int(qty)),
                )
            with buy_col:
                st.button(
                    "Buy now",
                    key=f"detail_buy_{product.product_id}",
                    type="primary",
                    icon=":material/bolt:",
                    width="stretch",
                    on_click=buy_now,
                    args=(product.product_id, int(qty)),
                )

    reviews = get_product_reviews(product.product_id, db_path=DB_PATH)
    st.subheader(f"Customer reviews ({len(reviews)})", anchor=False)
    if not reviews:
        st.caption("No detailed customer reviews yet for this item.")
    else:
        for rev in reviews[:8]:
            with st.container(border=True, key=f"review_card_{rev.interaction_id}"):
                verified_badge = " · :green-badge[Verified purchase]" if rev.verified_purchase else ""
                st.markdown(f"**★ {rev.rating:.1f}** · **{rev.review_title}**{verified_badge}")
                st.caption(f"By {rev.author_name} on {rev.timestamp}")
                if rev.comment:
                    st.write(rev.comment)

    st.space("small")
    st.subheader("Similar products you may like", anchor=False)
    similar_recs, _, _ = coordinator.recommend_for_user(
        user_id=current_user.user_id if current_user else "GUEST",
        query=StructuredQuery(seed_product_id=product.product_id),
        interactions=get_user_interactions(current_user.user_id, db_path=DB_PATH) if current_user else [],
        limit=4,
    )
    if similar_recs:
        render_product_grid(
            [item.product for item in similar_recs],
            recommendations_by_id={item.product.product_id: item for item in similar_recs},
            key_prefix="detail_sim",
        )


def render_cart(products: tuple[Product, ...], current_user: User | None) -> None:
    products_by_id = {product.product_id: product for product in products}
    cart = get_active_cart()

    st.caption("Home  ›  Shopping bag")
    st.title("Your shopping bag")

    cart_entries = [
        (products_by_id[pid], qty)
        for pid, qty in cart.items()
        if pid in products_by_id and qty > 0
    ]
    if not cart_entries:
        st.info("Add products from the catalog to see them here.", title="Your bag is empty", icon=":material/shopping_bag:")
        st.button("Explore products", type="primary", on_click=open_catalog)
        return

    total_qty = sum(qty for _, qty in cart_entries)
    total_price = sum(product.price_vnd * qty for product, qty in cart_entries)
    if current_user is None:
        st.info(
            "You are shopping as a Guest. Sign in or register when clicking Proceed to checkout to complete your order.",
            icon=":material/info:",
        )

    for product, qty in cart_entries:
        with st.container(border=True, key=f"cart_item_{product.product_id}"):
            img_col, detail_col, qty_col, action_col = st.columns([0.9, 2.8, 1.2, 0.8], vertical_alignment="center")
            with img_col:
                st.image(
                    getattr(product, "image_url", None) or PRODUCT_IMAGE_FALLBACK,
                    alt=f"Product image: {product.title}",
                    width=100,
                )
            with detail_col:
                st.markdown(f"**{product.title}**")
                st.caption(f"{product.category} · {product.brand} · Unit: {format_price(product.price_vnd)}")
                st.markdown(f"Line total: **{format_price(product.price_vnd * qty)}**")
            with qty_col:
                dec_col, num_col, inc_col = st.columns([1, 1, 1], vertical_alignment="center")
                with dec_col:
                    st.button(
                        "−",
                        key=f"cart_dec_{product.product_id}",
                        on_click=update_cart_quantity,
                        args=(product.product_id, qty - 1),
                        width="stretch",
                    )
                with num_col:
                    st.markdown(f"<div style='text-align:center;font-weight:600'>{qty}</div>", unsafe_allow_html=True)
                with inc_col:
                    st.button(
                        "+",
                        key=f"cart_inc_{product.product_id}",
                        on_click=update_cart_quantity,
                        args=(product.product_id, qty + 1),
                        width="stretch",
                    )
            with action_col:
                st.button(
                    "Remove",
                    key=f"cart_rm_{product.product_id}",
                    icon=":material/delete:",
                    on_click=update_cart_quantity,
                    args=(product.product_id, 0),
                    width="stretch",
                )

    with st.container(border=True):
        sum_col, btn_col = st.columns([2.5, 1.2], vertical_alignment="center")
        with sum_col:
            st.markdown(f"### Subtotal ({total_qty} items): {format_price(total_price)}")
            st.caption("Items with unlisted prices (Price unavailable) are billed as ₫0 in this demo.")
        with btn_col:
            if current_user is not None:
                st.button(
                    "Proceed to checkout",
                    key="proceed_checkout_btn",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=lambda: st.session_state.update(active_section="Checkout"),
                )
            else:
                st.button(
                    "Sign in to checkout",
                    key="guest_checkout_btn",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                    on_click=open_login,
                    args=("Checkout",),
                )


def render_checkout(products: tuple[Product, ...], current_user: User | None) -> None:
    if current_user is None:
        open_login("Checkout")
        st.rerun()
        return

    products_by_id = {p.product_id: p for p in products}
    cart = get_active_cart()
    cart_entries = [
        (products_by_id[pid], qty)
        for pid, qty in cart.items()
        if pid in products_by_id and qty > 0
    ]

    st.caption("Home  ›  Shopping bag  ›  Checkout")
    st.title("Order checkout")
    if not cart_entries:
        st.info("Your shopping bag is empty.", icon=":material/shopping_bag:")
        st.button("Back to catalog", on_click=open_catalog)
        return

    total_price = sum(product.price_vnd * qty for product, qty in cart_entries)
    acc = get_account_by_user_id(current_user.user_id, db_path=DB_PATH)
    default_name = acc.display_name if acc else ""

    form_col, summary_col = st.columns([1.4, 1], gap="large", vertical_alignment="top")
    with form_col:
        with st.container(border=True):
            st.subheader("Shipping & payment details", anchor=False)
            with st.form("checkout_form", border=False):
                receiver_name = st.text_input("Full name", value=default_name, key="checkout_name")
                phone = st.text_input("Phone number", placeholder="e.g. 0901234567", key="checkout_phone")
                shipping_address = st.text_area(
                    "Shipping address",
                    placeholder="House number, street, district, city",
                    key="checkout_address",
                )
                payment_method = st.selectbox(
                    "Payment method",
                    options=[
                        "Cash on Delivery (COD)",
                        "Bank Transfer (Demo)",
                        "Credit / Debit Card (Demo)",
                    ],
                    key="checkout_payment",
                )
                note = st.text_input("Delivery note (optional)", key="checkout_note")
                placed = st.form_submit_button(
                    f"Place order · {format_price(total_price)}",
                    type="primary",
                    icon=":material/check_circle:",
                    width="stretch",
                )
            if placed:
                try:
                    order = place_order(
                        user_id=current_user.user_id,
                        items=cart_entries,
                        receiver_name=receiver_name,
                        phone=phone,
                        shipping_address=shipping_address,
                        payment_method=payment_method,
                        note=note,
                        db_path=DB_PATH,
                    )
                except ValueError as err:
                    st.error(str(err), icon=":material/error:")
                else:
                    st.session_state["last_order_id"] = order.order_id
                    st.session_state["flash_message"] = (
                        f"Order {order.order_id} placed! Confirm delivery below once received to leave a review."
                    )
                    st.session_state["active_section"] = "Account"
                    st.rerun()

    with summary_col:
        with st.container(border=True):
            st.subheader("Order summary", anchor=False)
            for product, qty in cart_entries:
                st.markdown(f"**{shorten_text(product.title, 48)}** × {qty}")
                st.caption(format_price(product.price_vnd * qty))
            st.divider()
            st.markdown(f"### Total: {format_price(total_price)}")


def render_account(current_user: User | None) -> None:
    if current_user is None:
        open_login("Account")
        st.rerun()
        return

    acc = get_account_by_user_id(current_user.user_id, db_path=DB_PATH)
    display_name = acc.display_name if acc else current_user.user_id

    st.caption("Home  ›  Account & Orders")
    st.title(f"Account: {display_name}")
    st.caption(
        f"ID: `{current_user.user_id}` · Preferred category: **{current_user.preferred_category or 'None'}** · "
        f"Interactions: **{current_user.interaction_count}** · Avg rating: **★ {current_user.avg_rating:.1f}**"
    )

    tab_orders, tab_searches = st.tabs(
        [
            ":material/receipt_long: My orders & reviews",
            ":material/history: Search history",
        ]
    )

    with tab_orders:
        orders = get_user_orders(current_user.user_id, db_path=DB_PATH)
        reviewed_ids = get_reviewed_product_ids_for_user(current_user.user_id, db_path=DB_PATH)
        if not orders:
            st.info(
                "You haven't placed any orders in this store yet. Add items to your bag and place an order to review them here.",
                title="No orders yet",
                icon=":material/inventory_2:",
            )
        else:
            for order in orders:
                status_badge = (
                    ":green-badge[Delivered]" if order.status == "Delivered" else ":blue-badge[Confirmed]"
                )
                with st.container(border=True, key=f"order_box_{order.order_id}"):
                    top_left, top_right = st.columns([3, 1], vertical_alignment="center")
                    with top_left:
                        st.markdown(f"**Order {order.order_id}** {status_badge}")
                        st.caption(
                            f"Placed {order.created_at} · {order.payment_method} · "
                            f"Ship to: {order.receiver_name}, {order.shipping_address}"
                        )
                    with top_right:
                        st.markdown(f"**{format_price(order.total_vnd)}**")
                        if order.status != "Delivered":
                            if st.button(
                                "Confirm received",
                                key=f"deliver_{order.order_id}",
                                icon=":material/local_shipping:",
                                width="stretch",
                            ):
                                mark_order_delivered(order.order_id, current_user.user_id, db_path=DB_PATH)
                                st.session_state["flash_message"] = (
                                    f"Order {order.order_id} marked as Delivered. You can now rate your items!"
                                )
                                st.rerun()

                    for item_idx, item in enumerate(order.items):
                        st.markdown(
                            f"- **{item.product_title}** (`{item.product_id}`) × {item.quantity} — "
                            f"{format_price(item.unit_price_vnd * item.quantity)}"
                        )
                        if order.status == "Delivered":
                            if item.product_id in reviewed_ids:
                                st.caption(":green-badge[Reviewed — used in your recommendation profile]")
                            else:
                                with st.expander(f"Rate & review: {shorten_text(item.product_title, 45)}"):
                                    with st.form(f"review_form_{order.order_id}_{item.product_id}_{item_idx}"):
                                        rating_val = st.slider(
                                            "Star rating",
                                            min_value=1,
                                            max_value=5,
                                            value=5,
                                            key=f"rate_{order.order_id}_{item.product_id}",
                                        )
                                        rev_title = st.text_input(
                                            "Headline",
                                            placeholder="e.g. Works great for daily care",
                                            key=f"rtitle_{order.order_id}_{item.product_id}",
                                        )
                                        rev_comment = st.text_area(
                                            "Comment",
                                            placeholder="Share your experience with this product…",
                                            key=f"rbody_{order.order_id}_{item.product_id}",
                                        )
                                        if st.form_submit_button("Submit review", type="primary"):
                                            try:
                                                submit_product_review(
                                                    user_id=current_user.user_id,
                                                    product_id=item.product_id,
                                                    rating=float(rating_val),
                                                    review_title=rev_title,
                                                    comment=rev_comment,
                                                    order_id=order.order_id,
                                                    db_path=DB_PATH,
                                                )
                                            except ValueError as err:
                                                st.error(str(err))
                                            else:
                                                refresh_catalog_caches()
                                                st.session_state["flash_message"] = (
                                                    "Review saved! Your product rating and future recommendations have been updated."
                                                )
                                                st.rerun()

    with tab_searches:
        searches = get_search_history(current_user.user_id, limit=15, db_path=DB_PATH)
        if not searches:
            st.info("No saved searches yet. Use the search bar above to explore products.", icon=":material/search:")
        else:
            for entry in searches:
                with st.container(border=True, key=f"search_hist_{entry.search_id}"):
                    c1, c2 = st.columns([3.5, 1], vertical_alignment="center")
                    with c1:
                        label = entry.query_text or f"Similar to {entry.seed_product_id}"
                        st.markdown(f"**{label}**")
                        st.caption(f"{entry.created_at} · Filter: {entry.category_filter or 'Any'}")
                    with c2:
                        if st.button("Search again", key=f"re_search_{entry.search_id}", width="stretch"):
                            st.session_state["preferences"] = entry.query_text
                            st.session_state["seed_choice"] = entry.seed_product_id
                            st.session_state["has_submitted"] = True
                            st.session_state["active_section"] = "Recommendations"
                            st.rerun()


def render_catalog(products: tuple[Product, ...]) -> None:
    st.caption("Home  ›  Catalog")
    st.title("All products")
    st.caption(f"Browse, filter, and inspect all {len(products)} products without signing in.")

    categories = sorted({p.category for p in products})
    f1, f2, f3 = st.columns([1.4, 1.8, 1.2], vertical_alignment="bottom")
    with f1:
        cat_filter = st.selectbox("Filter by category", options=[ANY_CATEGORY, *categories], key="cat_page_filter")
    with f2:
        keyword_filter = st.text_input("Filter by keyword", placeholder="Brand, title, or tag…", key="cat_page_kw")
    with f3:
        sort_choice = st.selectbox(
            "Sort by",
            options=["Top rated", "Price: low to high", "Price: high to low", "Product ID"],
            key="cat_page_sort",
        )

    filtered = list(products)
    if cat_filter != ANY_CATEGORY:
        filtered = [p for p in filtered if p.category == cat_filter]
    kw = keyword_filter.strip().lower()
    if kw:
        filtered = [p for p in filtered if kw in p.searchable_text.lower()]

    if sort_choice == "Top rated":
        filtered.sort(key=lambda p: (p.rating, p.review_count), reverse=True)
    elif sort_choice == "Price: low to high":
        filtered.sort(key=lambda p: (p.price_vnd <= 0, p.price_vnd))
    elif sort_choice == "Price: high to low":
        filtered.sort(key=lambda p: p.price_vnd, reverse=True)

    st.caption(f"Showing **{len(filtered)}** products")
    render_product_grid(filtered[:24], key_prefix="cat_page")

    with st.expander(f"View full catalog table ({len(filtered)} products)"):
        rows = [
            {
                "Product ID": product.product_id,
                "Product": product.title,
                "Category": product.category,
                "Brand": product.brand,
                "Price": format_price(product.price_vnd),
                "Rating": f"★ {product.rating:.1f} ({product.review_count:,})",
                "Tags": ", ".join(product.tags),
            }
            for product in filtered
        ]
        st.dataframe(rows, hide_index=True, width="stretch", alt="Catalog of demo products")


def render_footer() -> None:
    st.space("large")
    with st.container(key="store_footer"):
        left, right = st.columns([3, 1])
        with left:
            st.caption("nova. · Product recommendation & e-commerce demo · Catalog data remains in English")
        with right:
            st.caption("SMART COMMERCE")


st.set_page_config(
    page_title="NOVA | Smart product discovery",
    page_icon=":material/shopping_bag:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

db_path_str = str(DB_PATH)
users = get_users(db_path_str)
users_by_id = {user.user_id: user for user in users}
products = get_catalog(db_path_str)
categories = sorted({p.category for p in products})
init_session_state(users[0].user_id)

active_user_id = st.session_state.get("active_user")
current_user = users_by_id.get(active_user_id) if active_user_id else None

inject_storefront_styles()
render_header(current_user, products)

if st.session_state.get("flash_message"):
    st.success(st.session_state["flash_message"], icon=":material/check_circle:")
    st.session_state["flash_message"] = ""

section = st.session_state["active_section"]
coordinator = get_coordinator(MODEL_OPTIONS[st.session_state["model_mode"]], db_path_str)

if section == "Login":
    render_login(users_by_id, categories)
elif section == "Home":
    render_home(products, coordinator, current_user)
elif section == "Recommendations":
    render_recommendations(coordinator, products, current_user)
elif section == "Detail":
    render_product_detail(products, coordinator, current_user)
elif section == "Cart":
    render_cart(products, current_user)
elif section == "Checkout":
    render_checkout(products, current_user)
elif section == "Account":
    render_account(current_user)
else:
    render_catalog(products)

render_footer()
