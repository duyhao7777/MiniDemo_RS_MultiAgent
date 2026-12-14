from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from textwrap import shorten

import streamlit as st

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    CoordinatorAgent,
    Product,
    QueryParser,
    Recommendation,
    User,
    get_user_interactions,
    load_catalog,
    load_users,
)
from agents.evaluation_agent import EvaluationMetrics

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ASSET_DIR = ROOT / "assets"
DATA_PATH = DATA_DIR / "catalog.csv"
USERS_PATH = DATA_DIR / "users.csv"
HERO_IMAGE = ASSET_DIR / "hero-store.png"
PRODUCT_IMAGE_FALLBACK = ASSET_DIR / "product-placeholder.png"

ANY_CATEGORY = "Any category"
MODEL_OPTIONS = {"Current model": False, "Baseline model": True}


@st.cache_data
def get_catalog() -> tuple[Product, ...]:
    return tuple(load_catalog(DATA_PATH))


@st.cache_data
def get_users() -> tuple[User, ...]:
    return tuple(load_users(USERS_PATH))


@st.cache_resource
def get_coordinator(use_baseline: bool) -> CoordinatorAgent:
    config = BASELINE_CONFIG if use_baseline else DEFAULT_CONFIG
    return CoordinatorAgent(list(get_catalog()), config=config)


@st.cache_resource
def get_query_parser() -> QueryParser:
    return QueryParser(list(get_catalog()))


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
        "profile_switch": default_user_id,
        "active_section": "Home",
        "preferences": "",
        "seed_choice": "",
        "category_choice": ANY_CATEGORY,
        "result_filter_category": ANY_CATEGORY,
        "only_selected_category": False,
        "sort_mode": "Best match",
        "limit": 6,
        "model_mode": "Current model",
        "has_submitted": False,
        "cart_items": [],
        "favorite_ids": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def login_user(users_by_id: dict[str, User]) -> None:
    user_id = st.session_state["login_profile"]
    st.session_state["active_user"] = user_id
    st.session_state["profile_switch"] = user_id
    st.session_state["category_choice"] = users_by_id[user_id].preferred_category
    st.session_state["result_filter_category"] = ANY_CATEGORY
    st.session_state["active_section"] = "Home"
    st.session_state["has_submitted"] = False


def change_user(users_by_id: dict[str, User]) -> None:
    user_id = st.session_state["profile_switch"]
    st.session_state["active_user"] = user_id
    st.session_state["category_choice"] = users_by_id[user_id].preferred_category
    st.session_state["result_filter_category"] = ANY_CATEGORY
    st.session_state["preferences"] = ""
    st.session_state["seed_choice"] = ""
    st.session_state["has_submitted"] = False
    st.session_state["active_section"] = "Home"


def submit_search() -> None:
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


def select_home() -> None:
    st.session_state["active_section"] = "Home"


def open_favorites() -> None:
    st.session_state["active_section"] = "Favorites"


def open_cart() -> None:
    st.session_state["active_section"] = "Cart"


def add_to_cart(product_id: str) -> None:
    st.session_state["cart_items"].append(product_id)


def toggle_favorite(product_id: str) -> None:
    favorite_ids = st.session_state["favorite_ids"]
    if product_id in favorite_ids:
        favorite_ids.remove(product_id)
    else:
        favorite_ids.append(product_id)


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
          .st-key-nova_hero [data-testid="stButton"] button { background: #fff; color: #5446d5; border: 0; font-weight: 700; }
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
    user_id: str,
    seed_product_id: str | None,
    preferences: str,
    preferred_category: str | None,
    limit: int,
    only_selected_category: bool,
    result_filter_category: str,
) -> tuple[list[Recommendation], EvaluationMetrics, bool, dict]:
    parse_result = get_query_parser().parse(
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
    interactions = get_user_interactions(user_id)
    recommendations, metrics, trace = coordinator.recommend_for_user(
        user_id=user_id,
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


def render_top_strip() -> None:
    with st.container(key="top_strip"):
        left, right = st.columns([2.5, 1], vertical_alignment="center")
        with left:
            st.caption("✦ NOVA SMART COMMERCE — Discover a smarter shopping experience")
        with right:
            st.caption("Personal product discovery demo")


def render_header(
    users_by_id: dict[str, User],
    logged_in: bool,
    products: tuple[Product, ...],
) -> None:
    render_top_strip()
    with st.container(key="store_header"):
        brand_col, search_col, favorite_col, cart_col, profile_col = st.columns(
            [1.05, 4.05, 1.15, 0.9, 1.0], vertical_alignment="center"
        )
        with brand_col:
            st.html(
                '<div class="nova-logo"><span class="nova-logo-mark">✦</span>'
                '<span class="nova-logo-word">nova.<small>SMART COMMERCE</small></span></div>'
            )
        if logged_in:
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
            with favorite_col:
                st.button(
                    f"Favorites · {len(st.session_state['favorite_ids'])}",
                    key="open_favorites",
                    help="Favorites",
                    icon=":material/favorite:",
                    on_click=open_favorites,
                    width="stretch",
                )
            with cart_col:
                st.button(
                    f"Cart · {len(st.session_state['cart_items'])}",
                    key="open_cart",
                    help="Shopping bag",
                    icon=":material/shopping_bag:",
                    on_click=open_cart,
                    width="stretch",
                )
            with profile_col:
                st.selectbox(
                    "Demo profile",
                    options=list(users_by_id),
                    key="profile_switch",
                    format_func=lambda user_id: f"{user_id}",
                    on_change=lambda: change_user(users_by_id),
                    label_visibility="collapsed",
                )
        else:
            with search_col:
                st.caption("Find products that fit what you are looking for.")
            with favorite_col:
                st.caption("Favorites")
            with cart_col:
                st.caption("Cart")
            with profile_col:
                st.caption("DEMO STORE")

    if not logged_in:
        return
    category_counts: dict[str, int] = {}
    for product in products:
        category_counts[product.category] = category_counts.get(product.category, 0) + 1
    top_categories = sorted(category_counts, key=category_counts.get, reverse=True)[:4]
    with st.container(key="category_nav"):
        nav_columns = st.columns(5, vertical_alignment="center")
        with nav_columns[0]:
            st.button(
                "Home",
                key="nav_home",
                type="primary" if st.session_state["active_section"] == "Home" else "secondary",
                on_click=select_home,
                width="stretch",
            )
        for index, category in enumerate(top_categories, start=1):
            with nav_columns[index]:
                nav_slug = re.sub(r"[^a-z0-9]+", "_", category.casefold())
                st.button(
                    category,
                    key=f"nav_{nav_slug}",
                    on_click=select_category,
                    args=(category,),
                    width="stretch",
                )


def render_login(users_by_id: dict[str, User]) -> None:
    left, right = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")
    with left:
        st.badge("NOVA AI SHOPPING EXPERIENCE", icon=":material/auto_awesome:")
        st.title("Shop for what\nyou love.")
        st.write("Discover products that match your needs and personal style.")
        st.image(HERO_IMAGE, alt="Product discovery illustration", width="stretch")
    with right:
        with st.container(border=True):
            st.caption("DEMO PROFILE")
            st.header("Choose your profile", anchor=False)
            st.write("Select a demo profile to start discovering products.")
            with st.form("demo_login_form", border=False):
                st.selectbox(
                    f"Available profiles · {len(users_by_id)}",
                    options=list(users_by_id),
                    format_func=lambda user_id: (
                        f"{user_id} · {users_by_id[user_id].preferred_category}"
                    ),
                    key="login_profile",
                )
                st.form_submit_button(
                    "Continue",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=login_user,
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
) -> None:
    product_slug = re.sub(r"[^a-zA-Z0-9]+", "_", product.product_id)
    with st.container(border=True, height="stretch", key=f"product_card_{product_slug}"):
        image_source = getattr(product, "image_url", None) or PRODUCT_IMAGE_FALLBACK
        st.image(image_source, alt=f"Product image: {product.title}", width="stretch")
        favorite_col, _ = st.columns([1, 3], vertical_alignment="center")
        with favorite_col:
            is_favorite = product.product_id in st.session_state["favorite_ids"]
            st.button(
                "♥ Saved" if is_favorite else "♡ Save",
                key=f"favorite_{product_slug}_{index}",
                on_click=toggle_favorite,
                args=(product.product_id,),
                width="stretch",
            )
        badges = [f":violet-badge[#{index + 1}]"]
        if preferred_category and product.category == preferred_category:
            badges.append(":green-badge[Preferred category]")
        st.markdown(" ".join(badges))
        st.caption(f"{product.category} · {product.brand}")
        st.subheader(shorten_text(product.title, 76), anchor=False)
        st.markdown(f"**{format_price(product.price_vnd)}**")
        st.caption(f"★ {product.rating:.1f} · {product.review_count:,} reviews")
        if product.description:
            st.write(shorten_text(product.description, 125))
        # if recommendation is not None:
        #     # st.info(
        #     #     display_explanation(recommendation.explanation),
        #     #     icon=":material/auto_awesome:",
        #     # )
        #     # st.caption(
        #     #     f"Match score {recommendation.score:.3f} · TF-IDF {recommendation.similarity:.3f}",
        #     #     help="Cosine TF-IDF scores are usually below 1.0; compare products within this result list.",
        #     # )
        if search_terms:
            tag_badges = []
            for tag in product.tags[:5]:
                matched = bool(search_terms.intersection(tokens(tag.replace("-", " "))))
                tag_badges.append(
                    f":green-badge[{tag.replace('-', ' ')}]"
                    if matched
                    else f":gray-badge[{tag.replace('-', ' ')}]"
                )
            if tag_badges:
                st.markdown(" ".join(tag_badges))
        cart_col, similar_col = st.columns(2)
        with cart_col:
            st.button(
                "Add to bag",
                key=f"add_to_cart_{product_slug}_{index}",
                icon=":material/add_shopping_cart:",
                width="stretch",
                on_click=add_to_cart,
                args=(product.product_id,),
            )
        with similar_col:
            st.button(
                "Find similar",
                key=f"seed_{product_slug}_{index}",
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
                )


def render_home(products: tuple[Product, ...]) -> None:
    with st.container(key="nova_hero"):
        hero_copy, hero_art = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")
        with hero_copy:
            st.caption("✦ NOVA AI SHOPPING EXPERIENCE")
            st.title("Shop for what\nyou love.")
            st.write(
                "Discover products your way. NOVA helps you find options that fit your needs "
                "through product descriptions and search."
            )
            st.button(
                "Start exploring",
                icon=":material/arrow_forward:",
                on_click=lambda: st.session_state.update(active_section="Recommendations"),
            )
            st.caption("✓ Natural language search　　 ✓ Similar product recommendations")
        with hero_art:
            st.image(HERO_IMAGE, alt="Illustration of product discovery and recommendations", width="stretch")

    render_category_tiles(products)

    popular = sorted(products, key=lambda item: (item.rating, item.review_count), reverse=True)[:8]
    st.caption("NOVA PICKS")
    heading_col, link_col = st.columns([3, 1], vertical_alignment="bottom")
    with heading_col:
        st.subheader("Featured products", anchor=False)
        st.caption("A few popular products from the catalog.")
    with link_col:
        st.button(
            "View all",
            key="view_all_catalog",
            icon=":material/arrow_forward:",
            on_click=lambda: st.session_state.update(active_section="Catalog"),
            width="stretch",
        )
    render_product_grid(popular)

    with st.container(border=True, key="feature_band"):
        feature, action = st.columns([3, 1], vertical_alignment="center")
        with feature:
            st.markdown("**Natural language product search**")
            st.caption(
                "Try “moisturizer for sensitive skin” or “shampoo for dry hair” to explore matching products."
            )
        with action:
            st.button(
                "Try a search",
                key="start_search",
                icon=":material/search:",
                width="stretch",
                on_click=lambda: st.session_state.update(active_section="Recommendations"),
            )


def render_filters(categories: list[str], current_user: User) -> tuple[str | None, bool, int, str]:
    with st.sidebar:
        st.markdown("## :material/tune: Filters")
        st.caption(f"Browsing as {current_user.user_id}")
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
        hard_filter = st.selectbox(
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
    current_user: User,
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
        selected_category = preferred or current_user.preferred_category

    try:
        with st.spinner("Finding products that match your search…"):
            recommendations, metrics, strict, trace_extra = run_recommendation(
                coordinator=coordinator,
                user_id=current_user.user_id,
                seed_product_id=seed_id,
                preferences=query,
                preferred_category=selected_category,
                limit=count,
                only_selected_category=only_preferred,
                result_filter_category=filter_category,
            )
    except ValueError as error:
        st.error(
            str(error),
            title="Search unavailable",
            icon=":material/warning:",
        )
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
    if trace_extra.get("history_fallback"):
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


def render_favorites(products: tuple[Product, ...]) -> None:
    products_by_id = {product.product_id: product for product in products}
    saved = [
        products_by_id[item_id]
        for item_id in st.session_state["favorite_ids"]
        if item_id in products_by_id
    ]
    st.caption("Home  ›  Favorites")
    st.title("Your favorites")
    if not saved:
        st.info("Save a product from its card to see it here.", title="Your favorites are empty")
        return
    render_product_grid(saved)


def render_cart(products: tuple[Product, ...]) -> None:
    products_by_id = {product.product_id: product for product in products}
    cart_products = [
        products_by_id[item_id]
        for item_id in st.session_state["cart_items"]
        if item_id in products_by_id
    ]
    st.caption("Home  ›  Shopping bag")
    st.title("Your shopping bag")
    if not cart_products:
        st.info("Add products from the catalog to see them here.", title="Your bag is empty")
        return
    total = sum(item.price_vnd for item in cart_products)
    st.markdown(f"**{len(cart_products)} items** · Subtotal **{format_price(total)}**")
    st.caption("This is a demo shopping bag; checkout is not connected.")
    for index, product in enumerate(cart_products):
        with st.container(border=True, key=f"cart_item_{index}_{product.product_id}"):
            image_col, detail_col = st.columns([1, 4], vertical_alignment="center")
            with image_col:
                st.image(
                    getattr(product, "image_url", None) or PRODUCT_IMAGE_FALLBACK,
                    alt=f"Product image: {product.title}",
                    width=120,
                )
            with detail_col:
                st.markdown(f"**{product.title}**")
                st.caption(f"{product.category} · {product.brand} · {format_price(product.price_vnd)}")


def render_catalog(products: tuple[Product, ...]) -> None:
    st.caption("Home  ›  Catalog")
    st.title("All products")
    st.caption(f"Browse all {len(products)} products in the catalog.")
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
        for product in products
    ]
    st.dataframe(rows, hide_index=True, width="stretch", alt="Catalog of demo products")


def render_footer() -> None:
    st.space("large")
    with st.container(key="store_footer"):
        left, right = st.columns([3, 1])
        with left:
            st.caption("nova. · Product recommendation demo · Catalog data remains in English")
        with right:
            st.caption("SMART COMMERCE")


st.set_page_config(
    page_title="NOVA | Smart product discovery",
    page_icon=":material/shopping_bag:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

users = get_users()
users_by_id = {user.user_id: user for user in users}
products = get_catalog()
init_session_state(users[0].user_id)
logged_in = st.session_state["active_user"] in users_by_id
inject_storefront_styles()
render_header(users_by_id, logged_in, products)

if not logged_in:
    render_login(users_by_id)
    st.stop()

current_user = users_by_id[st.session_state["active_user"]]
if st.session_state["active_section"] == "Home":
    render_home(products)
elif st.session_state["active_section"] == "Recommendations":
    coordinator = get_coordinator(MODEL_OPTIONS[st.session_state["model_mode"]])
    render_recommendations(coordinator, products, current_user)
elif st.session_state["active_section"] == "Favorites":
    render_favorites(products)
elif st.session_state["active_section"] == "Cart":
    render_cart(products)
else:
    render_catalog(products)

render_footer()
