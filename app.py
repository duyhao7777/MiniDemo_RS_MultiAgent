from __future__ import annotations

from pathlib import Path
from textwrap import shorten

import streamlit as st

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    CoordinatorAgent,
    Product,
    Recommendation,
    User,
    UserInteraction,
    load_catalog,
    load_interactions,
    load_users,
    normalize_vietnamese,
)
from agents.evaluation_agent import EvaluationMetrics

DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "catalog.csv"
USERS_PATH = DATA_DIR / "users.csv"
INTERACTIONS_PATH = DATA_DIR / "user_interactions.csv"

NO_CATEGORY = "Tất cả danh mục"
MODEL_OPTIONS = {
    "Mới (Sublinear TF + English stop-words)": False,
    "Baseline (Bản gốc)": True,
}
DEFAULT_MODEL = "Mới (Sublinear TF + English stop-words)"
def category_label(category: str) -> str:
    return category


# --------------------------------------------------------------------------- #
# Dữ liệu & backend
# --------------------------------------------------------------------------- #
@st.cache_data
def get_catalog() -> tuple[Product, ...]:
    return tuple(load_catalog(DATA_PATH))


@st.cache_data
def get_users() -> tuple[User, ...]:
    return tuple(load_users(USERS_PATH))


@st.cache_data
def get_interactions() -> tuple[UserInteraction, ...]:
    return tuple(load_interactions(INTERACTIONS_PATH))


@st.cache_resource
def get_coordinator(use_baseline: bool) -> CoordinatorAgent:
    config = BASELINE_CONFIG if use_baseline else DEFAULT_CONFIG
    return CoordinatorAgent(list(get_catalog()), config=config)


def run_recommendation(
    coordinator: CoordinatorAgent,
    seed_product_id: str | None,
    preferences: str,
    preferred_category: str | None,
    limit: int,
    only_selected_category: bool,
) -> tuple[list[Recommendation], EvaluationMetrics, bool]:
    """Gọi CoordinatorAgent qua một điểm trung gian để dễ cập nhật khi API thay đổi."""
    # TODO(Hieu/Hao): UI still calls legacy recommend() without user_id; switch
    # this wrapper to recommend_for_user() once the parser contract is approved.
    is_filtered = only_selected_category and preferred_category is not None
    recommendations, metrics = coordinator.recommend(
        seed_product_id=seed_product_id,
        preferences=preferences,
        preferred_category=preferred_category,
        limit=limit,
        only_preferred_category=is_filtered,
    )
    return recommendations, metrics, is_filtered


# --------------------------------------------------------------------------- #
# Tiện ích hiển thị
# --------------------------------------------------------------------------- #
def format_price(price_vnd: int) -> str:
    if price_vnd <= 0:
        return "Chưa có giá"
    return f"{price_vnd:,.0f} đ".replace(",", ".")


def short(text: str, width: int) -> str:
    return shorten(text, width=width, placeholder="…")


def render_tag_badges(
    product: Product,
    seed_product: Product | None,
    query_tokens: set[str],
    max_tags: int = 6,
) -> str:
    """Tag khớp với sản phẩm gốc hoặc từ khóa được tô xanh."""
    seed_tags = set(seed_product.tags) if seed_product else set()
    badges = []
    for tag in product.tags[:max_tags]:
        tag_tokens = set(normalize_vietnamese(tag).split())
        label = tag.replace("-", " ")
        if tag in seed_tags or query_tokens & tag_tokens:
            badges.append(f":green-badge[{label}]")
        else:
            badges.append(f":gray-badge[{label}]")
    return " ".join(badges)


def build_catalog_rows(products: tuple[Product, ...]) -> list[dict[str, str]]:
    return [
        {
            "Mã": product.product_id,
            "Sản phẩm": product.title,
            "Danh mục": category_label(product.category),
            "Thương hiệu": product.brand,
            "Giá": format_price(product.price_vnd),
            "Đánh giá": f"★ {product.rating:.1f} ({product.review_count:,})",
            "Tags": ", ".join(tag.replace("-", " ") for tag in product.tags),
        }
        for product in products
    ]


# --------------------------------------------------------------------------- #
# Session state & callbacks
# --------------------------------------------------------------------------- #
def init_session_state(default_user_id: str) -> None:
    st.session_state.setdefault("active_user", None)
    st.session_state.setdefault("login_profile", default_user_id)
    st.session_state.setdefault("seed_choice", "")
    st.session_state.setdefault("preferences", "")
    st.session_state.setdefault("category_choice", NO_CATEGORY)
    st.session_state.setdefault("only_selected_category", False)
    st.session_state.setdefault("limit", 6)
    st.session_state.setdefault("model_mode", DEFAULT_MODEL)
    st.session_state.setdefault("has_submitted", False)


def logout_demo() -> None:
    st.session_state["active_user"] = None
    st.session_state["has_submitted"] = False
    st.session_state["seed_choice"] = ""
    st.session_state["preferences"] = ""
    st.session_state["category_choice"] = NO_CATEGORY
    st.session_state["only_selected_category"] = False


def mark_submitted() -> None:
    st.session_state["has_submitted"] = True


def select_seed_from_card(product_id: str) -> None:
    st.session_state["seed_choice"] = product_id
    st.session_state["has_submitted"] = True


def reset_filters() -> None:
    st.session_state["seed_choice"] = ""
    st.session_state["preferences"] = ""
    st.session_state["category_choice"] = NO_CATEGORY
    st.session_state["only_selected_category"] = False
    st.session_state["limit"] = 6
    st.session_state["has_submitted"] = False


# --------------------------------------------------------------------------- #
# Trang đăng nhập
# --------------------------------------------------------------------------- #
def render_login_page(users_by_id: dict[str, User]) -> None:
    with st.sidebar:
        st.markdown("### :material/auto_awesome: Beauty Finder")
        st.caption("Gợi ý sản phẩm chăm sóc cá nhân")
        st.badge("Chế độ demo", icon=":material/science:", color="orange")

    st.space("large")
    left, right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")

    with left:
        st.badge("BEAUTY FINDER · BẢN DEMO", icon=":material/auto_awesome:", color="orange")
        st.title("Chăm sóc theo gu của bạn")
        st.write(
            "Khám phá sản phẩm làm đẹp bằng cách tìm theo tên sản phẩm hoặc mô tả "
            "điều bạn đang cần."
        )
        st.space("medium")
        with st.container(border=True):
            st.markdown("#### Bắt đầu trong ba bước")
            st.caption(":material/person:  Chọn một hồ sơ demo có sẵn")
            st.caption(":material/search:  Tìm bằng sản phẩm hoặc từ khóa")
            st.caption(":material/lightbulb:  Xem lý do và độ phù hợp của gợi ý")
        st.caption("Catalog mẫu · Amazon Reviews 2023 · 200 sản phẩm")

    with right:
        with st.container(border=True):
            st.subheader("Vào bản demo", anchor=False)
            st.caption("Chọn hồ sơ để xem trải nghiệm cá nhân hóa.")
            with st.form("demo_login_form", border=False):
                selected_profile = st.selectbox(
                    f"Hồ sơ demo · {len(users_by_id)} hồ sơ",
                    options=list(users_by_id.keys()),
                    format_func=lambda user_id: (
                        f"{user_id} · {category_label(users_by_id[user_id].preferred_category)}"
                    ),
                    key="login_profile",
                )
                submitted = st.form_submit_button(
                    "Khám phá sản phẩm",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                )
            if submitted:
                selected_user = users_by_id[selected_profile]
                st.session_state["active_user"] = selected_profile
                st.session_state["category_choice"] = selected_user.preferred_category
                st.session_state["only_selected_category"] = False
                st.session_state["seed_choice"] = ""
                st.session_state["preferences"] = ""
                st.session_state["has_submitted"] = False
                st.rerun()


# --------------------------------------------------------------------------- #
# Thẻ sản phẩm
# --------------------------------------------------------------------------- #
def render_product_card(
    index: int,
    recommendation: Recommendation,
    preferred_category: str | None,
    is_filtered: bool,
    seed_product: Product | None,
    query_tokens: set[str],
) -> None:
    product = recommendation.product
    with st.container(border=True):
        badges = [f":primary-badge[#{index + 1}]"]
        # Khi đã lọc cứng theo danh mục thì sản phẩm nào cũng khớp, không cần nhắc lại.
        if (
            not is_filtered
            and preferred_category is not None
            and product.category == preferred_category
        ):
            badges.append(":green-badge[:material/star: Danh mục ưu tiên]")
        st.markdown(" ".join(badges))

        st.markdown(f"#### {short(product.title, 90)}")
        st.caption(
            f"{category_label(product.category)} · {product.brand} · {format_price(product.price_vnd)} · "
            f"★ {product.rating:.1f} ({product.review_count:,})"
        )
        if product.description:
            st.write(short(product.description, 170))

        st.markdown(f":material/lightbulb: {recommendation.explanation}")

        tag_markup = render_tag_badges(product, seed_product, query_tokens)
        if tag_markup:
            st.markdown(tag_markup)

        score_col, button_col = st.columns([1, 1], vertical_alignment="center")
        with score_col:
            st.caption(
                f"Điểm **{recommendation.score:.3f}** · "
                f"TF-IDF **{recommendation.similarity:.3f}**",
                help=(
                    "Điểm = độ tương đồng TF-IDF + điểm cộng danh mục (nếu có). "
                    "TF-IDF trên văn bản ngắn thường nhỏ hơn 1."
                ),
            )
        with button_col:
            st.button(
                "Tìm tương tự",
                key=f"use_seed_{product.product_id}",
                icon=":material/auto_awesome:",
                width="stretch",
                on_click=select_seed_from_card,
                args=(product.product_id,),
            )


# --------------------------------------------------------------------------- #
# Trang chính
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Beauty Finder | MiniDemo",
    page_icon=":material/shopping_bag:",
    layout="wide",
    initial_sidebar_state="expanded",
)

users = get_users()
users_by_id = {user.user_id: user for user in users}
init_session_state(users[0].user_id)

if st.session_state["active_user"] not in users_by_id:
    render_login_page(users_by_id)
    st.stop()

products = get_catalog()
products_by_id = {product.product_id: product for product in products}
category_options = [NO_CATEGORY] + sorted({p.category for p in products})
current_user = users_by_id[st.session_state["active_user"]]
user_interactions = [
    item for item in get_interactions() if item.user_id == current_user.user_id
]

# ----- Sidebar -------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### :material/auto_awesome: Beauty Finder")
    with st.container(border=True):
        st.markdown(f"**{current_user.user_id}**")
        st.caption(
            f"Danh mục quan tâm: {category_label(current_user.preferred_category)} · "
            f"★{current_user.avg_rating:.1f} · "
            f"{current_user.interaction_count} tương tác"
        )
        st.button(
            "Đăng xuất",
            icon=":material/logout:",
            width="stretch",
            key="logout_btn",
            on_click=logout_demo,
        )

    st.header("Bộ lọc")
    category_choice = st.selectbox(
        "Danh mục",
        options=category_options,
        format_func=category_label,
        key="category_choice",
    )
    if category_choice == NO_CATEGORY and st.session_state["only_selected_category"]:
        st.session_state["only_selected_category"] = False
    only_selected_category = st.toggle(
        "Chỉ hiện đúng danh mục này",
        key="only_selected_category",
        disabled=(category_choice == NO_CATEGORY),
        help=(
            "Tắt: sản phẩm thuộc danh mục đã chọn được xếp cao hơn (+0.12 điểm) "
            "nhưng danh mục khác vẫn có thể xuất hiện. Bật: chỉ lấy đúng danh mục."
        ),
    )
    limit = st.slider("Số gợi ý", min_value=1, max_value=10, key="limit")

    with st.expander("Nâng cao", icon=":material/tune:"):
        model_mode = st.selectbox(
            "Phiên bản mô hình",
            options=list(MODEL_OPTIONS.keys()),
            key="model_mode",
            help="So sánh mô hình mới với bản baseline gốc.",
        )

    st.button(
        "Đặt lại",
        icon=":material/restart_alt:",
        width="stretch",
        key="reset_btn",
        on_click=reset_filters,
    )

coordinator = get_coordinator(MODEL_OPTIONS[model_mode])

# ----- Tiêu đề & ô tìm kiếm ------------------------------------------------- #
st.badge("GỢI Ý CÁ NHÂN", icon=":material/auto_awesome:", color="orange")
st.title("Tìm món chăm sóc hợp với bạn")
st.caption(
    f"Xin chào {current_user.user_id}. Tìm theo sản phẩm bạn quan tâm hoặc mô tả nhu cầu bằng từ khóa."
)

with st.container(border=True):
    st.subheader("Bắt đầu tìm kiếm", anchor=False)
    st.caption("Bạn có thể chọn sản phẩm, nhập từ khóa hoặc kết hợp cả hai.")
    with st.form("product_search_form", border=False):
        seed_col, query_col = st.columns([1, 1], gap="medium")
        with seed_col:
            seed_choice = st.selectbox(
                "Sản phẩm bạn quan tâm",
                options=[""] + [product.product_id for product in products],
                format_func=lambda product_id: (
                    "— Không chọn —"
                    if not product_id
                    else f"{short(products_by_id[product_id].title, 54)} · {product_id}"
                ),
                key="seed_choice",
            )
        with query_col:
            preferences = st.text_input(
                "Từ khóa",
                placeholder="Ví dụ: moisturizing cream, dry hair shampoo",
                help="Catalog hiện chủ yếu bằng tiếng Anh; từ khóa tiếng Anh thường khớp tốt hơn.",
                key="preferences",
            )
        st.form_submit_button(
            "Tìm sản phẩm phù hợp",
            type="primary",
            icon=":material/search:",
            width="stretch",
            on_click=mark_submitted,
        )

# ----- Lịch sử người dùng --------------------------------------------------- #
if user_interactions:
    with st.expander(
        f"Sản phẩm {current_user.user_id} từng đánh giá ({len(user_interactions)})",
        icon=":material/history:",
    ):
        st.caption("Chọn một sản phẩm trong lịch sử để dùng làm điểm bắt đầu tìm kiếm.")
        with st.container(height=300, border=False):
            for idx, interaction in enumerate(user_interactions):
                bought_product = products_by_id.get(interaction.product_id)
                if bought_product is None:
                    continue
                info_col, action_col = st.columns([4, 1.3], vertical_alignment="center")
                with info_col:
                    st.markdown(f"**{short(bought_product.title, 80)}**")
                    review_note = (
                        f" · *“{short(interaction.review_title, 40)}”*"
                        if interaction.review_title
                        else ""
                    )
                    st.caption(
                        f"{category_label(bought_product.category)} · ★ {interaction.rating:.1f} · "
                        f"{interaction.timestamp}{review_note}"
                    )
                with action_col:
                    st.button(
                        "Dùng làm gốc",
                        key=f"history_seed_{interaction.product_id}_{idx}",
                        icon=":material/auto_awesome:",
                        width="stretch",
                        on_click=select_seed_from_card,
                        args=(interaction.product_id,),
                    )

# ----- Chạy gợi ý ----------------------------------------------------------- #
selected_seed = products_by_id.get(seed_choice) if seed_choice else None
preferred_category = None if category_choice == NO_CATEGORY else category_choice

outcome: tuple[list[Recommendation], EvaluationMetrics, bool] | None = None
problem: tuple[str, str, str] | None = None  # (loại, tiêu đề, nội dung)

if st.session_state["has_submitted"]:
    if not seed_choice and not preferences.strip():
        problem = (
            "warning",
            "Thiếu thông tin đầu vào",
            "Hãy chọn một sản phẩm hoặc nhập từ khóa.",
        )
    else:
        try:
            outcome = run_recommendation(
                coordinator=coordinator,
                seed_product_id=seed_choice or None,
                preferences=preferences,
                preferred_category=preferred_category,
                limit=limit,
                only_selected_category=only_selected_category,
            )
        except ValueError as error:
            problem = ("error", "Yêu cầu không hợp lệ", str(error))

tab_results, tab_metrics, tab_catalog = st.tabs(
    [
        ":material/recommend: Kết quả",
        ":material/analytics: Đánh giá mô hình",
        f":material/inventory_2: Catalog ({len(products)})",
    ]
)

# ----- Tab kết quả ---------------------------------------------------------- #
with tab_results:
    if problem is not None:
        kind, title, message = problem
        if kind == "warning":
            st.warning(message, title=title, icon=":material/warning:")
        else:
            st.error(message, title=title, icon=":material/error:")
    elif outcome is None:
        st.info(
            "Chọn sản phẩm hoặc nhập từ khóa ở trên, rồi bấm **Tìm**.",
            title="Sẵn sàng gợi ý",
            icon=":material/tips_and_updates:",
        )
    else:
        recommendations, metrics, is_filtered = outcome

        context_parts = []
        if selected_seed is not None:
            context_parts.append(f"Dựa trên **{short(selected_seed.title, 60)}**")
        if preferences.strip():
            context_parts.append(f"Từ khóa **{preferences.strip()}**")
        if preferred_category is not None:
            verb = "Chỉ lấy" if is_filtered else "Ưu tiên"
            context_parts.append(f"{verb} **{category_label(preferred_category)}**")
        st.caption(" · ".join(context_parts))

        if not recommendations:
            st.info(
                "Thử bỏ lọc danh mục hoặc đổi từ khóa.",
                title="Không có sản phẩm phù hợp",
                icon=":material/search_off:",
            )
        else:
            query_tokens = set(normalize_vietnamese(preferences).split())
            columns = st.columns(2, gap="medium")
            for index, recommendation in enumerate(recommendations):
                with columns[index % 2]:
                    render_product_card(
                        index,
                        recommendation,
                        preferred_category,
                        is_filtered,
                        selected_seed,
                        query_tokens,
                    )

# ----- Tab đánh giá mô hình ------------------------------------------------- #
with tab_metrics:
    if outcome is None:
        st.info(
            "Chạy một lượt gợi ý để xem các chỉ số.",
            title="Chưa có dữ liệu đánh giá",
            icon=":material/analytics:",
        )
    else:
        recommendations, metrics, is_filtered = outcome
        metric_columns = st.columns(3)
        metric_columns[0].metric(
            "Độ phủ catalog",
            f"{metrics.catalog_coverage:.1%}",
            border=True,
            height="stretch",
            help="Tỷ lệ sản phẩm trong toàn bộ catalog xuất hiện trong danh sách gợi ý.",
        )
        metric_columns[1].metric(
            "Độ đa dạng",
            f"{metrics.intra_list_diversity:.3f}",
            border=True,
            height="stretch",
            help=(
                "1 trừ cosine similarity trung bình giữa các cặp sản phẩm được gợi ý. "
                "Càng gần 1 thì danh sách càng đa dạng."
            ),
        )
        metric_columns[2].metric(
            "Độ liên quan TB",
            f"{metrics.mean_relevance:.3f}",
            border=True,
            height="stretch",
            help=(
                "Cosine similarity trung bình giữa truy vấn và các sản phẩm được gợi ý. "
                "Với TF-IDF trên văn bản ngắn, 0.15–0.40 là mức bình thường."
            ),
        )
        scope = f"Top-{len(recommendations)}"
        if is_filtered:
            scope += f" trong danh mục {category_label(preferred_category)}"
        st.caption(f"Tính trên {scope}.")

    config = coordinator.config
    config_rows = [
        {"Tham số": "Tên cấu hình", "Giá trị": config.name},
        {
            "Tham số": "Chuẩn hóa văn bản",
            "Giá trị": "Bật" if config.normalize_vietnamese else "Tắt",
        },
        {
            "Tham số": "Sublinear TF",
            "Giá trị": "Bật" if config.sublinear_tf else "Tắt",
        },
        {
            "Tham số": "Stop-words",
            "Giá trị": "English" if config.stop_words == "english" else "Tắt",
        },
        {
            "Tham số": "Trọng số trường",
            "Giá trị": (
                "Đồng đều"
                if config.field_weights is None
                else ", ".join(
                    f"{field}={weight}" for field, weight in config.field_weights.items()
                )
            ),
        },
        {
            "Tham số": "Công thức xếp hạng",
            "Giá trị": (
                f"{config.similarity_weight:.2f} × similarity + "
                f"{config.category_bonus:.2f} (nếu khớp danh mục)"
            ),
        },
    ]
    with st.expander("Cấu hình mô hình đang chạy", icon=":material/settings:"):
        st.table(
            config_rows,
            alt="Bảng tham số cấu hình mô hình gợi ý đang kích hoạt",
        )

# ----- Tab catalog ---------------------------------------------------------- #
with tab_catalog:
    st.dataframe(
        build_catalog_rows(products),
        hide_index=True,
        alt=f"Bảng danh sách {len(products)} sản phẩm trong catalog",
    )
