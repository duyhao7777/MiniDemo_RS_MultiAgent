from __future__ import annotations

from pathlib import Path

import streamlit as st

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    CoordinatorAgent,
    Product,
    Recommendation,
    load_catalog,
    normalize_vietnamese,
)
from agents.evaluation_agent import EvaluationMetrics

DATA_PATH = Path(__file__).parent / "data" / "catalog.csv"

MODEL_OPTIONS = {
    "Mới (Chuẩn hóa TV + Trọng số trường)": False,
    "Baseline (Bản gốc)": True,
}

DEMO_PROFILES = {
    "linh": "Linh Nguyễn",
    "minh": "Minh Trần",
    "an": "An Phạm",
}


@st.cache_data
def get_catalog() -> tuple[Product, ...]:
    return tuple(load_catalog(DATA_PATH))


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
) -> tuple[list[Recommendation], EvaluationMetrics, bool, int]:
    """Gọi CoordinatorAgent qua một điểm trung gian để dễ cập nhật khi API thay đổi."""
    if only_selected_category and preferred_category is not None:
        all_recommendations, metrics = coordinator.recommend(
            seed_product_id=seed_product_id,
            preferences=preferences,
            preferred_category=preferred_category,
            limit=len(coordinator.products),
        )
        filtered = [
            item
            for item in all_recommendations
            if item.product.category == preferred_category
        ][:limit]
        return filtered, metrics, True, len(all_recommendations)

    recommendations, metrics = coordinator.recommend(
        seed_product_id=seed_product_id,
        preferences=preferences,
        preferred_category=preferred_category,
        limit=limit,
    )
    return recommendations, metrics, False, len(recommendations)


def format_price(price_vnd: int) -> str:
    return f"{price_vnd:,.0f} VND".replace(",", ".")


def init_session_state() -> None:
    st.session_state.setdefault("active_user", None)
    st.session_state.setdefault("login_profile", "linh")
    st.session_state.setdefault("seed_choice", "")
    st.session_state.setdefault("preferences", "")
    st.session_state.setdefault("category_choice", "Không ưu tiên")
    st.session_state.setdefault("only_selected_category", False)
    st.session_state.setdefault("limit", 5)
    st.session_state.setdefault("model_mode", "Mới (Chuẩn hóa TV + Trọng số trường)")
    st.session_state.setdefault("has_submitted", False)


def render_login_page() -> None:
    with st.sidebar:
        st.markdown("### :material/shopping_bag: MiniDemo")
        st.caption("Bản demo giao diện gợi ý sản phẩm")
        st.badge("Đăng nhập demo", icon=":material/person:", color="blue")

    st.space("large")
    left, right = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")

    with left:
        st.badge("MINIDEMO · HỆ THỐNG GỢI Ý", icon=":material/auto_awesome:", color="blue")
        st.title("Tìm món hợp với bạn.")
        st.write(
            "Khám phá sản phẩm từ sở thích và nội dung bạn quan tâm. Tín hiệu từ "
            "lịch sử cộng đồng sẽ được bổ sung khi dữ liệu sẵn sàng."
        )
        st.space("small")
        with st.container(border=True):
            st.markdown("**Một trải nghiệm gợi ý rõ ràng**")
            st.caption("Tìm theo sản phẩm hoặc mô tả điều bạn đang cần.")
            st.caption("Xem vì sao từng sản phẩm xuất hiện trong danh sách.")
            st.caption("Giao diện được chuẩn bị để kết hợp nội dung và tín hiệu cộng đồng.")

    with right:
        with st.container(border=True):
            st.subheader("Đăng nhập bản demo", anchor=False)
            st.caption("Chọn một hồ sơ mẫu để mở giao diện.")
            with st.form("demo_login_form", border=False):
                st.selectbox(
                    "Hồ sơ người dùng",
                    options=list(DEMO_PROFILES),
                    format_func=lambda user_id: DEMO_PROFILES[user_id],
                    key="login_profile",
                )
                submitted = st.form_submit_button(
                    "Tiếp tục",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                )
            st.caption(
                "Đây là đăng nhập mô phỏng cho demo giao diện. Tài khoản thật và "
                "lịch sử người dùng cần được kết nối với backend."
            )
            if submitted:
                st.session_state["active_user"] = st.session_state["login_profile"]
                st.session_state["has_submitted"] = False
                st.rerun()


def logout_demo() -> None:
    st.session_state["active_user"] = None
    st.session_state["has_submitted"] = False
    st.session_state["seed_choice"] = ""
    st.session_state["preferences"] = ""


def mark_submitted() -> None:
    st.session_state["has_submitted"] = True


def select_seed_from_card(product_id: str) -> None:
    st.session_state["seed_choice"] = product_id
    st.session_state["has_submitted"] = True


def reset_filters() -> None:
    st.session_state["seed_choice"] = ""
    st.session_state["preferences"] = ""
    st.session_state["category_choice"] = "Không ưu tiên"
    st.session_state["only_selected_category"] = False
    st.session_state["limit"] = 5
    st.session_state["has_submitted"] = False


def render_tag_badges(
    product: Product,
    seed_product: Product | None,
    query_tokens: set[str],
) -> str:
    seed_tags = set(seed_product.tags) if seed_product else set()
    badges = []
    for tag in product.tags:
        tag_tokens = set(normalize_vietnamese(tag).split())
        is_match = tag in seed_tags or bool(query_tokens & tag_tokens)
        label = tag.replace("-", " ")
        if is_match:
            badges.append(f":green-badge[:material/check: {label}]")
        else:
            badges.append(f":gray-badge[{label}]")
    return " ".join(badges)


def matched_keywords_for_product(product: Product, query_tokens: set[str]) -> list[str]:
    if not query_tokens:
        return []
    product_tokens = set(normalize_vietnamese(product.searchable_text).split())
    return sorted(query_tokens & product_tokens)


def build_catalog_rows(products: tuple[Product, ...]) -> list[dict[str, str]]:
    return [
        {
            "Mã": product.product_id,
            "Sản phẩm": product.title,
            "Danh mục": product.category,
            "Thương hiệu": product.brand,
            "Giá": format_price(product.price_vnd),
            "Tags": ", ".join(tag.replace("-", " ") for tag in product.tags),
        }
        for product in products
    ]


st.set_page_config(
    page_title="Gợi ý sản phẩm | MiniDemo",
    page_icon=":material/shopping_bag:",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_session_state()

if st.session_state["active_user"] is None:
    render_login_page()
    st.stop()

products = get_catalog()
products_by_id = {product.product_id: product for product in products}
category_options = ["Không ưu tiên"] + sorted({p.category for p in products})
active_user_name = DEMO_PROFILES[st.session_state["active_user"]]

with st.sidebar:
    st.markdown("### :material/shopping_bag: MiniDemo")
    st.caption(f"Đang dùng hồ sơ demo: **{active_user_name}**")
    st.button(
        "Đăng xuất",
        icon=":material/logout:",
        width="stretch",
        key="logout_btn",
        on_click=logout_demo,
    )
    st.space("medium")
    st.header("Bộ lọc gợi ý")
    category_choice = st.selectbox(
        "Ưu tiên danh mục khi xếp hạng",
        options=category_options,
        key="category_choice",
        help=(
            "Sản phẩm thuộc danh mục này được cộng điểm ưu tiên (+0.12) khi xếp hạng, "
            "nhưng hệ thống vẫn có thể hiển thị sản phẩm liên quan từ danh mục khác."
        ),
    )
    if category_choice == "Không ưu tiên" and st.session_state["only_selected_category"]:
        st.session_state["only_selected_category"] = False
    only_selected_category = st.toggle(
        "Chỉ hiển thị đúng danh mục đã chọn",
        key="only_selected_category",
        disabled=(category_choice == "Không ưu tiên"),
        help=(
            "Lọc hiển thị sau khi hệ thống xếp hạng, giữ nguyên thứ tự điểm từ "
            "CoordinatorAgent."
        ),
    )
    limit = st.slider("Số sản phẩm gợi ý", min_value=1, max_value=10, key="limit")
    model_mode = st.selectbox(
        "Phiên bản mô hình",
        options=list(MODEL_OPTIONS.keys()),
        key="model_mode",
        help="So sánh mô hình V6 mới (chuẩn hóa tiếng Việt + trọng số trường) với bản baseline.",
    )
    st.button(
        "Đặt lại tìm kiếm",
        icon=":material/restart_alt:",
        width="stretch",
        key="reset_btn",
        on_click=reset_filters,
    )

coordinator = get_coordinator(MODEL_OPTIONS[model_mode])

st.title("Gợi ý cho bạn", icon=":material/auto_awesome:")
st.caption(f"Xin chào {active_user_name}. Tìm sản phẩm phù hợp với điều bạn đang cần.")

with st.container(border=True):
    st.subheader("Bạn đang tìm gì?", anchor=False)
    st.caption("Chọn một sản phẩm làm điểm bắt đầu, nhập từ khóa, hoặc kết hợp cả hai.")
    with st.form("product_search_form", border=False):
        seed_col, query_col = st.columns([1, 1], gap="medium")
        with seed_col:
            seed_choice = st.selectbox(
                "Sản phẩm bạn quan tâm",
                options=[""] + [product.product_id for product in products],
                format_func=lambda product_id: (
                    "Không chọn sản phẩm"
                    if not product_id
                    else f"{products_by_id[product_id].title} · {product_id}"
                ),
                key="seed_choice",
            )
        with query_col:
            preferences = st.text_input(
                "Từ khóa hoặc sở thích",
                placeholder="Ví dụ: tai nghe bluetooth pin lâu",
                help="Có thể nhập tiếng Việt có dấu hoặc không dấu.",
                key="preferences",
            )
        st.form_submit_button(
            "Tìm gợi ý",
            type="primary",
            icon=":material/search:",
            width="stretch",
            on_click=mark_submitted,
        )

st.caption(
    "Bản hiện tại gợi ý theo nội dung sản phẩm trong catalog mẫu. Tín hiệu từ lịch sử "
    "tương tác của cộng đồng sẽ được kết nối khi backend và dữ liệu sẵn sàng."
)

selected_seed = products_by_id.get(seed_choice) if seed_choice else None
if selected_seed is not None:
    st.caption(f"Sản phẩm làm điểm bắt đầu: **{selected_seed.title}**")

if st.session_state["has_submitted"]:
    if not seed_choice and not preferences.strip():
        st.warning(
            "Hãy chọn một sản phẩm hoặc nhập từ khóa sở thích.",
            title="Thiếu thông tin đầu vào",
            icon=":material/warning:",
        )
    else:
        preferred_category = (
            None if category_choice == "Không ưu tiên" else category_choice
        )
        try:
            recommendations, metrics, is_display_filtered, unfiltered_count = run_recommendation(
                coordinator=coordinator,
                seed_product_id=seed_choice or None,
                preferences=preferences,
                preferred_category=preferred_category,
                limit=limit,
                only_selected_category=only_selected_category,
            )
        except ValueError as error:
            st.error(str(error), title="Yêu cầu không hợp lệ", icon=":material/error:")
        else:
            context_parts = []
            if selected_seed is not None:
                context_parts.append(f"Sản phẩm gốc: **{selected_seed.title}**")
            if preferences.strip():
                context_parts.append(f"Từ khóa: **{preferences.strip()}**")
            if preferred_category is not None:
                mode_label = (
                    "chỉ hiển thị danh mục"
                    if is_display_filtered
                    else "ưu tiên xếp hạng"
                )
                context_parts.append(f"Danh mục ({mode_label}): **{preferred_category}**")
            context_parts.append(f"Mô hình: `{coordinator.config.name}`")
            st.caption(" · ".join(context_parts))

            tab_results, tab_metrics = st.tabs(
                [
                    ":material/recommend: Kết quả gợi ý",
                    (
                        ":material/analytics: Đánh giá kỹ thuật "
                        "(danh sách trước lọc)"
                        if is_display_filtered
                        else ":material/analytics: Đánh giá & cấu hình mô hình"
                    ),
                ]
            )

            with tab_results:
                if is_display_filtered:
                    st.caption(
                        f"Đang hiển thị **{len(recommendations)}/{unfiltered_count}** kết quả "
                        f"sau khi lọc theo danh mục **{preferred_category}** "
                        "(giữ nguyên thứ tự xếp hạng từ hệ thống)."
                    )
                if not recommendations:
                    st.info(
                        "Không tìm thấy sản phẩm phù hợp với bộ lọc hiện tại. "
                        "Thử tắt lọc cứng danh mục hoặc đổi từ khóa.",
                        title="Không có kết quả phù hợp",
                        icon=":material/search_off:",
                    )
                else:
                    query_tokens = set(normalize_vietnamese(preferences).split())
                    columns = st.columns(2)
                    for index, recommendation in enumerate(recommendations):
                        product = recommendation.product
                        with columns[index % 2]:
                            with st.container(border=True):
                                badges = [f":primary-badge[Top #{index + 1}]"]
                                if (
                                    preferred_category is not None
                                    and product.category == preferred_category
                                ):
                                    badges.append(
                                        ":green-badge[:material/star: Khớp danh mục ưu tiên]"
                                    )
                                st.markdown(" ".join(badges))
                                st.markdown(f"### {product.title}")
                                st.caption(
                                    f"{product.category} · {product.brand} · "
                                    f"{format_price(product.price_vnd)}"
                                )
                                st.write(product.description)
                                st.markdown(
                                    f"**Vì sao được gợi ý?** {recommendation.explanation}"
                                )
                                matched_terms = matched_keywords_for_product(
                                    product, query_tokens
                                )
                                if matched_terms:
                                    st.caption(
                                        "Từ tìm thấy trong thông tin sản phẩm: "
                                        + ", ".join(matched_terms[:6])
                                    )
                                tag_markup = render_tag_badges(
                                    product, selected_seed, query_tokens
                                )
                                if tag_markup:
                                    st.markdown(tag_markup)
                                st.caption(
                                    f"Điểm xếp hạng: **{recommendation.score:.3f}** · "
                                    f"Tương đồng TF-IDF: **{recommendation.similarity:.3f}**"
                                )
                                st.caption(
                                    "Điểm xếp hạng gồm độ tương đồng và điểm cộng danh mục (nếu có); "
                                    "Tương đồng TF-IDF đo mức khớp từ ngữ và thường nhỏ hơn 1."
                                )
                                st.button(
                                    "Chọn làm sản phẩm gốc",
                                    key=f"use_seed_{product.product_id}",
                                    icon=":material/auto_awesome:",
                                    on_click=select_seed_from_card,
                                    args=(product.product_id,),
                                )

            with tab_metrics:
                if is_display_filtered:
                    st.caption(
                        "Các chỉ số dưới đây tính trên danh sách xếp hạng đầy đủ trước khi lọc "
                        "theo danh mục."
                    )
                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Độ phủ catalog (Catalog coverage)",
                    f"{metrics.catalog_coverage:.1%}",
                    border=True,
                    height="stretch",
                    help="Tỷ lệ sản phẩm trong toàn bộ catalog xuất hiện ở danh sách gợi ý.",
                )
                metric_columns[1].metric(
                    "Độ đa dạng (Intra-list diversity)",
                    f"{metrics.intra_list_diversity:.3f}",
                    border=True,
                    height="stretch",
                    help=(
                        "Bằng 1 trừ cosine similarity trung bình giữa các cặp sản phẩm được "
                        "gợi ý; càng gần 1.0 thì danh sách càng đa dạng."
                    ),
                )
                metric_columns[2].metric(
                    "Độ liên quan TB (Mean relevance)",
                    f"{metrics.mean_relevance:.3f}",
                    border=True,
                    height="stretch",
                    help=(
                        "Cosine similarity trung bình giữa truy vấn và các sản phẩm được "
                        "xếp hạng. Với TF-IDF trên văn bản ngắn, giá trị 0.15–0.40 là bình thường."
                    ),
                )
                if is_display_filtered:
                    st.caption(
                        "Lưu ý: Các chỉ số trên phản ánh danh sách xếp hạng đầy đủ của "
                        "CoordinatorAgent trước bước lọc hiển thị theo danh mục."
                    )
                st.caption(
                    "Các chỉ số mô tả catalog mẫu, không thay thế đánh giá bằng nhãn "
                    "relevance hoặc dữ liệu giao dịch thực."
                )

                config = coordinator.config
                config_rows = [
                    {"Tham số": "Tên cấu hình", "Giá trị": config.name},
                    {
                        "Tham số": "Chuẩn hóa tiếng Việt (bỏ dấu, đ → d)",
                        "Giá trị": "Bật" if config.normalize_vietnamese else "Tắt",
                    },
                    {
                        "Tham số": "Trọng số trường",
                        "Giá trị": (
                            "Văn bản ghép đồng đều"
                            if config.field_weights is None
                            else ", ".join(
                                f"{field}={weight}"
                                for field, weight in config.field_weights.items()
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
                st.subheader("Cấu hình mô hình đang chạy")
                st.table(
                    config_rows,
                    alt="Bảng tham số cấu hình mô hình gợi ý đang kích hoạt",
                )
else:
    st.info(
        "Chọn sản phẩm hoặc nhập từ khóa ở thanh bên, "
        "sau đó bấm **Gợi ý sản phẩm**.",
        title="Sẵn sàng gợi ý sản phẩm",
        icon=":material/tips_and_updates:",
    )

with st.expander(
    f"Xem danh sách catalog mẫu ({len(products)} sản phẩm)",
    expanded=not st.session_state["has_submitted"],
):
    st.dataframe(
        build_catalog_rows(products),
        hide_index=True,
        alt="Bảng danh sách 28 sản phẩm mẫu trong catalog",
    )
