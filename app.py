from pathlib import Path

import streamlit as st

from agents import CoordinatorAgent, Product, load_catalog


DATA_PATH = Path(__file__).parent / "data" / "catalog.csv"
PRODUCTS = load_catalog(DATA_PATH)
COORDINATOR = CoordinatorAgent(PRODUCTS)
PRODUCTS_BY_ID = {product.product_id: product for product in PRODUCTS}


def format_price(price_vnd: int) -> str:
    return f"{price_vnd:,.0f} VND".replace(",", ".")


st.set_page_config(page_title="MiniDemo RS MultiAgent", page_icon="🛍️", layout="wide")
st.title("🛍️ Demo hệ thống gợi ý đa tác tử")
st.caption(
    "Gợi ý sản phẩm theo nội dung catalog mẫu bằng TF-IDF và cosine similarity. "
    "Mọi xử lý chạy cục bộ."
)

with st.sidebar:
    st.header("Tùy chỉnh gợi ý")
    seed_choice = st.selectbox(
        "Sản phẩm bạn quan tâm",
        options=[""] + [product.product_id for product in PRODUCTS],
        format_func=lambda product_id: (
            "Không chọn sản phẩm (dùng mô tả)" if not product_id else
            f"{PRODUCTS_BY_ID[product_id].title} · {product_id}"
        ),
    )
    preferences = st.text_input(
        "Từ khóa / sở thích bổ sung",
        placeholder="Ví dụ: Bluetooth pin lâu, học tập, làm việc...",
    )
    category_options = ["Không ưu tiên"] + sorted({p.category for p in PRODUCTS})
    category_choice = st.selectbox("Ưu tiên danh mục (tùy chọn)", category_options)
    limit = st.slider("Số sản phẩm gợi ý", min_value=1, max_value=10, value=5)
    submitted = st.button("Gợi ý sản phẩm", type="primary", use_container_width=True)

if submitted:
    if not seed_choice and not preferences.strip():
        st.warning("Hãy chọn một sản phẩm hoặc nhập từ khóa sở thích.")
    else:
        try:
            recommendations, metrics = COORDINATOR.recommend(
                seed_product_id=seed_choice or None,
                preferences=preferences,
                preferred_category=(
                    None if category_choice == "Không ưu tiên" else category_choice
                ),
                limit=limit,
            )
        except ValueError as error:
            st.error(str(error))
        else:
            if not recommendations:
                st.info("Không tìm thấy sản phẩm phù hợp với bộ lọc.")
            else:
                st.subheader("Kết quả gợi ý")
                columns = st.columns(2)
                for index, recommendation in enumerate(recommendations):
                    product: Product = recommendation.product
                    with columns[index % 2]:
                        with st.container(border=True):
                            st.markdown(f"### {product.title}")
                            st.caption(
                                f"{product.category} · {product.brand} · "
                                f"{format_price(product.price_vnd)}"
                            )
                            st.write(product.description)
                            st.write(f"**Vì sao được gợi ý?** {recommendation.explanation}")
                            st.progress(
                                min(max(recommendation.score, 0.0), 1.0),
                                text=f"Điểm xếp hạng: {recommendation.score:.3f}",
                            )
                            st.caption(
                                f"Cosine similarity với hồ sơ: "
                                f"{recommendation.similarity:.3f} · "
                                f"Tags: {', '.join(product.tags)}"
                            )

                st.subheader("Đánh giá danh sách hiện tại")
                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Catalog coverage", f"{metrics.catalog_coverage:.1%}"
                )
                metric_columns[1].metric(
                    "Intra-list diversity", f"{metrics.intra_list_diversity:.3f}"
                )
                metric_columns[2].metric(
                    "Mean relevance", f"{metrics.mean_relevance:.3f}"
                )
                st.caption(
                    "Các chỉ số mô tả catalog mẫu, không thay thế đánh giá bằng nhãn "
                    "relevance hoặc dữ liệu giao dịch thực."
                )
else:
    st.info("Chọn sản phẩm hoặc nhập từ khóa ở thanh bên rồi bấm **Gợi ý sản phẩm**.")
    st.subheader("Một phần catalog mẫu")
    st.dataframe(
        [
            {
                "Sản phẩm": product.title,
                "Danh mục": product.category,
                "Thương hiệu": product.brand,
                "Giá": format_price(product.price_vnd),
            }
            for product in PRODUCTS[:8]
        ],
        hide_index=True,
        use_container_width=True,
    )
