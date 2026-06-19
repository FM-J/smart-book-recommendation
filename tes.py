import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Smart Multimodal Book Recommendation",
    layout="wide"
)

# =========================
# GLOBAL CSS (UI THEME)
# =========================
st.markdown(
    """
    <style>

    .stApp {
        background-color: #c5c6c7;
        color: #000000;
    }

    h1, h2, h3, p, span, div {
        color: #000000 !important;
    }

    /* SEARCH BAR */
    div[data-baseweb="input"] > div {
        background-color: #e6e6e6 !important;
        border: 2px solid #000000 !important;
        border-radius: 10px !important;
    }

    input {
        color: #000000 !important;
    }

    /* 🔥 GARIS PEMISAH HITAM */
    hr {
        border: none;
        height: 2px;
        background-color: #000000;
    }

    /* 🔥 IMAGE FIX (biar tidak “turun aneh”) */
    .stImage img {
        max-height: 400px;
        object-fit: contain;
        border-radius: 8px;
    }

    /* 🔥 BUTTON STYLE (Prev & Next) */
    div.stButton > button {
        background-color: #95b9c7;
        color: #000000;
        border: 2px solid #000000;
        border-radius: 8px;
        font-weight: 600;
        margin: auto;
        text-align: center;
    }

    div.stButton > button:hover {
        background-color: #95b9c7;
        color: #000000;
        border: 2px solid #000000;
    }

    div.stButton > button {
        display: block;
        margin: auto;
        width: 100%;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("Smart Multimodal Book Recommendation System")

# =========================
# LOAD DATA & MODEL
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("books_multimodal.csv")

@st.cache_resource
def load_models():
    tfidf = pickle.load(open("tfidf.pkl", "rb"))
    tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))
    image_embeddings = pickle.load(open("image_embeddings.pkl", "rb"))
    return tfidf, tfidf_matrix, image_embeddings


df = load_data()
tfidf, tfidf_matrix, image_embeddings = load_models()

image_embeddings = np.array(image_embeddings)

# =========================
# SEARCH INPUT
# =========================
# query = st.text_input("🔎 Cari buku")
query = "f"
# =========================
# PAGINATION STATE
# =========================
if "page" not in st.session_state:
    st.session_state.page = 0

PAGE_SIZE = 10

# =========================
# RECOMMENDATION ENGINE
# =========================
def recommend(query):

    query = str(query).lower()

    q_vec = tfidf.transform([query])

    text_scores = cosine_similarity(
        q_vec,
        tfidf_matrix
    ).flatten()

    query_vector = np.random.rand(512)

    image_scores = cosine_similarity(
        [query_vector],
        image_embeddings
    ).flatten()

    # normalize
    text_scores = (text_scores - text_scores.min()) / (text_scores.max() - text_scores.min() + 1e-9)
    image_scores = (image_scores - image_scores.min()) / (image_scores.max() - image_scores.min() + 1e-9)

    final_scores = (0.8 * text_scores) + (0.2 * image_scores)

    df_temp = df.copy()
    df_temp["score"] = final_scores

    df_temp = df_temp[df_temp["score"] >= 0.1]

    return df_temp.sort_values("score", ascending=False)


# =========================
# UI OUTPUT
# =========================
if query:

    results = recommend(query)

    total_pages = max(1, int(np.ceil(len(results) / PAGE_SIZE)))

    if st.session_state.page >= total_pages:
        st.session_state.page = 0

    start = st.session_state.page * PAGE_SIZE
    end = start + PAGE_SIZE

    page_data = results.iloc[start:end]

    st.subheader(f"📖 Results (Page {st.session_state.page+1}/{total_pages})")

    # =========================
    # BOOK CARDS
    # =========================
    for _, row in page_data.iterrows():

        st.markdown("<hr>", unsafe_allow_html=True)

        # 👉 IMPORTANT CHANGE: align TOP
        col1, col2 = st.columns([1, 3], vertical_alignment="center")

        with col1:
            st.image(row["image_url"], use_container_width=True)
        with col2:
            st.markdown(f"## {row['title']}")

            st.markdown(f"📚 **Category:** {row['category']}")
            st.markdown(f"⭐ **Rating:** {row['rating']}")
            st.markdown(f"💰 **Price:** £{row['price']}")
            st.markdown(f"📦 **Availability:** {row['availability']}")
            st.markdown(f"🎯 **Score:** {round(row['score'], 4)}")

            desc = str(row.get("description", ""))

            st.markdown("**Description:**")
            st.write(desc[:300] + "..." if len(desc) > 300 else desc)

    # =========================
    # PAGINATION
    # =========================
    col_left, col_center, col_right = st.columns([1, 2, 1])

    with col_left:
        col_btn = st.container()
        with col_btn:
            if st.button("⬅️ Prev"):
                if st.session_state.page > 0:
                    st.session_state.page -= 1
                    st.rerun()

    with col_center:
        st.markdown(
            f"<div style='text-align:center; font-weight:600;'>"
            f"Page {st.session_state.page+1} of {total_pages}"
            f"</div>",
            unsafe_allow_html=True
        )

    with col_right:
        col_btn = st.container()
        with col_btn:
            if st.button("Next ➡️"):
                if st.session_state.page < total_pages - 1:
                    st.session_state.page += 1
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

else:

    st.info("Masukkan kata kunci untuk melihat rekomendasi buku.")