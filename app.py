import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart Multimodal Book Recommendation",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background-color: #d8dce3; }

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    max-width: 1000px !important;
}

/* HEADER */
.page-header { margin-bottom: 1.25rem; }
.page-header h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    color: #1a1a1a !important;
    margin: 0 0 0.2 0 !important;
}

/* SEARCH */
div[data-baseweb="input"] > div {
    background-color: #ffffff !important;
    border: 2px solid #1a1a1a !important;
    border-radius: 12px !important;
    box-shadow: 3px 3px 0px #1a1a1a !important;
}
input {
    color: #1a1a1a !important;
    font-size: 1rem !important;
    font-family: 'Inter', sans-serif !important;
}

/* RESULT LABEL */
.result-label {
    font-size: 0.82rem;
    color: #5a5f6e;
    font-weight: 500;
    margin: 0.75rem 0 0.85rem 0;
    display: block;
}

/* BOOK CARD */
.book-card {
    background-color: #f5f6f8;
    border: 2px solid #1a1a1a;
    border-radius: 16px;
    box-shadow: 4px 4px 0px #1a1a1a;
    padding: 1rem;
    margin-bottom: 1rem;
    display: flex;
    flex-direction: row;
    align-items: flex-start;
    gap: 1rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    text-decoration: none;
}
.book-card:hover {
    transform: translate(-2px, -2px);
    box-shadow: 6px 6px 0px #1a1a1a;
}

/* COVER */
.book-cover {
    flex: 0 0 120px;
    width: 120px;
    height: 175px;
    border: 2px solid #1a1a1a;
    border-radius: 10px;
    overflow: hidden;
    background-color: #dde1e7;
    display: flex;
    align-items: center;
    justify-content: center;
}
.book-cover img {
    width: 120px;
    height: 175px;
    object-fit: cover;
    display: block;
}
.book-cover .no-cover {
    font-size: 2.5rem;
    color: #aaa;
}

/* CONTENT */
.book-content {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
}
.book-title {
    font-size: 2rem;
    font-weight: 800;
    color: #1a1a1a;
    line-height: 1.35;
    margin: 0;
}

/* BADGES */
.badges-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}
.badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border-radius: 8px;
    padding: 3px 10px;
    font-size: 0.77rem;
    font-weight: 600;
    border: 1.5px solid #1a1a1a;
    white-space: nowrap;
    color: #1a1a1a;
}
.badge-cat   { background-color: #dce8ff; }
.badge-rat   { background-color: #fff4cc; }
.badge-price { background-color: #d4f5e2; }
.badge-score { background-color: #95b9c7; font-weight: 700; }

/* DESC */
.book-desc {
    font-size: 0.5rem;
    color: #4a4f5e;
    line-height: 1.5;
    margin: 0;
}

/* PAGINATION BUTTONS */
div.stButton > button {
    background-color: #95b9c7 !important;
    color: #1a1a1a !important;
    border: 2px solid #1a1a1a !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.88rem !important;
    padding: 0.45rem 1rem !important;
    box-shadow: 3px 3px 0px #1a1a1a !important;
    width: 100% !important;
    transition: transform 0.1s, box-shadow 0.1s !important;
}
div.stButton > button:hover {
    background-color: #7aaab8 !important;
    box-shadow: 1px 1px 0px #1a1a1a !important;
    transform: translate(2px, 2px) !important;
}
div.stButton > button:active {
    box-shadow: 0px 0px 0px !important;
    transform: translate(3px, 3px) !important;
}
.page-info-text {
    text-align: center;
    font-weight: 700;
    font-size: 0.9rem;
    color: #1a1a1a !important;
    padding-top: 0.55rem;
    display: block;
}

/* EMPTY STATE */
.empty-state {
    background-color: #f5f6f8;
    border: 2px solid #1a1a1a;
    border-radius: 14px;
    padding: 2.5rem;
    text-align: center;
    box-shadow: 4px 4px 0px #1a1a1a;
    margin-top: 1rem;
}
.empty-state .icon { font-size: 2.5rem; display: block; margin-bottom: 0.5rem; }
.empty-state p { font-size: 0.95rem; color: #5a5f6e !important; margin: 0; line-height: 1.65; }
</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown("""
<div class="page-header">
    <h1>Smart Book Recommendation</h1>
</div>
""", unsafe_allow_html=True)

# LOAD DATA & MODEL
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

# SEARCH
query = st.text_input("", placeholder="🔎  Cari judul, kategori, atau deskripsi buku...")

# PAGINATION STATE
if "page" not in st.session_state:
    st.session_state.page = 0
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "cached_results" not in st.session_state:
    st.session_state.cached_results = None

if query != st.session_state.last_query:
    st.session_state.page = 0
    st.session_state.last_query = query
    st.session_state.cached_results = None  # clear cache when query changes

PAGE_SIZE = 10

# RECOMMENDATION ENGINE
def recommend(q):
    q = str(q).lower()
    q_vec = tfidf.transform([q])
    text_scores = cosine_similarity(q_vec, tfidf_matrix).flatten()

    query_vector = np.random.rand(512)
    image_scores = cosine_similarity([query_vector], image_embeddings).flatten()

    text_scores  = (text_scores  - text_scores.min())  / (text_scores.max()  - text_scores.min()  + 1e-9)
    image_scores = (image_scores - image_scores.min()) / (image_scores.max() - image_scores.min() + 1e-9)

    final_scores = (0.8 * text_scores) + (0.2 * image_scores)

    df_temp = df.copy()
    df_temp["score"] = final_scores
    df_temp = df_temp[df_temp["score"] >= 0.1]
    return df_temp.sort_values("score", ascending=False)


# CARD BUILDER — pure HTML, no st.image()
def build_card(row):
    title    = str(row.get("title", "Unknown Title")).replace("<", "&lt;").replace(">", "&gt;")
    category = str(row.get("category", "-"))
    rating   = str(row.get("rating", "-"))
    price    = str(row.get("price", "-"))
    desc     = str(row.get("description", ""))
    short    = (desc[:300] + "...") if len(desc) > 300 else desc
    img_url  = str(row.get("image_url", ""))

    if img_url and img_url != "nan":
        cover_html = f'<img src="{img_url}" alt="cover" loading="lazy" />'
    else:
        cover_html = '<span class="no-cover">📖</span>'

    return f"""
<div class="book-card">
  <div class="book-cover">{cover_html}</div>
  <div class="book-content">
    <p class="book-title">{title}</p>
    <div class="badges-row">
      <span class="badge badge-cat">📚 {category}</span>
      <span class="badge badge-rat">⭐ {rating}</span>
      <span class="badge badge-price">💰 £{price}</span>
      </div>
    <p class="book-desc">{short}</p>
  </div>
</div>"""


# MAIN OUTPUT
if query:
    # Only run recommend() when query changes, not on every page flip
    if st.session_state.cached_results is None:
        st.session_state.cached_results = recommend(query)
    results = st.session_state.cached_results
    total = len(results)
    total_pages = max(1, int(np.ceil(total / PAGE_SIZE)))

    if st.session_state.page >= total_pages:
        st.session_state.page = 0

    start = st.session_state.page * PAGE_SIZE
    end   = start + PAGE_SIZE
    page_data = results.iloc[start:end]

    st.markdown(
        f'<span class="result-label">Menampilkan {start+1}–{min(end, total)} dari <strong>{total}</strong> hasil untuk "<em>{query}</em>"</span>',
        unsafe_allow_html=True
    )

    # Render all cards in one markdown call
    all_cards = "\n".join(build_card(row) for _, row in page_data.iterrows())
    st.markdown(all_cards, unsafe_allow_html=True)

    # PAGINATION
    current_page = st.session_state.page

    # Inject CSS to flush the right column's button to the right edge
    st.markdown("""
    <style>
    div[data-testid="column"]:last-child div.stButton > button {
        float: right;
        width: auto !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
    }
    div[data-testid="column"]:first-child div.stButton > button {
        float: left;
        width: auto !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
    }
    </style>
    """, unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 6, 1])

    with col_l:
        if current_page > 0:
            if st.button("⬅️ Prev", key="prev_btn"):
                st.session_state.page -= 1
                st.rerun()

    with col_c:
        st.markdown(
            f'<span class="page-info-text">Halaman {current_page + 1} dari {total_pages}</span>',
            unsafe_allow_html=True
        )

    with col_r:
        if current_page < total_pages - 1:
            if st.button("Next ➡️", key="next_btn"):
                st.session_state.page += 1
                st.rerun()

    st.markdown("<script>window.scrollTo({top:0,behavior:'smooth'});</script>", unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="empty-state">
        <span class="icon">🔍</span>
        <p>Masukkan kata kunci untuk melihat rekomendasi buku.<br>
        Coba cari berdasarkan judul, kategori, atau topik favoritmu!</p>
    </div>
    """, unsafe_allow_html=True)