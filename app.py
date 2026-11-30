"""
Dashboard Sistem Rekomendasi Buku (Streamlit)
Nama: Evandra Ryan Renata | NRP: 5003241111

Struktur folder:
    app.py
    requirements.txt
    data/BX-Books.csv
    data/BX-Book-Ratings.csv
    data/BX-Users.csv   (opsional, tidak dipakai model)

Jalankan:  streamlit run app.py
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

st.set_page_config(page_title="Book Recommender", page_icon="📚", layout="wide")

DATA_DIR = Path("data")
READ_KW = dict(sep=";", encoding="latin-1", on_bad_lines="skip", low_memory=False)


# ---------------------------------------------------------------------
# 1. DATA & MODEL (logika sama dengan notebook)
# ---------------------------------------------------------------------
BOOK_COLS = ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]


@st.cache_data(show_spinner="Memuat & membersihkan data...")
def load_clean_data(min_user_ratings: int, min_book_ratings: int,
                    data_key: str, _books_bytes: bytes, _ratings_bytes: bytes):
    # data_key dipakai sebagai kunci cache (bytes dengan awalan _ tidak di-hash)
    books = pd.read_csv(io.BytesIO(_books_bytes), usecols=BOOK_COLS, **READ_KW)
    ratings = pd.read_csv(io.BytesIO(_ratings_bytes), **READ_KW)
    for col in ("User-ID", "ISBN", "Book-Rating"):
        if col not in ratings.columns:
            raise ValueError(f"Kolom '{col}' tidak ditemukan di file ratings. "
                             "Pastikan file BX-Book-Ratings.csv (pemisah ';').")

    # Bersihkan tahun terbit
    books["Year-Of-Publication"] = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    valid = books[(books["Year-Of-Publication"] >= 1900) & (books["Year-Of-Publication"] <= 2026)]
    median_year = int(valid["Year-Of-Publication"].median())
    bad = (
        (books["Year-Of-Publication"] < 1900)
        | (books["Year-Of-Publication"] > 2026)
        | books["Year-Of-Publication"].isna()
    )
    books.loc[bad, "Year-Of-Publication"] = median_year
    books["Year-Of-Publication"] = books["Year-Of-Publication"].astype(int)

    books["Book-Title"] = books["Book-Title"].str.strip()
    books["Book-Author"] = books["Book-Author"].fillna("Unknown").str.strip()
    books["Publisher"] = books["Publisher"].fillna("Unknown").str.strip()

    # Rating eksplisit saja, lalu gabung
    explicit = ratings[ratings["Book-Rating"] > 0].copy()
    merged = explicit.merge(
        books[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]],
        on="ISBN", how="inner",
    )

    user_counts = merged["User-ID"].value_counts()
    book_counts = merged["Book-Title"].value_counts()
    filtered = merged[
        merged["User-ID"].isin(user_counts[user_counts >= min_user_ratings].index)
        & merged["Book-Title"].isin(book_counts[book_counts >= min_book_ratings].index)
    ].copy()

    df_clean = filtered.groupby(["User-ID", "Book-Title"], as_index=False).agg(
        {"Book-Rating": "mean", "Book-Author": "first",
         "Year-Of-Publication": "first", "Publisher": "first", "ISBN": "first"}
    )
    return df_clean, len(explicit)


@st.cache_resource(show_spinner="Membangun model CF & TF-IDF...")
def build_models(min_user_ratings: int, min_book_ratings: int,
                 data_key: str, _books_bytes: bytes, _ratings_bytes: bytes):
    df_clean, n_explicit = load_clean_data(min_user_ratings, min_book_ratings,
                                           data_key, _books_bytes, _ratings_bytes)

    book_cat = df_clean["Book-Title"].astype("category")
    user_cat = df_clean["User-ID"].astype("category")
    titles = book_cat.cat.categories.tolist()
    users = user_cat.cat.categories.tolist()
    title_to_idx = {t: i for i, t in enumerate(titles)}

    # Matriks item-user (CF); normalisasi baris agar dot product = cosine similarity
    item_user = csr_matrix(
        (df_clean["Book-Rating"].astype(np.float32),
         (book_cat.cat.codes, user_cat.cat.codes)),
        shape=(len(titles), len(users)),
    )
    cf_mat = normalize(item_user)

    # Content-based (TF-IDF)
    meta = (
        df_clean.drop_duplicates(subset=["Book-Title"])
        .set_index("Book-Title").loc[titles].reset_index()
    )
    soup = (meta["Book-Title"] + " " + meta["Book-Author"] + " " + meta["Book-Author"]
            + " " + meta["Publisher"] + " " + meta["Year-Of-Publication"].astype(str))
    tfidf_mat = TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(soup)

    return dict(df=df_clean, meta=meta, titles=titles, users=users,
                title_to_idx=title_to_idx, cf=cf_mat, cb=tfidf_mat,
                n_explicit=n_explicit)


def item_sim(mat, idx):
    """Cosine similarity satu buku terhadap semua buku."""
    return (mat @ mat[idx].T).toarray().ravel()


def recommend_book(M, title, method, top_n, cf_w, hide_same_author):
    idx = M["title_to_idx"][title]
    cf, cb = item_sim(M["cf"], idx), item_sim(M["cb"], idx)
    score = {"CF": cf, "Content-Based": cb, "Hybrid": cf_w * cf + (1 - cf_w) * cb}[method]

    order = [i for i in np.argsort(score)[::-1] if i != idx]
    if hide_same_author:
        author = M["meta"].loc[idx, "Book-Author"]
        order = [i for i in order if M["meta"].loc[i, "Book-Author"] != author]
    order = order[:top_n]

    meta = M["meta"]
    return pd.DataFrame({
        "Judul": [M["titles"][i] for i in order],
        "Penulis": meta.loc[order, "Book-Author"].values,
        "Penerbit": meta.loc[order, "Publisher"].values,
        "Tahun": meta.loc[order, "Year-Of-Publication"].values,
        "Skor CF": np.round(cf[order], 4),
        "Skor CB": np.round(cb[order], 4),
        "Skor": np.round(score[order], 4),
    })


def recommend_user(M, user_id, top_n, cf_w):
    df = M["df"]
    hist = df[df["User-ID"] == user_id]
    liked = hist[hist["Book-Rating"] >= 7]
    if liked.empty:
        liked = hist
    already = set(hist["Book-Title"])

    w = np.zeros(len(M["titles"]), dtype=np.float32)
    for t, r in zip(liked["Book-Title"], liked["Book-Rating"]):
        w[M["title_to_idx"][t]] = r / 10.0

    # sum_b w_b * sim(b, .)  ==  Xn @ (Xn.T @ w)
    cf = M["cf"] @ (M["cf"].T @ w)
    cb = M["cb"] @ (M["cb"].T @ w)
    score = cf_w * cf + (1 - cf_w) * cb

    order = [i for i in np.argsort(score)[::-1] if M["titles"][i] not in already][:top_n]
    meta = M["meta"]
    rec = pd.DataFrame({
        "Judul": [M["titles"][i] for i in order],
        "Penulis": meta.loc[order, "Book-Author"].values,
        "Tahun": meta.loc[order, "Year-Of-Publication"].values,
        "Skor Preferensi Hybrid": np.round(score[order], 4),
    })
    return rec, hist.sort_values("Book-Rating", ascending=False)


def short(s, n=45):
    return s if len(s) <= n else s[: n - 3] + "..."


def hbar(df, label_col, value_col, color="#1f77b4", hover=None, title=None):
    d = df.copy()
    d["_lab"] = d[label_col].map(short)
    fig = px.bar(d.iloc[::-1], x=value_col, y="_lab", orientation="h",
                 hover_data=hover, title=title)
    fig.update_traces(marker_color=color)
    fig.update_layout(yaxis_title="", height=max(300, 34 * len(d) + 90),
                      margin=dict(l=0, r=10, t=40, b=0))
    return fig


# ---------------------------------------------------------------------
# 2. SIDEBAR
# ---------------------------------------------------------------------
st.sidebar.title("📚 Book Recommender")
st.sidebar.caption("Evandra Ryan Renata · 5003241111")

st.sidebar.subheader("📁 Sumber data")
up_books = st.sidebar.file_uploader("BX-Books.csv", type="csv", key="up_books")
up_ratings = st.sidebar.file_uploader("BX-Book-Ratings.csv", type="csv", key="up_ratings")

folder_ok = all((DATA_DIR / f).exists() for f in ("BX-Books.csv", "BX-Book-Ratings.csv"))

if up_books and up_ratings:
    books_bytes, ratings_bytes = up_books.getvalue(), up_ratings.getvalue()
    data_key = f"upload-{up_books.name}-{len(books_bytes)}-{up_ratings.name}-{len(ratings_bytes)}"
    st.sidebar.success("Memakai file yang diunggah")
elif folder_ok:
    books_bytes = (DATA_DIR / "BX-Books.csv").read_bytes()
    ratings_bytes = (DATA_DIR / "BX-Book-Ratings.csv").read_bytes()
    data_key = f"folder-{len(books_bytes)}-{len(ratings_bytes)}"
    st.sidebar.info("Memakai file dari folder data/ (unggah file untuk menggantinya)")
else:
    st.title("📚 Dashboard Sistem Rekomendasi Buku")
    if up_books or up_ratings:
        st.warning("Unggah **kedua** file: BX-Books.csv dan BX-Book-Ratings.csv.")
    else:
        st.info("👈 Mulai dengan mengunggah **BX-Books.csv** dan **BX-Book-Ratings.csv** "
                "di sidebar. Pemisah kolom harus `;` (format asli Book-Crossing).")
    st.stop()

with st.sidebar.expander("⚙️ Parameter filter data", expanded=False):
    min_u = st.number_input("Min. rating per user", 1, 50, 5)
    min_b = st.number_input("Min. rating per buku", 1, 100, 10)
    st.caption("Default (5 & 10) sama dengan notebook. Mengubahnya akan membangun ulang model.")

try:
    M = build_models(int(min_u), int(min_b), data_key, books_bytes, ratings_bytes)
except Exception as e:
    st.error(f"Gagal memproses data: {e}")
    st.stop()
df, meta, titles, users = M["df"], M["meta"], M["titles"], M["users"]

st.sidebar.metric("Buku", f"{len(titles):,}")
st.sidebar.metric("User aktif", f"{len(users):,}")
st.sidebar.metric("Rating", f"{len(df):,}")

# ---------------------------------------------------------------------
# 3. HALAMAN
# ---------------------------------------------------------------------
st.title("Dashboard Sistem Rekomendasi Buku")
tab_ov, tab_book, tab_user, tab_data, tab_about = st.tabs(
    ["📊 Ringkasan", "📖 Rekomendasi Buku", "👤 Rekomendasi Personal", "🗂️ Data", "ℹ️ Metodologi"]
)

# ---- Ringkasan ----
with tab_ov:
    sparsity = 1 - M["cf"].nnz / (M["cf"].shape[0] * M["cf"].shape[1])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("User aktif", f"{len(users):,}")
    c2.metric("Judul buku", f"{len(titles):,}")
    c3.metric("Rating (setelah filter)", f"{len(df):,}")
    c4.metric("Rata-rata rating", f"{df['Book-Rating'].mean():.2f}")
    c5.metric("Sparsity matriks", f"{sparsity:.2%}")

    a, b = st.columns(2)
    with a:
        d = df["Book-Rating"].round().astype(int).value_counts().sort_index().reset_index()
        d.columns = ["Rating", "Jumlah"]
        fig = px.bar(d, x="Rating", y="Jumlah", title="Distribusi rating")
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        yrs = meta[["Year-Of-Publication"]]
        fig = px.histogram(yrs, x="Year-Of-Publication", nbins=50, title="Distribusi tahun terbit buku")
        fig.update_layout(xaxis_title="Tahun", yaxis_title="Jumlah buku")
        st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        top_books = (df.groupby(["Book-Title", "Book-Author"]).size()
                     .reset_index(name="Jumlah rating").nlargest(10, "Jumlah rating"))
        st.plotly_chart(hbar(top_books, "Book-Title", "Jumlah rating", hover=["Book-Author"],
                             title="10 buku paling banyak dirating"), use_container_width=True)
    with b:
        top_auth = df["Book-Author"].value_counts().head(10).reset_index()
        top_auth.columns = ["Penulis", "Jumlah rating"]
        st.plotly_chart(hbar(top_auth, "Penulis", "Jumlah rating", color="#2ca02c",
                             title="10 penulis terpopuler"), use_container_width=True)

    a, b = st.columns(2)
    with a:
        ua = df.groupby("User-ID").size().reset_index(name="n")
        fig = px.histogram(ua, x="n", nbins=40, title="Jumlah rating per user")
        fig.update_layout(xaxis_title="Rating per user", yaxis_title="Jumlah user")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        min_n = st.slider("Minimal jumlah rating (untuk rata-rata tertinggi)", 5, 100, 20, key="minn")
        agg = (df.groupby(["Book-Title", "Book-Author"])["Book-Rating"]
               .agg(["mean", "size"]).reset_index())
        top_rated = agg[agg["size"] >= min_n].nlargest(10, "mean")
        top_rated["Rata-rata"] = top_rated["mean"].round(2)
        if top_rated.empty:
            st.info("Tidak ada buku yang memenuhi batas minimal.")
        else:
            st.plotly_chart(hbar(top_rated, "Book-Title", "Rata-rata", color="#ff7f0e",
                                 hover=["Book-Author", "size"],
                                 title="10 buku dengan rating rata-rata tertinggi"),
                            use_container_width=True)

# ---- Rekomendasi Buku ----
with tab_book:
    default = titles.index("The Da Vinci Code") if "The Da Vinci Code" in M["title_to_idx"] else 0
    left, right = st.columns([1, 2])
    with left:
        title = st.selectbox("Pilih / ketik judul buku", titles, index=default)
        method = st.radio("Metode", ["Hybrid", "CF", "Content-Based"], horizontal=True)
        cf_w = 0.6
        if method == "Hybrid":
            cf_w = st.slider("Bobot CF (CB = 1 − bobot CF)", 0.0, 1.0, 0.6, 0.05)
        top_n = st.slider("Jumlah rekomendasi", 3, 20, 5)
        hide = st.checkbox("Sembunyikan buku dari penulis yang sama", value=False)

    idx = M["title_to_idx"][title]
    info = df[df["Book-Title"] == title]
    with right:
        st.subheader(title)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Penulis", meta.loc[idx, "Book-Author"])
        m2.metric("Tahun", int(meta.loc[idx, "Year-Of-Publication"]))
        m3.metric("Jumlah rating", len(info))
        m4.metric("Rata-rata rating", f"{info['Book-Rating'].mean():.2f}")
        st.caption(f"Penerbit: {meta.loc[idx, 'Publisher']}")

    rec = recommend_book(M, title, method, top_n, cf_w, hide)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(hbar(rec, "Judul", "Skor", hover=["Penulis", "Skor CF", "Skor CB"],
                             title=f"Top {top_n} rekomendasi ({method})"),
                        use_container_width=True)
    with g2:
        pool = recommend_book(M, title, "Hybrid", 40, cf_w, hide)
        pool["Judul pendek"] = pool["Judul"].map(short)
        fig = px.scatter(pool, x="Skor CF", y="Skor CB", size="Skor", color="Skor",
                         hover_name="Judul pendek", hover_data=["Penulis"],
                         color_continuous_scale="Viridis",
                         title="Peta CF vs Content-Based (40 kandidat teratas)")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(rec, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Unduh hasil (CSV)", rec.to_csv(index=False).encode("utf-8"),
                       file_name="rekomendasi_buku.csv", mime="text/csv")

    with st.expander("Bandingkan ketiga metode berdampingan"):
        cols = st.columns(3)
        for col, mth in zip(cols, ["CF", "Content-Based", "Hybrid"]):
            with col:
                st.markdown(f"**{mth}**")
                r = recommend_book(M, title, mth, top_n, cf_w, hide)
                st.dataframe(r[["Judul", "Penulis", "Skor"]], hide_index=True,
                             use_container_width=True)

# ---- Rekomendasi Personal ----
with tab_user:
    counts = df["User-ID"].value_counts()
    default_u = users.index(638) if 638 in users else users.index(counts.index[0])
    left, right = st.columns([1, 2])
    with left:
        uid = st.selectbox("User-ID", users, index=default_u)
        u_cf = st.slider("Bobot CF (CB = 1 − bobot CF)", 0.0, 1.0, 0.6, 0.05, key="u_cf")
        u_n = st.slider("Jumlah rekomendasi", 3, 20, 5, key="u_n")
        st.caption("Buku yang disukai = rating ≥ 7 (jika tidak ada, seluruh riwayat dipakai).")

    rec_u, hist = recommend_user(M, uid, u_n, u_cf)
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Buku dirating", len(hist))
        m2.metric("Rata-rata rating", f"{hist['Book-Rating'].mean():.2f}")
        m3.metric("Buku disukai (≥7)", int((hist["Book-Rating"] >= 7).sum()))
        top_auth_u = hist["Book-Author"].value_counts().head(5).reset_index()
        top_auth_u.columns = ["Penulis", "Jumlah"]
        st.plotly_chart(hbar(top_auth_u, "Penulis", "Jumlah", color="#9467bd",
                             title="Penulis favorit user"), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Rekomendasi")
        st.plotly_chart(hbar(rec_u, "Judul", "Skor Preferensi Hybrid", color="#2ca02c",
                             hover=["Penulis"]), use_container_width=True)
        st.dataframe(rec_u, hide_index=True, use_container_width=True)
        st.download_button("⬇️ Unduh rekomendasi (CSV)", rec_u.to_csv(index=False).encode("utf-8"),
                           file_name=f"rekomendasi_user_{uid}.csv", mime="text/csv")
    with b:
        st.subheader("Riwayat rating")
        st.dataframe(
            hist[["Book-Title", "Book-Author", "Year-Of-Publication", "Book-Rating"]]
            .rename(columns={"Book-Title": "Judul", "Book-Author": "Penulis",
                             "Year-Of-Publication": "Tahun", "Book-Rating": "Rating"}),
            hide_index=True, use_container_width=True)

# ---- Data ----
with tab_data:
    q = st.text_input("Cari judul / penulis / penerbit")
    view = df
    if q:
        mask = (df["Book-Title"].str.contains(q, case=False, na=False)
                | df["Book-Author"].str.contains(q, case=False, na=False)
                | df["Publisher"].str.contains(q, case=False, na=False))
        view = df[mask]
    st.caption(f"{len(view):,} baris")
    st.dataframe(view, use_container_width=True, hide_index=True)

# ---- Metodologi ----
with tab_about:
    st.markdown(
        """
### Preprocessing
- Tahun terbit di luar 1900–2026 atau tidak valid diganti dengan **median**.
- Hanya **rating eksplisit** (> 0) yang dipakai.
- Filter: user dengan ≥ 5 rating dan buku dengan ≥ 10 rating (dapat diubah di sidebar).
- Rating ganda (user, judul) dirata-rata.

### Collaborative Filtering (item-based)
Matriks item–user berisi rating. Kemiripan antar buku dihitung dengan **cosine similarity**.

### Content-Based
Teks gabungan *judul + penulis (2×) + penerbit + tahun* diubah menjadi **TF-IDF**
(maks. 5000 fitur, stop words bahasa Inggris), lalu dihitung cosine similarity.

### Hybrid
`Skor = bobot_CF × skor_CF + (1 − bobot_CF) × skor_CB`.
Pada rekomendasi personal, skor dari setiap buku favorit user dijumlahkan dengan
bobot `rating / 10`, lalu buku yang sudah dibaca dikeluarkan.

### Catatan
Kemiripan dihitung per permintaan dari matriks sparse (tanpa menyimpan matriks 5710×5710
penuh), sehingga hemat memori namun hasilnya sama dengan notebook.
"""
    )
