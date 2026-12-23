import os
import joblib
import pandas as pd
import sklearn
import streamlit as st

from utils_cluster import prepare_raw, make_features

st.set_page_config(page_title="Segmentasi Produk Sephora", page_icon="💄", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_artifact():
    return joblib.load(os.path.join(BASE, "sephora_cluster_model.joblib"))


@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "produk_berklaster.csv"))


art = load_artifact()
data = load_data()
if art.get("sklearn_version") and art["sklearn_version"] != sklearn.__version__:
    st.warning(f"Model dilatih dengan scikit-learn {art['sklearn_version']}, sedangkan aplikasi memakai {sklearn.__version__}. "
               "Jika terjadi error, instal versi yang sama: pip install -r requirements.txt")
names = art["cluster_names"]
profile = art["profile"]


def predict(df_raw):
    d = prepare_raw(df_raw)
    X = make_features(d, art["spec"])
    Xs = art["scaler"].transform(X)
    labels = art["predictor"].predict(Xs)
    proba = art["predictor"].predict_proba(Xs) if hasattr(art["predictor"], "predict_proba") else None
    return labels, proba


# ------------------------------------------------------------------ MENU
MENU = ["🏠 Beranda", "📊 Eksplorasi Data", "🧪 Evaluasi Model",
        "🔮 Prediksi Klaster", "📁 Prediksi Batch (CSV)", "🧩 Profil Klaster"]
st.sidebar.title("💄 Sephora Clustering")
menu = st.sidebar.radio("Pilih menu", MENU)
st.sidebar.caption(f"Model terbaik: **{art['best_method']}** · {art['n_clusters']} klaster")

# ------------------------------------------------------------------ BERANDA
if menu == MENU[0]:
    st.title("Segmentasi Produk Sephora dengan Clustering")
    st.write("Aplikasi ini mengelompokkan produk Sephora berdasarkan harga, rating, popularitas, "
             "jumlah bahan, dan atribut produk, mengikuti tahapan **KDD** "
             "(Selection → Preprocessing → Transformation → Data Mining → Evaluation).")
    m = art["metrics"].set_index("Metode").loc[art["best_method"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah produk", f"{len(data):,}")
    c2.metric("Model terbaik", art["best_method"])
    c3.metric("Silhouette", f"{m['Silhouette']:.3f}")
    c4.metric("Davies-Bouldin", f"{m['Davies_Bouldin']:.3f}")
    st.subheader("Ukuran tiap klaster")
    sizes = data["cluster_name"].value_counts().rename("jumlah produk")
    st.bar_chart(sizes)
    st.info("Gunakan menu di sebelah kiri untuk menjelajah data, melihat evaluasi model, "
            "atau memprediksi klaster produk baru.")

# ------------------------------------------------------------------ EKSPLORASI
elif menu == MENU[1]:
    st.title("📊 Eksplorasi Data")
    f1, f2 = st.columns(2)
    cats = sorted(data["primary_category"].dropna().unique())
    pick_cat = f1.multiselect("Filter kategori", cats, default=cats)
    pick_cl = f2.multiselect("Filter klaster", sorted(data["cluster_name"].unique()),
                             default=sorted(data["cluster_name"].unique()))
    view = data[data["primary_category"].isin(pick_cat) & data["cluster_name"].isin(pick_cl)]
    st.caption(f"{len(view):,} produk ditampilkan")
    st.subheader("Sebaran produk (PCA 2 komponen)")
    st.scatter_chart(view, x="PC1", y="PC2", color="cluster_name", height=450)
    t1, t2 = st.tabs(["Distribusi kategori", "Tabel data"])
    with t1:
        st.bar_chart(view["primary_category"].value_counts())
    with t2:
        st.dataframe(view.drop(columns=["PC1", "PC2"]))

# ------------------------------------------------------------------ EVALUASI
elif menu == MENU[2]:
    st.title("🧪 Evaluasi & Perbandingan Model")
    st.write("Silhouette & Calinski-Harabasz: semakin **tinggi** semakin baik. "
             "Davies-Bouldin: semakin **rendah** semakin baik.")
    st.dataframe(art["metrics"].round(4))
    if art.get("k_selected"):
        st.write("Jumlah klaster (k) terpilih per metode:", art["k_selected"])
    st.success(f"Model terpilih: **{art['best_method']}** dengan {art['n_clusters']} klaster "
               f"(peringkat komposit terbaik).")
    metric = st.selectbox("Bandingkan berdasarkan metrik",
                          ["Silhouette", "Davies_Bouldin", "Calinski_Harabasz"])
    st.bar_chart(art["metrics"].set_index("Metode")[metric])
    if art.get("k_table") is not None:
        st.subheader("Silhouette per jumlah klaster (k)")
        st.line_chart(art["k_table"])

# ------------------------------------------------------------------ PREDIKSI MANUAL
elif menu == MENU[3]:
    st.title("🔮 Prediksi Klaster Produk")
    cats = sorted(data["primary_category"].dropna().unique())
    with st.form("form_produk"):
        a, b, c = st.columns(3)
        category = a.selectbox("Kategori utama", cats)
        price = b.number_input("Harga (USD)", 1.0, 2000.0, 35.0, step=1.0)
        rating = c.slider("Rating rata-rata", 1.0, 5.0, 4.2, 0.1)
        d1, d2, d3 = st.columns(3)
        reviews = d1.number_input("Jumlah review", 0, 30000, 300)
        loves = d2.number_input("Loves count", 0, 2_000_000, 20000, step=500)
        child = d3.number_input("Jumlah varian (child_count)", 0, 200, 1)
        e1, e2, e3 = st.columns(3)
        n_ing = e1.number_input("Jumlah bahan", 0, 300, 25)
        n_hl = e2.number_input("Jumlah highlight", 0, 30, 4)
        disc = e3.number_input("Diskon (%)", 0.0, 100.0, 0.0)
        st.write("Atribut produk")
        k = st.columns(5)
        flags = {
            "limited_edition": k[0].checkbox("Limited edition"),
            "new": k[1].checkbox("Produk baru"),
            "online_only": k[2].checkbox("Online only"),
            "out_of_stock": k[3].checkbox("Stok habis"),
            "sephora_exclusive": k[4].checkbox("Sephora exclusive"),
        }
        submit = st.form_submit_button("Prediksi")
    if submit:
        row = pd.DataFrame([{
            "primary_category": category, "price_usd": price, "rating": rating,
            "reviews": reviews, "loves_count": loves, "child_count": child,
            "n_ingredients": n_ing, "n_highlights": n_hl, "discount_pct": disc,
            **{k_: int(v) for k_, v in flags.items()},
        }])
        lab, proba = predict(row)
        lab = int(lab[0])
        st.success(f"Produk ini masuk ke **{names[lab]}**")
        if proba is not None:
            cls = list(art["predictor"].classes_)
            st.write("Probabilitas keanggotaan klaster")
            st.bar_chart(pd.Series(proba[0], index=[names[c] for c in cls]))
        comp = pd.DataFrame({
            "Input Anda": row[["price_usd", "rating", "reviews", "loves_count", "child_count",
                               "n_ingredients", "n_highlights"]].iloc[0],
            "Median klaster": profile.loc[lab, ["price_usd", "rating", "reviews", "loves_count",
                                                "child_count", "n_ingredients", "n_highlights"]],
        })
        st.write("Perbandingan dengan median klaster")
        st.dataframe(comp)

# ------------------------------------------------------------------ PREDIKSI BATCH
elif menu == MENU[4]:
    st.title("📁 Prediksi Batch (CSV)")
    st.write("Unggah CSV dengan format kolom seperti `product_info.csv` Sephora. Kolom minimal: "
             "`primary_category`, `price_usd`. Kolom lain yang tidak ada akan diisi nilai default.")
    up = st.file_uploader("Pilih file CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing = [c for c in ["primary_category", "price_usd"] if c not in raw.columns]
        if missing:
            st.error(f"Kolom wajib tidak ditemukan: {missing}")
        else:
            lab, _ = predict(raw)
            out = raw.copy()
            out["cluster"] = lab
            out["cluster_name"] = [names[int(i)] for i in lab]
            st.dataframe(out)
            st.bar_chart(out["cluster_name"].value_counts())
            st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                               "hasil_klaster.csv", "text/csv")

# ------------------------------------------------------------------ PROFIL KLASTER
else:
    st.title("🧩 Profil Klaster")
    show = profile.copy()
    show.index = [names[i] for i in show.index]
    st.dataframe(show.round(2))
    pick = st.selectbox("Pilih klaster untuk detail", list(names.values()))
    cid = [k for k, v in names.items() if v == pick][0]
    sub = data[data["cluster"] == cid]
    c1, c2 = st.columns(2)
    c1.metric("Jumlah produk", f"{len(sub):,}")
    c2.metric("Median harga (USD)", f"{sub['price_usd'].median():.1f}")
    st.write("Komposisi kategori")
    st.bar_chart(sub["primary_category"].value_counts())
    st.write("10 produk terpopuler (loves count)")
    st.dataframe(sub.sort_values("loves_count", ascending=False)
                 [["product_name", "brand_name", "primary_category", "price_usd", "rating", "loves_count"]]
                 .head(10))
