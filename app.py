import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Inventory Monitoring Dashboard",
    layout="wide"
)

# =====================================================
# COLOR CONFIG
# =====================================================
BG_MAIN    = "#FFF1F5"
BG_SIDEBAR = "#FCE7F3"
CARD_BG    = "#FFFFFF"
PINK_MAIN  = "#EC4899"
PINK_SOFT  = "#F9A8D4"
GRAY_LINE  = "#E5E7EB"

RED_SOFT    = "#F8D7DA"
ORANGE_SOFT = "#FFF3CD"
GREEN_SOFT  = "#D4EDDA"

PERIODE = "Oktober 2025 – Januari 2026"

# =====================================================
# GLOBAL CSS
# =====================================================
st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {BG_MAIN};
        font-family: inherit;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {BG_SIDEBAR};
        padding: 1.2rem 1rem;
    }}

    section[data-testid="stSidebar"] h1 {{
        font-size: 30px;
        font-weight: 800;
        color: {PINK_MAIN};
        margin-bottom: 0.3rem;
    }}

    section[data-testid="stSidebar"] p {{
        font-size: 14px;
        font-weight: 500;
        color: #374151;
        margin-bottom: 0.8rem;
    }}

    button[kind="secondary"] {{
        width: 100%;
        background-color: #ffffff;
        border-radius: 8px;
        border: 2px solid #FBCFE8;
        height: 30px;
        padding-top: 7px;
        padding-right: 0;
        padding-bottom: 0;
        padding-left: 0;
        margin-bottom: 0.18rem;
        font-size: 20px;
        font-weight: 800;
        letter-spacing: 0.4px;
        line-height: 1.45;
        color: #111827;
        display: flex;
        align-items: flex-start;
        justify-content: center;
    }}

    button[kind="secondary"]:hover {{
        background-color: #FDF2F8;
        color: #831843;
        border-color: {PINK_MAIN};
    }}

    button[kind="secondary"]:focus {{
        background-color: {PINK_MAIN};
        color: #ffffff;
        border-color: {PINK_MAIN};
        box-shadow: none;
    }}

    .card {{
        background-color: {CARD_BG};
        padding: 1.2rem;
        border-radius: 18px;
        box-shadow: 0 8px 22px rgba(0,0,0,0.06);
        margin-bottom: 1.3rem;
    }}

    .card-kpi {{
        min-height: 150px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}

    .card h3 {{
        margin: 0;
        font-size: 16px;
        font-weight: 700;
        color: #9D174D;
    }}

    .card h2 {{
        margin-top: 6px;
        margin-bottom: 0;
        font-size: 28px;
        font-weight: 800;
        color: #111827;
    }}

    .card p {{
        margin: 0;
        font-size: 13px;
        font-weight: 500;
        color: #374151;
    }}

    div[data-testid="column"] > div {{
        padding-top: 0;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# =====================================================
# MATPLOTLIB GLOBAL STYLE
# =====================================================
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRAY_LINE,
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "grid.color": GRAY_LINE,
    "grid.linestyle": "--",
    "grid.alpha": 0.4
})

# =====================================================
# SESSION STATE
# =====================================================
if "page" not in st.session_state:
    st.session_state.page = "dashboard"

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    files = {
        "Oktober 2025": "Stock Gudang (Oktober 2025).xlsx",
        "November 2025": "Stock Gudang (November 2025).xlsx",
        "Desember 2025": "Stock Gudang (Desember 2025).xlsx",
        "Januari 2026": "Stock Gudang (Januari 2026).xlsx",
    }

    data = []
    for bulan, file in files.items():
        df = pd.read_excel(file)
        df.columns = (
            df.columns
            .str.lower()
            .str.strip()
            .str.replace(" ", "_")
        )
        df["stok_akhir_hitung"] = df["awal"] + df["masuk"] - df["keluar"]
        df["bulan"] = bulan
        data.append(df)

    return pd.concat(data, ignore_index=True)

df = load_data()

# =====================================================
# ORDER BULAN
# =====================================================
bulan_order = [
    "Oktober 2025",
    "November 2025",
    "Desember 2025",
    "Januari 2026"
]

df["bulan"] = pd.Categorical(
    df["bulan"],
    categories=bulan_order,
    ordered=True
)

# =====================================================
# FEATURE ENGINEERING
# =====================================================
df["kategori_produk"] = pd.qcut(
    df["keluar"],
    q=3,
    labels=["Slow Moving", "Medium", "Fast Moving"]
)

def status_stok(x):
    if x <= 0:
        return "Perlu Restock"
    elif x <= 50:
        return "Perlu Monitoring"
    return "Stok Terkendali"

df["status_stok"] = df["stok_akhir_hitung"].apply(status_stok)

# =====================================================
# TABLE COLORING
# =====================================================
def highlight_status(row):
    if row["status_stok"] == "Perlu Restock":
        return [f"background-color:{RED_SOFT}"] * len(row)
    elif row["status_stok"] == "Perlu Monitoring":
        return [f"background-color:{ORANGE_SOFT}"] * len(row)
    return [f"background-color:{GREEN_SOFT}"] * len(row)

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================
with st.sidebar:
    st.markdown("<h1>Inventory Overview</h1>", unsafe_allow_html=True)
    st.markdown(f"<p>{PERIODE}</p>", unsafe_allow_html=True)

    if st.button("Dashboard", use_container_width=True):
        st.session_state.page = "dashboard"

    if st.button("Stock Details", use_container_width=True):
        st.session_state.page = "detail"

    if st.button("Product Clustering", use_container_width=True):
        st.session_state.page = "cluster"

    if st.button("Stock Forecasting", use_container_width=True):
        st.session_state.page = "forecast"

# =====================================================
# PAGE ROUTING
# =====================================================
page = st.session_state.page

# =====================================================
# DASHBOARD UTAMA
# =====================================================
if page == "dashboard":

    st.title("Dashboard Monitoring Stok Gudang")
    st.caption(f"Periode Analisis: {PERIODE}")

    # =================================================
    # KPI UTAMA KONDISI BULAN TERBARU
    # =================================================
    bulan_terakhir = df["bulan"].max()
    df_terkini = df[df["bulan"] == bulan_terakhir]

    c1, c2, c3, c4, c5 = st.columns(5)

    kpi_data = [
        (
            "Total Produk",
            df["item_description"].nunique(),
            "Jumlah SKU aktif"
        ),
        (
            "Total Barang Keluar",
            int(df["keluar"].sum()),
            "Akumulasi data 4 bulan terakhir"
        ),
        (
            "Perlu Restock",
            df_terkini[
                df_terkini["status_stok"] == "Perlu Restock"
            ]["item_description"].nunique(),
            f"Kondisi bulan {bulan_terakhir}"
        ),
        (
            "Perlu Monitoring",
            df_terkini[
                df_terkini["status_stok"] == "Perlu Monitoring"
            ]["item_description"].nunique(),
            f"Kondisi bulan {bulan_terakhir}"
        ),
        (
            "Produk Fast Moving",
            (df["kategori_produk"] == "Fast Moving").sum(),
            "Berdasarkan data 4 bulan terakhir"
        ),
    ]

    for col, (judul, nilai, keterangan) in zip([c1, c2, c3, c4, c5], kpi_data):
        with col:
            st.markdown(
                f"""
                <div class="card card-kpi">
                    <div>
                        <h3>{judul}</h3>
                        <h2>{nilai}</h2>
                    </div>
                    <p>{keterangan}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    # =================================================
    # DONUT STATUS DAN KATEGORI PRODUK
    # =================================================
    colA, colB = st.columns(2)

    with colA:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Distribusi Status Stok Produk")

        order = [
            "Perlu Restock",
            "Perlu Monitoring",
            "Stok Terkendali"
        ]

        count = df["status_stok"].value_counts().reindex(order, fill_value=0)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie(
            count.values,
            startangle=90,
            colors=[RED_SOFT, ORANGE_SOFT, GREEN_SOFT],
            autopct="%1.1f%%",
            wedgeprops=dict(width=0.6)
        )

        ax.legend(
            labels=[
                "Perlu Restock",
                "Perlu Monitoring",
                "Stok Terkendali"
            ],
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            frameon=False
        )

        ax.axis("equal")
        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            f"Distribusi status stok produk berdasarkan akumulasi data "
            f"selama periode Oktober 2025 – Januari 2026."
        )

    with colB:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Distribusi Kategori Pergerakan Produk")

        kategori_order = ["Slow Moving", "Medium", "Fast Moving"]
        kategori_count = (
            df["kategori_produk"]
            .value_counts()
            .reindex(kategori_order, fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.barh(
            kategori_count.index,
            kategori_count.values,
            color=PINK_SOFT
        )

        ax.set_xlabel("Jumlah Produk", fontsize=9)
        ax.set_ylabel("Kategori Produk", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x")

        for i, v in enumerate(kategori_count.values):
            ax.text(v + 0.5, i, str(v), va="center", fontsize=8)

        st.pyplot(fig)
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # =================================================
    # PRODUK UTAMA DAN PERGERAKAN TERTINGGI
    # =================================================
    colL, colR = st.columns([1, 2.5])

    with colL:
        st.subheader("Daftar Produk Utama")

        produk_list = (
            df.groupby("item_description")["keluar"]
            .sum()
            .sort_values(ascending=False)
            .head(17)
            .reset_index()
        )

        st.dataframe(
            produk_list,
            use_container_width=True,
            hide_index=True
        )

    with colR:
        st.subheader("Produk dengan Pergerakan Tertinggi")

        top5 = (
            df.groupby("item_description")["keluar"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(top5.index, top5.values, color=PINK_MAIN)
        ax.invert_yaxis()
        ax.set_xlabel("Total Barang Keluar", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x")

        st.pyplot(fig)

    st.divider()

    # =================================================
    # PERBANDINGAN BULAN DAN ANALISIS TREN
    # =================================================
    colP, colT = st.columns(2)

    with colP:
        st.subheader("Perbandingan Total Barang Keluar per Bulan")

        keluar_bulan = df.groupby("bulan")["keluar"].sum()

        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.barh(keluar_bulan.index, keluar_bulan.values, color=PINK_SOFT)
        ax.set_xlabel("Total Barang Keluar", fontsize=9)
        ax.set_ylabel("Bulan", fontsize=9)
        ax.margins(y=0.15)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x")

        for i, v in enumerate(keluar_bulan.values):
            ax.text(v + 0.5, i, str(v), va="center", fontsize=8)

        st.pyplot(fig)

        st.caption(
            f"Nilai tertinggi terjadi pada bulan {keluar_bulan.idxmax()} "
            f"dan terendah pada bulan {keluar_bulan.idxmin()}."
        )

    with colT:
        st.subheader("Analisis Tren Barang Keluar")

        tren = df.groupby("bulan")["keluar"].sum()

        if tren.iloc[-1] > tren.iloc[0]:
            arah_tren = "meningkat"
        else:
            arah_tren = "menurun"

        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.plot(tren.index, tren.values, marker="o", label="Data Aktual", color=PINK_MAIN)
        ax.set_xlabel("Bulan", fontsize=9)
        ax.set_ylabel("Total Barang Keluar", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True)

        st.pyplot(fig)

        st.caption(
            f"Tren distribusi barang menunjukkan kecenderungan {arah_tren} "
            f"selama periode analisis."
        )

# =====================================================
# DETAIL STOK
# =====================================================
elif page == "detail":

    st.title("Detail Stok Produk")

    st.markdown(
        """
        **Keterangan Status Stok:**  
        🔴 **Perlu Restock**  
        🟠 **Perlu Monitoring**  
        🟢 **Stok Terkendali**  
        """
    )

    bulan_list = [
        "Oktober 2025",
        "November 2025",
        "Desember 2025",
        "Januari 2026"
    ]

    tabs = st.tabs(bulan_list)

    for tab, bulan in zip(tabs, bulan_list):
        with tab:
            st.subheader(f"Stok Bulan {bulan}")

            df_bulan = df[df["bulan"] == bulan]

            st.dataframe(
                df_bulan.style.apply(highlight_status, axis=1),
                use_container_width=True
            )

# =====================================================
# CLUSTERING PRODUK
# =====================================================
elif page == "cluster":

    st.title("Clustering Pergerakan Produk")

    # =================================================
    # AGREGASI DATA PER PRODUK
    # =================================================
    cluster_df = (
        df.groupby("item_description")
        .agg(
            total_keluar=("keluar", "sum"),
            rata_stok_akhir=("stok_akhir_hitung", "mean"),
        )
        .reset_index()
    )

    # =================================================
    # SCALING DATA
    # =================================================
    X = cluster_df[["total_keluar", "rata_stok_akhir"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # =================================================
    # K-MEANS CLUSTERING
    # =================================================
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_df["cluster"] = kmeans.fit_predict(X_scaled)

    centroids = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=["total_keluar", "rata_stok_akhir"]
    )

    urutan_cluster = centroids["total_keluar"].sort_values().index

    mapping_cluster = {
        urutan_cluster[0]: "Pergerakan Rendah",
        urutan_cluster[1]: "Pergerakan Sedang",
        urutan_cluster[2]: "Pergerakan Tinggi",
    }

    cluster_df["kategori_cluster"] = cluster_df["cluster"].map(mapping_cluster)

    # =================================================
    # VISUALISASI & TABEL RINGKAS (BERSEBELAHAN)
    # =================================================
    colKiri, colKanan = st.columns([1.3, 1])

    with colKiri:
        st.subheader("Visualisasi Cluster Produk")

        fig, ax = plt.subplots(figsize=(6, 4))

        warna = {
            "Pergerakan Rendah": "#FBCFE8",
            "Pergerakan Sedang": "#F472B6",
            "Pergerakan Tinggi": "#BE185D"
        }

        for kategori, color in warna.items():
            subset = cluster_df[cluster_df["kategori_cluster"] == kategori]
            ax.scatter(
                subset["total_keluar"],
                subset["rata_stok_akhir"],
                color=color,
                s=30,
                alpha=0.8,
                label=kategori
            )

        ax.set_xlabel("Total Barang Keluar", fontsize=9)
        ax.set_ylabel("Rata-rata Stok Akhir", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(fontsize=8)
        ax.grid(True)

        st.pyplot(fig)

    with colKanan:
        st.subheader("Ringkasan Hasil Clustering")

        st.dataframe(
            cluster_df[
                [
                    "item_description",
                    "kategori_cluster",
                    "total_keluar",
                    "rata_stok_akhir"
                ]
            ]
            .sort_values("kategori_cluster"),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Produk dikelompokkan ke dalam kategori pergerakan rendah, sedang, "
        "dan tinggi berdasarkan data historis."
    )

# =====================================================
# FORECAST PRODUK
# =====================================================
elif page == "forecast":

    st.title("Forecast Kebutuhan Stok Gudang")
    st.caption(f"{PERIODE}")

    st.divider()

    colL, colR = st.columns(2)

    # =================================================
    # KIRI: FORECAST PRODUK TERLARIS
    # =================================================
    with colL:
        st.subheader("Forecast Produk Terlaris")

        produk_terlaris = (
            df.groupby("item_description")["keluar"]
            .sum()
            .idxmax()
        )

        tren_produk = (
            df[df["item_description"] == produk_terlaris]
            .groupby("bulan")["keluar"]
            .sum()
        )

        X = np.arange(len(tren_produk)).reshape(-1, 1)
        y = tren_produk.values

        model_produk = LinearRegression()
        model_produk.fit(X, y)

        forecast_produk = model_produk.predict(
            [[len(tren_produk)]]
        )[0]

        # ===============================
        # Estimasi range forecast (AMAN SIDANG)
        # ===============================
        residuals = y - model_produk.predict(X)
        std_error = residuals.std()

        lower_bound = forecast_produk - std_error
        upper_bound = forecast_produk + std_error

        fig, ax = plt.subplots(figsize=(5, 3))

        ax.plot(
            tren_produk.index,
            y,
            marker="o",
            label="Data Aktual",
            color=PINK_MAIN
        )

        ax.scatter(
            "Periode Berikutnya",
            forecast_produk,
            color="#DC3545",
            label="Forecast",
            zorder=5
        )

        ax.set_ylabel("Jumlah Barang Keluar", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=8)
        ax.grid(True)

        st.pyplot(fig)

        st.info(
    f"Produk **{produk_terlaris}** diperkirakan membutuhkan "
    f"sekitar **{int(forecast_produk)} unit** pada periode berikutnya "
    f"(rentang estimasi {int(lower_bound)} – {int(upper_bound)} unit)."
)


    # =================================================
    # KANAN: FORECAST TOTAL GUDANG
    # =================================================
    with colR:
        st.subheader("Forecast Total Kebutuhan Gudang")

        tren_total = df.groupby("bulan")["keluar"].sum()

        X_total = np.arange(len(tren_total)).reshape(-1, 1)
        y_total = tren_total.values

        model_total = LinearRegression()
        model_total.fit(X_total, y_total)

        forecast_total = model_total.predict(
            [[len(tren_total)]]
        )[0]


        # ===============================
        # Estimasi range forecast total
        # ===============================
        residuals_total = y_total - model_total.predict(X_total)
        std_error_total = residuals_total.std()

        lower_total = forecast_total - std_error_total
        upper_total = forecast_total + std_error_total

        fig, ax = plt.subplots(figsize=(5, 3))

        ax.plot(
            tren_total.index,
            y_total,
            marker="o",
            label="Data Aktual",
            color=PINK_SOFT
        )

        ax.scatter(
            "Periode Berikutnya",
            forecast_total,
            color="#DC3545",
            label="Forecast",
            zorder=5
        )

        ax.set_ylabel("Total Barang Keluar", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=8)
        ax.grid(True)

        st.pyplot(fig)

        st.success(
    f"Total kebutuhan gudang diperkirakan sekitar "
    f"**{int(forecast_total)} unit** pada periode berikutnya "
    f"(rentang estimasi {int(lower_total)} – {int(upper_total)} unit)."
)
    # =================================================
    # EVALUASI MODEL (FULL WIDTH, GA MASUK KOLOM)
    # =================================================
    st.divider()
    st.subheader("Evaluasi Model Forecast")

    # Prediksi ke data historis
    y_pred_total = model_total.predict(X_total)

    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mae = mean_absolute_error(y_total, y_pred_total)
    rmse = np.sqrt(mean_squared_error(y_total, y_pred_total))
    mape = np.mean(np.abs((y_total - y_pred_total) / np.where(y_total==0, 1, y_total))) * 100

    # Tampilkan dalam bentuk KPI biar rapi
    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{mae:.2f}")
    c2.metric("RMSE", f"{rmse:.2f}")
    c3.metric("MAPE", f"{mape:.2f}%")

    st.caption("Semakin kecil nilai error, semakin baik performa model dalam memprediksi data.")

# =====================================================
# FALLBACK (AMAN)
# =====================================================
else:
    st.warning("Halaman tidak ditemukan.")