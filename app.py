import glob
import os
import warnings
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Konfigurasi aplikasi dan dataset
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Harga Mobil Bekas",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_HANDLE = "taeefnajib/used-car-price-prediction-dataset"
DATASET_URL = "https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset"
FEATURE_COLUMNS = [
    "brand",
    "model_year",
    "milage",
    "fuel_type",
    "transmission",
    "accident",
    "clean_title",
]
NUMERIC_FEATURES = ["model_year", "milage"]
CATEGORICAL_FEATURES = [
    "brand",
    "fuel_type",
    "transmission",
    "accident",
    "clean_title",
]
TARGET_COLUMN = "price"
UNKNOWN_LABEL = "Tidak diketahui"

# Tampilan sederhana agar dashboard lebih rapi.
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem;}
      div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        padding: 14px 16px;
        border-radius: 12px;
      }
      .small-note {font-size: 0.88rem; opacity: 0.78;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Fungsi pengambilan dan pembersihan dataset
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_kaggle_dataset():
    """Unduh dataset publik dari KaggleHub dan baca CSV di dalamnya."""
    dataset_dir = kagglehub.dataset_download(DATASET_HANDLE)
    csv_files = glob.glob(os.path.join(dataset_dir, "**", "*.csv"), recursive=True)

    if not csv_files:
        raise FileNotFoundError(
            "Tidak ditemukan file CSV di dalam dataset Kaggle yang diunduh."
        )

    preferred_files = [
        path
        for path in csv_files
        if "used" in Path(path).name.lower() or "car" in Path(path).name.lower()
    ]
    csv_path = sorted(preferred_files or csv_files)[0]
    data = pd.read_csv(csv_path)
    return data, Path(csv_path).name


def clean_dataset(data):
    """Membersihkan kolom target dan fitur numerik mengikuti notebook."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "Kolom yang dibutuhkan tidak ditemukan: " + ", ".join(missing_columns)
        )

    cleaned = data.copy()
    cleaned["price"] = pd.to_numeric(
        cleaned["price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    cleaned["milage"] = pd.to_numeric(
        cleaned["milage"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    cleaned["model_year"] = pd.to_numeric(cleaned["model_year"], errors="coerce")

    # Pastikan kolom kategorikal konsisten sebagai object dan missing value tetap NaN.
    for column in CATEGORICAL_FEATURES:
        cleaned[column] = cleaned[column].astype("object")
        cleaned.loc[pd.isna(cleaned[column]), column] = np.nan

    initial_rows = len(cleaned)
    cleaned = cleaned.dropna(subset=["price", "model_year"]).copy()
    cleaned = cleaned[cleaned["price"] > 0].copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    removed_rows = initial_rows - len(cleaned)

    if cleaned.empty:
        raise ValueError("Dataset tidak memiliki baris valid setelah data cleaning.")

    return cleaned, removed_rows


def create_preprocessor():
    """Buat preprocessing pipeline baru untuk setiap algoritma."""
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


# -----------------------------------------------------------------------------
# Training dan evaluasi model. Cache mencegah model dilatih ulang setiap klik.
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_and_evaluate_models():
    raw_data, csv_filename = load_kaggle_dataset()
    cleaned_data, removed_rows = clean_dataset(raw_data)

    X = cleaned_data[FEATURE_COLUMNS].copy()
    y = cleaned_data[TARGET_COLUMN].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    estimators = {
        "Dummy Regressor": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    }

    trained_models = {}
    predictions = {}
    metric_rows = []

    for model_name, estimator in estimators.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        trained_models[model_name] = pipeline
        predictions[model_name] = y_pred
        metric_rows.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "R²": r2_score(y_test, y_pred),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("MAE").reset_index(drop=True)
    best_model_name = metrics.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    # Feature importance ditampilkan dari Random Forest, sesuai notebook.
    rf_pipeline = trained_models["Random Forest"]
    rf_preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_estimator = rf_pipeline.named_steps["model"]
    feature_names = rf_preprocessor.get_feature_names_out()
    importances = pd.DataFrame(
        {
            "Fitur": feature_names,
            "Importance": rf_estimator.feature_importances_,
        }
    ).sort_values("Importance", ascending=False).head(15)

    comparison = pd.DataFrame(
        {
            "Harga aktual": y_test.to_numpy(),
            "Harga prediksi": best_predictions,
        }
    )

    return {
        "raw_data": raw_data,
        "data": cleaned_data,
        "csv_filename": csv_filename,
        "removed_rows": removed_rows,
        "trained_models": trained_models,
        "metrics": metrics,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "feature_importance": importances,
        "comparison": comparison,
        "y_test": y_test,
    }


def category_options(series):
    values = sorted(series.dropna().astype(str).unique().tolist())
    return [UNKNOWN_LABEL] + values


def selected_category(value):
    return np.nan if value == UNKNOWN_LABEL else value


def money(value):
    return f"${value:,.2f}"


# -----------------------------------------------------------------------------
# Header dan sidebar
# -----------------------------------------------------------------------------
st.title("🚗 Prediksi Harga Mobil Bekas")
st.write(
    "Aplikasi Machine Learning untuk memperkirakan harga mobil bekas "
    "berdasarkan karakteristik kendaraan."
)
st.caption("Sumber dataset: Kaggle – Used Car Price Prediction Dataset")

with st.sidebar:
    st.header("Tentang aplikasi")
    st.markdown(
        f"[Buka dataset di Kaggle]({DATASET_URL})"
    )
    st.caption("Dataset diunduh otomatis menggunakan KaggleHub. CSV tidak perlu di-upload.")
    if st.button("Muat ulang dataset dan model", use_container_width=True):
        load_kaggle_dataset.clear()
        train_and_evaluate_models.clear()
        st.rerun()


# -----------------------------------------------------------------------------
# Memuat dataset dan melatih model pada penggunaan pertama
# -----------------------------------------------------------------------------
try:
    with st.spinner("Mengambil dataset dari Kaggle dan menyiapkan model pertama kali..."):
        artifacts = train_and_evaluate_models()
except Exception as error:
    st.error("Aplikasi belum berhasil menyiapkan dataset atau model.")
    st.markdown(
        "Pastikan internet aktif. Dataset bersumber dari Kaggle dan diunduh "
        "otomatis oleh aplikasi. Jika Kaggle meminta autentikasi atau persetujuan "
        "akses, lakukan login Kaggle pada komputer yang menjalankan aplikasi, "
        "kemudian jalankan ulang aplikasi."
    )
    with st.expander("Detail error"):
        st.code(str(error))
    st.stop()

raw_df = artifacts["raw_data"]
df = artifacts["data"]
metrics_df = artifacts["metrics"]
best_model = artifacts["best_model"]
best_model_name = artifacts["best_model_name"]

# Ringkasan singkat di bagian atas aplikasi.
metric_columns = st.columns(4)
metric_columns[0].metric("Data setelah dibersihkan", f"{len(df):,}")
metric_columns[1].metric("Jumlah fitur", len(FEATURE_COLUMNS))
metric_columns[2].metric("Model terbaik (MAE)", best_model_name)
metric_columns[3].metric("Median harga", money(df["price"].median()))
st.caption(
    f"File Kaggle: {artifacts['csv_filename']} · "
    f"Baris awal: {len(raw_df):,} · Baris dihapus saat cleaning: {artifacts['removed_rows']:,}"
)

# -----------------------------------------------------------------------------
# Halaman utama dalam tab
# -----------------------------------------------------------------------------
tab_predict, tab_dashboard, tab_evaluation, tab_about = st.tabs(
    ["🔮 Prediksi harga", "📊 Dashboard data", "🧪 Evaluasi model", "ℹ️ Tentang"]
)

with tab_predict:
    st.subheader("Masukkan karakteristik mobil")
    st.write("Pilih informasi kendaraan, lalu tekan tombol prediksi.")

    year_min = int(df["model_year"].min())
    year_max = int(df["model_year"].max())
    if year_min == year_max:
        year_max = year_min + 1
    default_year = int(df["model_year"].median())
    default_year = min(max(default_year, year_min), year_max)

    milage_values = df["milage"].dropna()
    default_milage = int(milage_values.median()) if not milage_values.empty else 0
    max_milage = int(milage_values.max()) if not milage_values.empty else 500_000
    max_milage = max(max_milage, default_milage, 1)

    with st.form("car_prediction_form"):
        left, right = st.columns(2)
        with left:
            brand_value = st.selectbox(
                "Merek mobil (brand)", category_options(df["brand"]), index=1
                if df["brand"].notna().any() else 0,
            )
            model_year_value = st.slider(
                "Tahun mobil (model_year)",
                min_value=year_min,
                max_value=year_max,
                value=default_year,
            )
            milage_value = st.number_input(
                "Jarak tempuh (mil)",
                min_value=0,
                max_value=max_milage * 2,
                value=min(default_milage, max_milage * 2),
                step=1_000,
            )
            fuel_value = st.selectbox(
                "Jenis bahan bakar (fuel_type)", category_options(df["fuel_type"])
            )
        with right:
            transmission_value = st.selectbox(
                "Transmisi (transmission)", category_options(df["transmission"])
            )
            accident_value = st.selectbox(
                "Riwayat kecelakaan (accident)", category_options(df["accident"])
            )
            clean_title_value = st.selectbox(
                "Status clean title", category_options(df["clean_title"])
            )

        submitted = st.form_submit_button(
            "Prediksi harga mobil", type="primary", use_container_width=True
        )

    if submitted:
        car_input = pd.DataFrame(
            [
                {
                    "brand": selected_category(brand_value),
                    "model_year": model_year_value,
                    "milage": milage_value,
                    "fuel_type": selected_category(fuel_value),
                    "transmission": selected_category(transmission_value),
                    "accident": selected_category(accident_value),
                    "clean_title": selected_category(clean_title_value),
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        estimated_price = float(best_model.predict(car_input)[0])
        st.divider()
        st.success("Prediksi berhasil dibuat.")
        result_col, model_col = st.columns([2, 1])
        result_col.metric("Estimasi harga mobil", money(estimated_price))
        model_col.metric("Model yang digunakan", best_model_name)
        st.info(
            "Angka di atas adalah estimasi model berdasarkan pola dataset, bukan "
            "harga penawaran resmi atau penilaian profesional. Harga pada dataset "
            "ditampilkan dalam USD."
        )
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(car_input, use_container_width=True)

with tab_dashboard:
    st.subheader("Gambaran umum dataset")
    st.write(
        "Dataset berisi informasi mobil bekas seperti merek, tahun, jarak tempuh, "
        "bahan bakar, transmisi, riwayat kecelakaan, dan harga."
    )

    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown("**Distribusi harga mobil**")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df["price"], bins=40, edgecolor="black", alpha=0.75)
        ax.set_xlabel("Harga (USD)")
        ax.set_ylabel("Jumlah mobil")
        ax.set_title("Distribusi Harga")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart2:
        st.markdown("**10 merek dengan data terbanyak**")
        top_brands = df["brand"].fillna("Tidak diketahui").value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top_brands.index[::-1], top_brands.values[::-1])
        ax.set_xlabel("Jumlah data")
        ax.set_ylabel("Merek")
        ax.set_title("10 Merek Teratas")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("**Hubungan jarak tempuh dan harga**")
    plot_data = df.dropna(subset=["milage"]).sample(
        n=min(1500, df["milage"].notna().sum()), random_state=42
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(plot_data["milage"], plot_data["price"], alpha=0.55)
    ax.set_xlabel("Jarak tempuh (mil)")
    ax.set_ylabel("Harga (USD)")
    ax.set_title("Jarak Tempuh vs Harga")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("**Contoh data setelah dibersihkan**")
    st.dataframe(df.head(20), use_container_width=True)
    st.download_button(
        "Unduh data hasil cleaning (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="used_cars_cleaned.csv",
        mime="text/csv",
    )

with tab_evaluation:
    st.subheader("Perbandingan performa algoritma")
    st.caption("Data dibagi menjadi 80% training dan 20% testing dengan random_state=42.")
    st.dataframe(
        metrics_df.style.format({"MAE": "${:,.2f}", "RMSE": "${:,.2f}", "R²": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.success(f"Model dengan MAE terendah: {best_model_name}")

    eval_left, eval_right = st.columns(2)
    with eval_left:
        st.markdown("**Perbandingan MAE (lebih kecil lebih baik)**")
        fig, ax = plt.subplots(figsize=(7, 4))
        ordered = metrics_df.sort_values("MAE", ascending=True)
        ax.barh(ordered["Model"][::-1], ordered["MAE"][::-1])
        ax.set_xlabel("MAE (USD)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with eval_right:
        st.markdown("**15 fitur terpenting pada Random Forest**")
        importance = artifacts["feature_importance"].sort_values(
            "Importance", ascending=True
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(importance["Fitur"], importance["Importance"])
        ax.set_xlabel("Feature importance")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("**Harga aktual vs harga prediksi (model terbaik)**")
    comparison = artifacts["comparison"].copy()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(comparison["Harga aktual"], comparison["Harga prediksi"], alpha=0.55)
    lower = min(comparison.min())
    upper = max(comparison.max())
    ax.plot([lower, upper], [lower, upper], linestyle="--")
    ax.set_xlabel("Harga aktual (USD)")
    ax.set_ylabel("Harga prediksi (USD)")
    ax.set_title(f"Aktual vs Prediksi – {best_model_name}")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.download_button(
        "Unduh tabel evaluasi (CSV)",
        data=metrics_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_evaluasi_model.csv",
        mime="text/csv",
    )

with tab_about:
    st.subheader("Tentang proyek")
    st.markdown(
        """
        **Tujuan:** membangun aplikasi regresi untuk memperkirakan harga mobil bekas.

        **Sumber data:** dataset publik *Used Car Price Prediction Dataset* di Kaggle.

        **Target prediksi:** `price`.

        **Fitur yang digunakan:** `brand`, `model_year`, `milage`, `fuel_type`,
        `transmission`, `accident`, dan `clean_title`.

        **Algoritma yang dibandingkan:**
        - Dummy Regressor sebagai baseline.
        - Linear Regression sebagai model regresi linear.
        - Random Forest Regressor untuk mempelajari pola non-linear.

        **Preprocessing:** nilai numerik yang kosong diisi median, nilai kategorikal
        diisi modus, lalu fitur kategorikal diubah menggunakan One-Hot Encoding.

        **Evaluasi:** MAE, RMSE, dan R² pada data testing.
        """
    )
    st.warning(
        "Feature importance hanya menunjukkan kontribusi relatif fitur di dalam "
        "model Random Forest; bukan bukti hubungan sebab-akibat. Hasil prediksi "
        "juga bergantung pada kualitas dan cakupan data Kaggle."
    )
    st.markdown(f"**Link dataset:** {DATASET_URL}")

st.divider()
st.caption(
    "Proyek pembelajaran Machine Learning · Used Car Price Prediction · "
    "Dataset diunduh otomatis dari Kaggle melalui KaggleHub."
)
