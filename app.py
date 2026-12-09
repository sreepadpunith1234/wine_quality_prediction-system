
import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Wine Quality Intelligence",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. PREMIUM DARK THEME
# ==========================================================

st.markdown("""
<style>

.stApp {
    background: #0b1020;
    color: #edf0f7;
}

[data-testid="stSidebar"] {
    background: #11182a;
    border-right: 1px solid #263149;
}

[data-testid="stHeader"] {
    background: rgba(11,16,32,0.9);
}

h1, h2, h3, h4 {
    color: #f7f3ff !important;
}

p, label {
    color: #d7deeb;
}

.hero-container {
    background: linear-gradient(
        120deg,
        #292044,
        #152c39
    );
    border: 1px solid #41405e;
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 20px;
}

.hero-subtitle {
    color: #c5ccdc;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #19233a,
        #121a2c
    );
    border: 1px solid #303b52;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #aeb9cf;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

div[data-testid="stTabs"] button {
    color: #d7deeb;
    font-weight: 600;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #303b52;
    border-radius: 10px;
}

hr {
    border-color: #303b52;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. PROJECT FILE PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "winequality-red.csv"
MODEL_PATH = BASE_DIR / "wine_model.pkl"


# ==========================================================
# 4. LOAD DATASET
# ==========================================================

@st.cache_data
def load_data(file_path):

    return pd.read_csv(
        file_path,
        sep=";"
    )


# ==========================================================
# 5. LOAD TRAINED MODEL
# ==========================================================

@st.cache_resource
def load_model(file_path):

    with open(file_path, "rb") as file:
        return pickle.load(file)


# ==========================================================
# 6. CHECK FILES
# ==========================================================

if not DATA_PATH.exists():

    st.error("Dataset file winequality-red.csv not found.")

    st.stop()


if not MODEL_PATH.exists():

    st.error("Model file wine_model.pkl not found.")

    st.stop()


try:

    df = load_data(str(DATA_PATH))

    model = load_model(str(MODEL_PATH))

except Exception as error:

    st.error(f"File loading error: {error}")

    st.stop()


if "quality" not in df.columns:

    st.error("Quality column is missing from the dataset.")

    st.stop()


features = df.drop(
    columns=["quality"]
).columns.tolist()


# Validate input features

if not all(
    pd.api.types.is_numeric_dtype(df[col])
    for col in features
):

    st.error("All input features must be numeric.")

    st.stop()


# ==========================================================
# 7. HELPER FUNCTIONS
# ==========================================================

def quality_category(score):

    score = int(round(float(score)))

    if score >= 7:

        return "Good Quality"

    elif score >= 5:

        return "Average Quality"

    else:

        return "Low Quality"


def get_model_estimator(loaded_model):

    if hasattr(
        loaded_model,
        "feature_importances_"
    ):

        return loaded_model

    if hasattr(loaded_model, "named_steps"):

        for step in reversed(
            list(loaded_model.named_steps.values())
        ):

            if hasattr(
                step,
                "feature_importances_"
            ):

                return step

    return None


def style_chart(ax):

    ax.set_facecolor("#151e31")

    ax.tick_params(
        colors="#d7deeb"
    )

    ax.xaxis.label.set_color("#d7deeb")

    ax.yaxis.label.set_color("#d7deeb")

    ax.title.set_color("#ffffff")

    for spine in ax.spines.values():

        spine.set_color("#35415a")


# ==========================================================
# 8. DASHBOARD HEADER
# ==========================================================

with st.container():

    st.markdown(
        '<div class="hero-container">',
        unsafe_allow_html=True
    )

    st.caption(
        "MACHINE LEARNING  |  RED WINE DATASET"
    )

    st.title("🍷 Wine Quality Intelligence")

    st.markdown(
        """
        <p class="hero-subtitle">
        Explore wine chemistry, understand your dataset
        and predict wine quality using a trained
        Random Forest machine learning model.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# ==========================================================
# 9. DATASET OVERVIEW
# ==========================================================

total_records = len(df)

total_features = len(features)

average_quality = df["quality"].mean()

quality_min = df["quality"].min()

quality_max = df["quality"].max()


st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Dataset Records",
        f"{total_records:,}"
    )

with col2:

    st.metric(
        "Chemical Features",
        total_features
    )

with col3:

    st.metric(
        "Average Quality",
        f"{average_quality:.2f}"
    )

with col4:

    st.metric(
        "Quality Range",
        f"{quality_min:g} – {quality_max:g}"
    )


st.divider()


# ==========================================================
# 10. SIDEBAR INPUTS
# ==========================================================

st.sidebar.title("🧪 Wine Characteristics")

st.sidebar.caption(
    "Enter chemical measurements to predict wine quality."
)

st.sidebar.divider()


with st.sidebar.form("wine_prediction_form"):

    input_data = {}

    for col in features:

        minimum = float(df[col].min())

        maximum = float(df[col].max())

        default = float(df[col].median())

        input_data[col] = st.number_input(

            label=col.replace(
                "_", " "
            ).title(),

            min_value=minimum,

            max_value=maximum,

            value=default,

            step=0.01,

            format="%.4f",

            help=(
                f"Dataset range: {minimum:.4f} "
                f"to {maximum:.4f}"
            )
        )


    predict_clicked = st.form_submit_button(

        "🍷 Predict Wine Quality",

        use_container_width=True,

        type="primary"

    )


# ==========================================================
# 11. SESSION STATE
# ==========================================================

if "prediction" not in st.session_state:

    st.session_state.prediction = None


if "input_values" not in st.session_state:

    st.session_state.input_values = None


# ==========================================================
# 12. MAKE PREDICTION
# ==========================================================

if predict_clicked:

    input_df = pd.DataFrame(
        [input_data],
        columns=features
    )

    try:

        prediction = model.predict(input_df)[0]

        st.session_state.prediction = float(prediction)

        st.session_state.input_values = input_data.copy()

    except Exception as error:

        st.session_state.prediction = None

        st.error(
            f"Prediction error: {error}"
        )


# ==========================================================
# 13. DASHBOARD TABS
# ==========================================================

prediction_tab, analysis_tab, statistics_tab, dataset_tab = st.tabs(

    [
        "🔮 Prediction",
        "📊 Data Analysis",
        "📈 Statistics",
        "🗂️ Dataset"
    ]

)


# ==========================================================
# 14. PREDICTION TAB
# ==========================================================

with prediction_tab:

    st.subheader("Wine Quality Prediction")

    st.caption(
        "Prediction generated using your saved Random Forest model."
    )

    if st.session_state.prediction is None:

        st.info(
            "Enter wine characteristics in the sidebar "
            "and click Predict Wine Quality."
        )

    else:

        prediction = st.session_state.prediction

        category = quality_category(prediction)

        left, right = st.columns([1.2, 1])

        with left:

            st.markdown("### Predicted Quality Score")

            st.metric(
                "Wine Quality",
                f"{prediction:.2f} / 10"
            )

            if category == "Good Quality":

                st.success(
                    f"🍷 {category}"
                )

            elif category == "Average Quality":

                st.info(
                    f"🍷 {category}"
                )

            else:

                st.warning(
                    f"🍷 {category}"
                )


        with right:

            st.markdown("### Prediction Details")

            st.metric(
                "Model Output",
                f"{prediction:.2f}"
            )

            st.write(
                f"**Category:** {category}"
            )

            st.write(
                "**Algorithm:** Random Forest"
            )

            st.caption(
                "This is a machine learning prediction, "
                "not a laboratory measurement."
            )


        st.divider()

        st.markdown("### Input Characteristics")

        input_result_df = pd.DataFrame(
            [st.session_state.input_values]
        )

        st.dataframe(
            input_result_df,
            use_container_width=True
        )


        # DOWNLOAD PREDICTION

        result_data = {

            **st.session_state.input_values,

            "predicted_quality": prediction,

            "predicted_category": category

        }

        result_csv = pd.DataFrame(
            [result_data]
        ).to_csv(
            index=False
        ).encode("utf-8")


        st.download_button(

            "⬇️ Download Prediction CSV",

            data=result_csv,

            file_name="wine_quality_prediction.csv",

            mime="text/csv"

        )


    st.divider()

    st.markdown("### Quality Classification")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.success("**7 and above**")

        st.caption("Good Quality")

    with col2:

        st.info("**5 to below 7**")

        st.caption("Average Quality")

    with col3:

        st.warning("**Below 5**")

        st.caption("Low Quality")


    st.caption(
        "These are presentation categories. "
        "The numerical model prediction is the primary result."
    )


# ==========================================================
# 15. DATA ANALYSIS TAB
# ==========================================================

with analysis_tab:

    st.subheader("Wine Data Analysis")


    # CORRELATION HEATMAP

    st.markdown("### Correlation Heatmap")

    correlation = df.corr(
        numeric_only=True
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    fig.patch.set_facecolor("#0b1020")

    sns.heatmap(

        correlation,

        cmap="vlag",

        center=0,

        annot=True,

        fmt=".2f",

        linewidths=0.4,

        linecolor="#263149",

        cbar_kws={
            "shrink": 0.8
        },

        ax=ax

    )

    ax.tick_params(
        colors="#d7deeb",
        labelsize=8
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(
        rotation=0
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


    st.divider()


    # QUALITY DISTRIBUTION

    st.markdown("### Wine Quality Distribution")

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    fig.patch.set_facecolor("#0b1020")

    sns.countplot(

        data=df,

        x="quality",

        hue="quality",

        palette="viridis",

        legend=False,

        ax=ax

    )

    style_chart(ax)

    ax.set_xlabel("Quality Score")

    ax.set_ylabel("Number of Wines")

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


    st.divider()


    # FEATURE BOXPLOT

    st.markdown("### Feature Comparison")

    selected_feature = st.selectbox(

        "Select a chemical feature",

        features,

        format_func=lambda value: value.replace(
            "_", " "
        ).title()

    )


    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    fig.patch.set_facecolor("#0b1020")

    sns.boxplot(

        data=df,

        x="quality",

        y=selected_feature,

        hue="quality",

        palette="Set2",

        legend=False,

        ax=ax

    )

    style_chart(ax)

    ax.set_xlabel("Wine Quality")

    ax.set_ylabel(
        selected_feature.replace(
            "_", " "
        ).title()
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


    st.divider()


    # RANDOM FOREST FEATURE IMPORTANCE

    st.markdown("### Random Forest Feature Importance")

    estimator = get_model_estimator(model)

    if estimator is not None:

        importances = getattr(
            estimator,
            "feature_importances_",
            None
        )

        if (

            importances is not None

            and len(importances) == len(features)

        ):

            importance_df = pd.DataFrame({

                "Feature": features,

                "Importance": importances

            }).sort_values(
                "Importance",
                ascending=True
            )


            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            fig.patch.set_facecolor("#0b1020")

            ax.barh(

                importance_df["Feature"].str.replace(
                    "_", " "
                ).str.title(),

                importance_df["Importance"]

            )

            style_chart(ax)

            ax.set_xlabel("Importance")

            ax.set_ylabel("")

            ax.set_title(
                "Random Forest Feature Importance"
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

            st.caption(
                "Feature importance describes how the fitted "
                "Random Forest uses features. It does not "
                "establish causation."
            )

        else:

            st.info(
                "Feature importance is unavailable "
                "or does not match the input features."
            )

    else:

        st.info(
            "The saved model does not expose feature importance."
        )


    st.divider()


    # PAIRPLOT

    st.markdown("### Pairplot Analysis")

    show_pairplot = st.checkbox(
        "Generate Pairplot"
    )

    if show_pairplot:

        pair_columns = st.multiselect(

            "Select up to 4 features",

            options=features,

            default=features[:min(4, len(features))]

        )

        if len(pair_columns) >= 2:

            sample_df = df[
                pair_columns + ["quality"]
            ].sample(

                min(200, len(df)),

                random_state=42

            )

            pair_grid = sns.pairplot(

                sample_df,

                hue="quality",

                palette="husl",

                diag_kind="hist",

                corner=True

            )

            pair_grid.fig.patch.set_facecolor(
                "#0b1020"
            )

            st.pyplot(
                pair_grid.fig,
                use_container_width=True
            )

            plt.close(pair_grid.fig)

        else:

            st.warning(
                "Please select at least two features."
            )


# ==========================================================
# 16. STATISTICS TAB
# ==========================================================

with statistics_tab:

    st.subheader("Quality-wise Statistics")

    summary = (

        df.groupby("quality")[features]

        .agg([
            "mean",
            "median",
            "min",
            "max",
            "std"
        ])

        .round(3)

    )

    st.dataframe(
        summary,
        use_container_width=True
    )


    st.divider()

    st.markdown("### Overall Feature Statistics")

    overall_statistics = df[
        features
    ].describe().T.round(3)

    st.dataframe(
        overall_statistics,
        use_container_width=True
    )


# ==========================================================
# 17. DATASET TAB
# ==========================================================

with dataset_tab:

    st.subheader("Wine Dataset")

    st.caption(
        f"Total dataset records: {total_records:,}"
    )

    st.dataframe(

        df.head(20),

        use_container_width=True

    )


    st.divider()


    # DOWNLOAD DATASET

    csv_download = df.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        "⬇️ Download Dataset CSV",

        data=csv_download,

        file_name="winequality_red_copy.csv",

        mime="text/csv"

    )


    st.divider()


    # DATA QUALITY CHECKS

    st.markdown("### Data Quality Checks")

    missing_values = int(
        df.isna().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Missing Values",
            missing_values
        )

    with col2:

        st.metric(
            "Duplicate Rows",
            duplicate_rows
        )


    if missing_values > 0:

        st.warning(
            "Missing values detected in the dataset."
        )

    else:

        st.success(
            "No missing values detected."
        )


    if duplicate_rows > 0:

        st.info(
            f"{duplicate_rows} duplicate rows detected."
        )

    else:

        st.success(
            "No duplicate rows detected."
        )


# ==========================================================
# 18. FOOTER
# ==========================================================

st.divider()

st.caption(
    "🍷 Wine Quality Intelligence | "
    "Built with Streamlit, Pandas, "
    "Seaborn, Matplotlib and Scikit-learn."
)
