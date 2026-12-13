from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
RAW_DATA_PATH = BASE_DIR / "pcos_dataset.csv"
FACTORS_PATH = BASE_DIR / "Factor_Effecton Pmos.csv"
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="Understand PMOS : Poly metabolic ovarian syndrome",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-aware custom styling for both light and dark Streamlit themes
st.markdown(
    """
    <style>
    .main-header-box {
        background-color: var(--st-secondary-background-color, var(--secondary-background-color, rgba(128, 128, 128, 0.12)));
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-left: 6px solid #3182ce;
        padding: 1.25rem 1.5rem;
        border-radius: 0.6rem;
        margin-bottom: 1.5rem;
        color: var(--st-text-color, var(--text-color, inherit));
    }
    .main-header-title {
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: var(--st-text-color, var(--text-color, inherit)) !important;
        margin: 0 !important;
    }
    .main-header-sub {
        font-size: 1rem;
        color: var(--st-text-color, var(--text-color, inherit));
        opacity: 0.88;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .info-card {
        background-color: var(--st-secondary-background-color, var(--secondary-background-color, rgba(128, 128, 128, 0.10)));
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 0.6rem;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        color: var(--st-text-color, var(--text-color, inherit));
    }
    .info-card p, .info-card strong {
        color: var(--st-text-color, var(--text-color, inherit));
    }
    .disclaimer-box {
        background-color: rgba(221, 107, 32, 0.15);
        border: 1px solid rgba(246, 173, 85, 0.6);
        border-left: 6px solid #dd6b20;
        border-radius: 0.5rem;
        padding: 1rem 1.2rem;
        color: var(--st-text-color, var(--text-color, inherit));
        margin: 1rem 0;
    }
    .disclaimer-box strong {
        color: var(--st-text-color, var(--text-color, inherit));
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load dataset with target column"""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(RAW_DATA_PATH)
    if "PCOS_Diagnosis" in df.columns:
        df = df.rename(columns={"PCOS_Diagnosis": "PMOS_Diagnosis"})
    return df


@st.cache_data
def load_factor_effects() -> pd.DataFrame:
    """Load clinical factor effects table."""
    return pd.read_csv(FACTORS_PATH)


@st.cache_resource
def train_and_evaluate_model(df: pd.DataFrame) -> dict:
    """Train RandomForestClassifier matching the notebook pipeline and compute metrics."""
    X = df.drop("PMOS_Diagnosis", axis=1)
    y = df["PMOS_Diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)
    report_dict = classification_report(y_test, y_test_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().round(3)

    feature_imp_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Importance": model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    perm_result = permutation_importance(
        model, X, y, n_repeats=10, random_state=42
    )
    perm_imp_df = (
        pd.DataFrame(
            {
                "Feature": X.columns,
                "Permutation_Importance": perm_result.importances_mean,
                "Std": perm_result.importances_std,
            }
        )
        .sort_values("Permutation_Importance", ascending=False)
        .reset_index(drop=True)
    )

    corr_df = (
        df.corr(numeric_only=True)["PMOS_Diagnosis"]
        .drop("PMOS_Diagnosis")
        .reset_index()
        .rename(columns={"index": "Feature", "PMOS_Diagnosis": "Correlation"})
        .sort_values("Correlation", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "model": model,
        "feature_columns": list(X.columns),
        "train_acc": train_acc,
        "test_acc": test_acc,
        "confusion_matrix": cm,
        "report_df": report_df,
        "feature_imp_df": feature_imp_df,
        "perm_imp_df": perm_imp_df,
        "corr_df": corr_df,
    }


def show_notebook_image(filename: str, caption: str) -> None:
    """Display an extracted notebook visualization if present."""
    img_path = ASSETS_DIR / filename
    if img_path.exists():
        img = Image.open(img_path)
        st.image(img, caption=caption, width='stretch')
    else:
        st.warning(f"Visualization asset `{filename}` not found.")


def render_top_banner() -> None:
    """Render the persistent application title banner."""
    st.markdown(
        """
        <div class="main-header-box">
            <h1 class="main-header-title">Understand PMOS : Poly metabolic ovarian syndrome</h1>
            <p class="main-header-sub">
                Interactive educational overview, clinical factor explorer, model insights, and ML risk estimator.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page(df: pd.DataFrame) -> None:
    """Render the landing page with all markdown texts and notebook visualizations."""
    # Overview / Definition section (Markdown Cell 1 & Cell 9)
    st.subheader("What is PMOS?")
    col_text1, col_vis1 = st.columns([1.05, 1.15], gap="large")

    with col_text1:
        st.markdown(
            """
            <div class="info-card">
            <p><strong>PMOS stands for Polyendocrine Metabolic Ovarian Syndrome — the new name for the condition
            previously called Polycystic Ovary Syndrome (PCOS). The rename was endorsed in 2026 because the old
            name was misleading: the condition is not primarily about ovarian cysts, and it involves the endocrine,
            metabolic, and reproductive systems together.</strong></p>

            <p>PMOS is a common, lifelong hormonal and metabolic disorder affecting roughly <strong>1 in 8 women of
            reproductive age</strong>, or more than <strong>170 million women worldwide</strong>. It is driven by an
            interplay between insulin resistance, excess androgen production, and ovarian dysfunction.</p>

            <p>The previous name suggested a purely ovarian problem. The new name reflects that PMOS affects multiple
            organ systems and carries long-term risks for type 2 diabetes, cholesterol problems, high blood pressure,
            and endometrial disease.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Records", f"{len(df):,}")
        m2.metric("PMOS Positive (1)", f"{int((df['PMOS_Diagnosis'] == 1).sum())}")
        m3.metric("PMOS Negative (0)", f"{int((df['PMOS_Diagnosis'] == 0).sum())}")

    with col_vis1:
        show_notebook_image(
            "histograms.png",
            "Histogram of Features (from Pmos_diagnosis.ipynb)",
        )

    st.divider()

    # Major Symptoms section (Markdown Cell 14 + BMI KDE & Symptom Countplots)
    st.subheader("Major Symptoms")
    col_text2, col_vis2 = st.columns([1.0, 1.2], gap="large")

    with col_text2:
        st.markdown(
            """
            Symptoms vary widely between people. Common features include:

            * **Irregular, infrequent, or absent periods.**
            * **Excess facial or body hair (hirsutism)**, acne, and male-pattern scalp hair thinning.
            * **Weight gain**, especially around the abdomen, and difficulty losing weight.
            * **Insulin resistance**, which can cause dark velvety skin patches in the neck, armpits, or groin.
            * **Difficulty conceiving or infertility.**
            * **Many small antral follicles on ultrasound** — not true cysts.
            * **Anxiety, depression, and obstructive sleep apnea** are also more common.
            """
        )

    with col_vis2:
        show_notebook_image(
            "bmi_kde.png",
            "BMI Distribution by PMOS / PCOS Status (from Pmos_diagnosis.ipynb)",
        )

    st.markdown("#### Symptom & Marker Distributions by PMOS Status")
    s_col1, s_col2, s_col3 = st.columns(3, gap="medium")
    with s_col1:
        show_notebook_image(
            "count_menstrual.png",
            "Menstrual Irregularity by PMOS Status",
        )
    with s_col2:
        show_notebook_image(
            "count_testosterone.png",
            "Testosterone Level (ng/dL) by PMOS Status",
        )
    with s_col3:
        show_notebook_image(
            "count_afc.png",
            "Antral Follicle Count by PMOS Status",
        )

    st.divider()

    # The Major Indicator section (Markdown Cell 19 + Correlation Heatmap)
    st.subheader("The Major Indicator")
    col_text3, col_vis3 = st.columns([1.15, 0.95], gap="large")

    with col_text3:
        st.markdown(
            """
            <div class="info-card">
            <p>There is <strong>no single test</strong> that confirms PMOS. Diagnosis generally requires <strong>two of
            three features</strong> after other conditions are excluded: irregular ovulation, clinical or biochemical
            hyperandrogenism, and polycystic ovarian morphology on ultrasound.</p>

            <p>If you are looking for the central biological signal, it is <strong>hyperandrogenism</strong> — excess
            male-type hormone activity. This may show up as hirsutism or acne, or as a high testosterone level on
            blood testing. However, testosterone is not always elevated, and a normal level does not rule out PMOS.
            Free testosterone or the free androgen index can be more sensitive than total testosterone.</p>

            <p><strong>Irregular periods</strong> are often the most visible clue, but they are a consequence of
            ovulatory dysfunction rather than the underlying cause.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_vis3:
        show_notebook_image(
            "corr_heatmap.png",
            "Correlation Heatmap with PMOS_Diagnosis (from Pmos_diagnosis.ipynb)",
        )

    st.info(
        "Use the **PMOS Diagnosis** button in the left side panel to explore the dataset, clinical factor "
        "effects, permutation importance, and the interactive PMOS prediction tool."
    )


def render_diagnosis_page(df: pd.DataFrame, factors_df: pd.DataFrame, artifacts: dict) -> None:
    """Render the PMOS Diagnosis page: Data, Factor Effects, Visualizations/Permutation Importance, and Predictor."""
    st.header("PMOS Diagnosis & Model Explorer")

    # 1. Display Data after renaming PCOS_Diagnosis -> PMOS_Diagnosis
    st.subheader("1. Dataset Overview (Target: `PMOS_Diagnosis`)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isna().sum().sum()))
    c4.metric("Target Column", "PMOS_Diagnosis")

    st.dataframe(df, width='stretch', height=340)

    with st.expander("View Summary Statistics & Target Value Counts"):
        stat_col1, stat_col2 = st.columns([2, 1])
        with stat_col1:
            st.markdown("**Descriptive Statistics (`Data.describe()`)**")
            st.dataframe(df.describe().round(3), width='stretch')
        with stat_col2:
            st.markdown("**Class Distribution (`PMOS_Diagnosis`)**")
            counts_df = (
                df["PMOS_Diagnosis"]
                .value_counts()
                .rename_axis("PMOS_Diagnosis")
                .reset_index(name="Count")
            )
            st.dataframe(counts_df, width='stretch', hide_index=True)

    st.divider()

    # 2. Display Factor_Effecton Pmos.csv
    st.subheader("2. Clinical Factors & Their Effect on PMOS (`Factor_Effecton Pmos.csv`)")

    with st.expander("Read Full Factor Explanations in Card View"):
        for _, row in factors_df.iterrows():
            st.markdown(f"**{row['Factor']}** — {row['Effect on PMOS']}")

    st.divider()

    # 3. Relevant Visualizations, Model Metrics, and Permutation Importance
    st.subheader("3. Relevant Visualizations & Permutation Importance")

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Model", "RandomForestClassifier")
    m_col2.metric("Train Accuracy", f"{artifacts['train_acc']:.4f}")
    m_col3.metric("Test Accuracy (20% split)", f"{artifacts['test_acc']:.4f}")

    viz_col1, viz_col2 = st.columns(2, gap="large")

    with viz_col1:
        st.markdown("**Permutation Importance (`n_repeats=10, random_state=42`)**")
        perm_df = artifacts["perm_imp_df"]
        perm_chart = (
            alt.Chart(perm_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2b6cb0")
            .encode(
                x=alt.X("Permutation_Importance:Q", title="Mean Accuracy Decrease"),
                y=alt.Y("Feature:N", sort="-x", title="Feature"),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip("Permutation_Importance:Q", format=".4f", title="Mean Importance"),
                    alt.Tooltip("Std:Q", format=".4f", title="Std Dev"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(perm_chart, width='stretch')
        st.dataframe(
            perm_df.style.format({"Permutation_Importance": "{:.4f}", "Std": "{:.4f}"}),
            width='stretch',
            hide_index=True,
        )

    with viz_col2:
        st.markdown("**Random Forest Feature Importance (`feature_importances_`)**")
        fimp_df = artifacts["feature_imp_df"]
        fimp_chart = (
            alt.Chart(fimp_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2f855a")
            .encode(
                x=alt.X("Importance:Q", title="Gini Importance"),
                y=alt.Y("Feature:N", sort="-x", title="Feature"),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip("Importance:Q", format=".4f"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(fimp_chart, width='stretch')
        st.dataframe(
            fimp_df.style.format({"Importance": "{:.4f}"}),
            width='stretch',
            hide_index=True,
        )

    corr_col, eval_col = st.columns(2, gap="large")
    with corr_col:
        st.markdown("**Feature Correlation with `PMOS_Diagnosis`**")
        corr_df = artifacts["corr_df"]
        corr_chart = (
            alt.Chart(corr_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("Correlation:Q", scale=alt.Scale(domain=[-1, 1])),
                y=alt.Y("Feature:N", sort="-x"),
                color=alt.condition(
                    alt.datum.Correlation > 0,
                    alt.value("#dd6b20"),
                    alt.value("#3182ce"),
                ),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip("Correlation:Q", format=".4f"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(corr_chart, width='stretch')

    with eval_col:
        st.markdown("**Test Set Classification Report & Confusion Matrix**")
        cm = artifacts["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "0 (No PMOS)", "Predicted": "0 (No PMOS)", "Count": int(cm[0, 0])},
                {"Actual": "0 (No PMOS)", "Predicted": "1 (PMOS)", "Count": int(cm[0, 1])},
                {"Actual": "1 (PMOS)", "Predicted": "0 (No PMOS)", "Count": int(cm[1, 0])},
                {"Actual": "1 (PMOS)", "Predicted": "1 (PMOS)", "Count": int(cm[1, 1])},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N"),
                y=alt.Y("Actual:N"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                tooltip=["Actual", "Predicted", "Count"],
            )
            .properties(height=180)
        )
        cm_text = cm_chart.mark_text(baseline="middle", fontSize=16, fontWeight="bold").encode(
            text="Count:Q",
            color=alt.condition(
                alt.datum.Count > cm.max() / 2,
                alt.value("white"),
                alt.value("black"),
            ),
        )
        st.altair_chart(cm_chart + cm_text, width='stretch')
        st.dataframe(artifacts["report_df"], width='stretch')

    st.divider()

    # 4. Interactive User Input Prediction + Clear Non-Clinical Disclaimer
    st.subheader("4. Interactive PMOS Risk Prediction")

    st.markdown(
        """
        <div class="disclaimer-box">
        <strong>Clear Notice — Not a Clinical Test:</strong><br>
        This interactive predictor is an educational machine learning demonstration trained on the sample dataset
        . It is <strong>NOT a medical diagnosis, laboratory test, or clinical
        screening tool</strong>, and it cannot replace evaluation by a qualified healthcare professional.
        Always consult a licensed doctor, gynecologist, or endocrinologist for medical advice, formal blood work,
        and pelvic ultrasound interpretation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("pmos_prediction_form"):
        in_col1, in_col2 = st.columns(2, gap="large")

        with in_col1:
            age = st.number_input(
                "Age (years)",
                min_value=15,
                max_value=65,
                value=28,
                step=1,
                help="Dataset training range: 18 to 45 years.",
            )
            bmi = st.number_input(
                "BMI (kg/m²)",
                min_value=12.0,
                max_value=60.0,
                value=26.4,
                step=0.1,
                format="%.1f",
                help="Body Mass Index. Dataset training range: 18.1 to 35.0.",
            )
            menstrual_choice = st.selectbox(
                "Menstrual Irregularity",
                options=[
                    (0, "0 — Regular menstrual cycles (No irregularity)"),
                    (1, "1 — Irregular, infrequent, or absent periods"),
                ],
                format_func=lambda opt: opt[1],
            )

        with in_col2:
            testosterone = st.number_input(
                "Testosterone Level (ng/dL)",
                min_value=5.0,
                max_value=200.0,
                value=60.0,
                step=0.5,
                format="%.1f",
                help="Total testosterone in ng/dL. Dataset training range: 20.0 to 99.8 ng/dL.",
            )
            afc = st.number_input(
                "Antral Follicle Count (AFC)",
                min_value=1,
                max_value=50,
                value=18,
                step=1,
                help="Follicle count observed on ultrasound. Dataset training range: 5 to 29.",
            )

        submitted = st.form_submit_button("Predict PMOS Indicator", type="primary")

    if submitted:
        menstrual_val = menstrual_choice[0]
        input_df = pd.DataFrame(
            [
                {
                    "Age": age,
                    "BMI": bmi,
                    "Menstrual_Irregularity": menstrual_val,
                    "Testosterone_Level(ng/dL)": testosterone,
                    "Antral_Follicle_Count": afc,
                }
            ]
        )[artifacts["feature_columns"]]

        model = artifacts["model"]
        pred = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        prob_pos = float(proba[1]) * 100.0
        prob_neg = float(proba[0]) * 100.0

        res_col1, res_col2 = st.columns([1.4, 1])
        with res_col1:
            if pred == 1:
                st.error(
                    f"**Model Output: Positive PMOS Indicator (Class 1)**\n\n"
                    f"Estimated model probability for PMOS pattern: **{prob_pos:.1f}%**"
                )
            else:
                st.success(
                    f"**Model Output: Negative PMOS Indicator (Class 0)**\n\n"
                    f"Estimated model probability for No-PMOS pattern: **{prob_neg:.1f}%** "
                    f"(PMOS pattern probability: **{prob_pos:.1f}%**)"
                )

        with res_col2:
            st.markdown("**Entered Values**")
            st.dataframe(input_df.T.rename(columns={0: "Value"}), width='stretch')

        st.warning(
            "Reminder: This result comes solely from a Random Forest model fitted on a 1,000-row dataset and is "
            "**not a clinical test**. Please discuss any symptoms or lab values with a healthcare provider."
        )


def main() -> None:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Understand PMOS"

    df = load_dataset()
    factors_df = load_factor_effects()
    artifacts = train_and_evaluate_model(df)

    # Side Panel navigation
    with st.sidebar:
        st.title("Navigation")
        st.caption("Understand PMOS or open the interactive diagnosis & model explorer.")

        if st.button(
            "Understand PMOS",
            width='stretch',
            type="primary" if st.session_state.active_page == "Understand PMOS" else "secondary",
        ):
            st.session_state.active_page = "Understand PMOS"
            st.rerun()

        if st.button(
            "PMOS Diagnosis",
            width='stretch',
            type="primary" if st.session_state.active_page == "PMOS Diagnosis" else "secondary",
        ):
            st.session_state.active_page = "PMOS Diagnosis"
            st.rerun()

        st.divider()
        st.markdown("**Current Section:**")
        st.write(f"`{st.session_state.active_page}`")
        st.divider()
        st.caption(
            "⚠️ Educational ML demo only. Not a clinical diagnostic test or medical advice."
        )

    render_top_banner()

    if st.session_state.active_page == "Understand PMOS":
        render_landing_page(df)
    else:
        render_diagnosis_page(df, factors_df, artifacts)


if __name__ == "__main__":
    main()
