
import io
import zipfile
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Academic Performance System",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Academic Performance Prediction")
st.subheader("Early Support Recommendation System")
st.caption("CUSIT | Programming for Artificial Intelligence | Individual Project")

st.info(
    "Educational prototype only. Predictions are estimates, not facts. "
    "A teacher should review every result. Do not use this system for "
    "punishment, grading, admission or other high-stakes decisions."
)

# --------------------------------------------------
# 2. PROJECT CONFIGURATION
# --------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/320/"
    "student+performance.zip"
)

SELECTED_FEATURES = [
    "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "higher", "internet", "traveltime", "absences",
    "health", "freetime", "goout"
]

NUMERIC_FEATURES = [
    "studytime", "failures", "traveltime", "absences",
    "health", "freetime", "goout"
]

CATEGORICAL_FEATURES = [
    "schoolsup", "famsup", "paid", "activities", "higher", "internet"
]

# --------------------------------------------------
# 3. DOWNLOAD AND READ UCI DATASETS
# --------------------------------------------------

def find_csv_in_zip(zip_bytes, wanted_filename):
    """Find a CSV in the downloaded ZIP, including nested ZIP files."""

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(wanted_filename.lower()):
                with archive.open(name) as file:
                    return pd.read_csv(file, sep=";")

        for name in archive.namelist():
            if name.lower().endswith(".zip"):
                nested_bytes = archive.read(name)
                try:
                    result = find_csv_in_zip(nested_bytes, wanted_filename)
                    if result is not None:
                        return result
                except (zipfile.BadZipFile, KeyError):
                    continue

    return None


@st.cache_data(show_spinner="Downloading the official UCI datasets...")
def load_datasets():
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()

    math_df = find_csv_in_zip(response.content, "student-mat.csv")
    portuguese_df = find_csv_in_zip(response.content, "student-por.csv")

    if math_df is None or portuguese_df is None:
        raise ValueError("Could not find both UCI CSV datasets in the archive.")

    return math_df, portuguese_df


# --------------------------------------------------
# 4. CLEAN DATA AND CREATE TARGET
# --------------------------------------------------

def prepare_data(raw_data):
    required = SELECTED_FEATURES + ["G3"]

    missing = [column for column in required if column not in raw_data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = raw_data[required].drop_duplicates().copy()

    data["outcome"] = np.where(
        pd.to_numeric(data["G3"], errors="coerce") >= 10,
        "Pass",
        "At Risk"
    )

    data = data.dropna(subset=["G3"])

    X = data[SELECTED_FEATURES].copy()
    y = data["outcome"].copy()

    return data, X, y


# --------------------------------------------------
# 5. BUILD AND TRAIN PROJECT MODELS
# --------------------------------------------------

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


@st.cache_resource(show_spinner="Training the project models...")
def train_project_models():
    math_raw, portuguese_raw = load_datasets()

    math_data, X, y = prepare_data(math_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    experiments = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42
        ),
        "Balanced Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight="balanced"
        )
    }

    models = {}
    results = []

    for name, estimator in experiments.items():
        pipeline = Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        models[name] = pipeline

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "At Risk Precision": precision_score(
                y_test, predictions,
                pos_label="At Risk", zero_division=0
            ),
            "At Risk Recall": recall_score(
                y_test, predictions,
                pos_label="At Risk", zero_division=0
            ),
            "At Risk F1": f1_score(
                y_test, predictions,
                pos_label="At Risk", zero_division=0
            )
        })

    results_df = pd.DataFrame(results).sort_values(
        ["At Risk Recall", "At Risk F1"],
        ascending=False
    ).reset_index(drop=True)

    best_name = results_df.iloc[0]["Model"]
    best_model = models[best_name]

    return (
        math_raw,
        portuguese_raw,
        math_data,
        results_df,
        best_name,
        best_model,
        X_test,
        y_test
    )


# --------------------------------------------------
# 6. LOAD PROJECT
# --------------------------------------------------

try:
    (
        math_raw,
        portuguese_raw,
        math_data,
        results,
        best_name,
        best_model,
        X_test,
        y_test
    ) = train_project_models()

except Exception as error:
    st.error(f"Project could not be loaded: {error}")
    st.warning(
        "Check your internet connection and try again. "
        "The application downloads the official UCI dataset."
    )
    st.stop()


# --------------------------------------------------
# 7. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Project Navigation")

page = st.sidebar.radio(
    "Choose a section:",
    [
        "Dashboard",
        "Dataset Analysis",
        "Model Performance",
        "Student Prediction",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Student:** Muhammad Faisal")
st.sidebar.write("**Registration:** 17016")
st.sidebar.write("**Project:** Individual")


# --------------------------------------------------
# 8. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Project Dashboard")

    total_math = len(math_data)
    total_portuguese = len(portuguese_raw)

    pass_count = int((math_data["outcome"] == "Pass").sum())
    risk_count = int((math_data["outcome"] == "At Risk").sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Mathematics Students", total_math)
    col2.metric("Portuguese Students", total_portuguese)
    col3.metric("Pass Students", pass_count)
    col4.metric("At Risk Students", risk_count)

    st.subheader("Mathematics Academic Outcomes")

    outcome_counts = math_data["outcome"].value_counts().reindex(
        ["Pass", "At Risk"], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    outcome_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Academic Outcome")
    ax.set_ylabel("Number of Students")
    ax.set_title("Pass and At Risk Distribution")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Preview")
    st.dataframe(math_raw.head(10), use_container_width=True)

    st.caption(
        "The Mathematics dataset is used to train and evaluate the "
        "student prediction models."
    )


# --------------------------------------------------
# 9. DATASET ANALYSIS
# --------------------------------------------------

elif page == "Dataset Analysis":

    st.header("UCI Student Performance Dataset Analysis")

    dataset_choice = st.selectbox(
        "Select dataset",
        ["Mathematics", "Portuguese"]
    )

    selected_raw = (
        math_raw if dataset_choice == "Mathematics"
        else portuguese_raw
    )

    selected_data, _, _ = prepare_data(selected_raw)

    st.subheader(f"{dataset_choice} Dataset Information")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", selected_raw.shape[0])
    c2.metric("Columns", selected_raw.shape[1])
    c3.metric("Duplicate Rows", int(selected_raw.duplicated().sum()))

    st.subheader("Missing Values")
    missing_table = selected_raw.isnull().sum().to_frame("Missing Values")
    st.dataframe(missing_table, use_container_width=True)

    st.subheader("1. Final Grade Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(selected_raw["G3"], bins=15, edgecolor="black")
    ax.set_xlabel("Final Grade (G3)")
    ax.set_ylabel("Number of Students")
    ax.set_title(f"{dataset_choice}: Final Grade Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("2. Pass and At Risk Distribution")

    outcome_counts = selected_data["outcome"].value_counts()

    fig, ax = plt.subplots(figsize=(7, 4))
    outcome_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Number of Students")
    ax.set_title(f"{dataset_choice}: Academic Outcomes")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3. Study Time vs Final Grade")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(selected_raw["studytime"], selected_raw["G3"], alpha=0.6)
    ax.set_xlabel("Study Time Category")
    ax.set_ylabel("Final Grade")
    ax.set_title("Study Time and Final Grade")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("4. Absences vs Final Grade")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(selected_raw["absences"], selected_raw["G3"], alpha=0.6)
    ax.set_xlabel("Absences")
    ax.set_ylabel("Final Grade")
    ax.set_title("Absences and Final Grade")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("5. Numeric Feature Correlation")

    numeric_columns = [
        "studytime", "failures", "traveltime", "absences",
        "health", "freetime", "goout", "G3"
    ]

    correlation = selected_raw[numeric_columns].corr()

    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(correlation, aspect="auto")
    ax.set_xticks(range(len(numeric_columns)))
    ax.set_yticks(range(len(numeric_columns)))
    ax.set_xticklabels(numeric_columns, rotation=45, ha="right")
    ax.set_yticklabels(numeric_columns)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Comparison")

    comparison = pd.DataFrame({
        "Dataset": ["Mathematics", "Portuguese"],
        "Rows": [len(math_raw), len(portuguese_raw)],
        "Columns": [math_raw.shape[1], portuguese_raw.shape[1]],
        "Missing Values": [
            int(math_raw.isnull().sum().sum()),
            int(portuguese_raw.isnull().sum().sum())
        ],
        "Duplicate Rows": [
            int(math_raw.duplicated().sum()),
            int(portuguese_raw.duplicated().sum())
        ]
    })

    st.dataframe(comparison, use_container_width=True)


# --------------------------------------------------
# 10. MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Three experiments are compared. The selected model is the one "
        "with the highest At Risk recall, followed by At Risk F1."
    )

    st.subheader("Model Comparison")

    display_results = results.copy()

    metric_columns = [
        "Accuracy", "At Risk Precision", "At Risk Recall", "At Risk F1"
    ]

    st.dataframe(
        display_results.style.format({
            column: "{:.3f}" for column in metric_columns
        }),
        use_container_width=True
    )

    st.success(f"Selected Model: {best_name}")

    st.subheader("Selected Model Confusion Matrix")

    predictions = best_model.predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["At Risk", "Pass"]
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["At Risk", "Pass"])
    ax.set_yticklabels(["At Risk", "Pass"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Recall measures how many actual At Risk students the model identifies. "
        "A higher recall is useful for support screening, but does not guarantee "
        "that every student needing help will be identified."
    )

    csv_results = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Model Comparison CSV",
        data=csv_results,
        file_name="model_comparison_results.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 11. STUDENT PREDICTION
# --------------------------------------------------

elif page == "Student Prediction":

    st.header("Student Academic Prediction")

    st.write(
        "Enter the 13 project features below. The application uses the "
        "trained Mathematics model and the same preprocessing pipeline."
    )

    with st.form("student_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            studytime = st.selectbox(
                "Study Time (1–4)", [1, 2, 3, 4], index=1
            )
            failures = st.selectbox(
                "Past Failures (0–4)", [0, 1, 2, 3, 4]
            )
            schoolsup = st.selectbox(
                "School Support", ["yes", "no"]
            )
            famsup = st.selectbox(
                "Family Support", ["yes", "no"]
            )
            paid = st.selectbox(
                "Paid Classes", ["yes", "no"]
            )
            activities = st.selectbox(
                "Extra-curricular Activities", ["yes", "no"]
            )
            higher = st.selectbox(
                "Wants Higher Education", ["yes", "no"]
            )

        with col2:
            internet = st.selectbox(
                "Internet Access", ["yes", "no"]
            )
            traveltime = st.selectbox(
                "Travel Time (1–4)", [1, 2, 3, 4]
            )
            absences = st.number_input(
                "Absences", min_value=0, max_value=100, value=3
            )
            health = st.selectbox(
                "Health (1–5)", [1, 2, 3, 4, 5], index=3
            )
            freetime = st.selectbox(
                "Free Time (1–5)", [1, 2, 3, 4, 5], index=2
            )
            goout = st.selectbox(
                "Going Out (1–5)", [1, 2, 3, 4, 5], index=1
            )

        submitted = st.form_submit_button(
            "Predict Student Outcome",
            use_container_width=True
        )

    if submitted:

        student = pd.DataFrame([{
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "higher": higher,
            "internet": internet,
            "traveltime": traveltime,
            "absences": absences,
            "health": health,
            "freetime": freetime,
            "goout": goout
        }], columns=SELECTED_FEATURES)

        prediction = best_model.predict(student)[0]
        probabilities = best_model.predict_proba(student)[0]
        classes = list(best_model.named_steps["model"].classes_)

        risk_probability = float(
            probabilities[classes.index("At Risk")]
        )

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric("Predicted Outcome", prediction)
        col2.metric(
            "Estimated At Risk Probability",
            f"{risk_probability * 100:.1f}%"
        )

        if prediction == "At Risk":
            st.warning(
                "The model flags this example for a supportive academic check-in."
            )

            st.subheader("Suggested Support")

            st.write("- Discuss a realistic weekly study plan.")
            st.write("- Offer revision help or tutoring.")
            st.write("- Review attendance and possible barriers.")
            st.write("- Discuss available school and family support.")
            st.write("- Let a teacher review the information with the student.")

        else:
            st.success(
                "The model predicts Pass for this example. "
                "This is not a guarantee of future performance."
            )

            st.subheader("Suggested Support")
            st.write("- Encourage consistent study habits.")
            st.write("- Continue normal academic monitoring.")
            st.write("- Offer support whenever the student requests it.")

        st.caption(
            "This is a model estimate based on historical Portuguese "
            "secondary-school data. It is not a diagnosis or a final decision."
        )


# --------------------------------------------------
# 12. ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.header("About This Project")

    st.write("""
    **Project Title:** Student Academic Performance Prediction and
    Early Support Recommendation System

    **Student:** Muhammad Faisal

    **Registration Number:** 17016

    **University:** City University of Science & Information Technology,
    Peshawar

    **Course:** Programming for Artificial Intelligence

    **Project Type:** Individual Project
    """)

    st.subheader("Dataset Source")

    st.markdown(
        "[UCI Student Performance Dataset]"
        "(https://archive.ics.uci.edu/dataset/320/student+performance)"
    )

    st.write("""
    The project uses two datasets:
    - Mathematics (`student-mat.csv`)
    - Portuguese (`student-por.csv`)

    The Mathematics dataset is used for model training and prediction.
    The Portuguese dataset is used for dataset comparison and analysis.
    """)

    st.subheader("Target Definition")
    st.code("Pass: G3 >= 10\nAt Risk: G3 < 10")

    st.subheader("Selected Input Features")
    st.write(", ".join(SELECTED_FEATURES))

    st.subheader("Important Limitation")

    st.warning("""
    These datasets contain historical records from two Portuguese
    secondary schools. They do not represent CUSIT students. The model
    must be treated as an educational demonstration and would need
    local validation before any real-world use.
    """)

st.divider()
st.caption(
    "Student Academic Performance Prediction System | "
    "Muhammad Faisal | Registration No. 17016"
)
