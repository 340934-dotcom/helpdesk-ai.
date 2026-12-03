
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Page setup
st.set_page_config(page_title="HelpDesk AI", page_icon="🎫")

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI uses machine learning to classify support requests "
    "into Technology, Billing, or Account Access."
)


# Load and train the model
@st.cache_data
def train_model(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    # Check required columns
    if not {"request", "category"}.issubset(df.columns):
        raise ValueError(
            "Your CSV must contain request and category columns."
        )

    df = df[["request", "category"]].copy()

    # Check for missing or blank values
    if df.isnull().any().any():
        raise ValueError("Your CSV contains missing values.")

    if (
        df["request"].astype(str).str.strip().eq("").any()
        or df["category"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Your CSV contains blank values.")

    # Check dataset size and category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    counts = df["category"].value_counts().to_dict()

    if len(df) != 90 or counts != expected_counts:
        raise ValueError(
            "The dataset must contain exactly 90 requests: "
            "30 Technology, 30 Billing, and 30 Account Access."
        )

    # Split into training and testing data
    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate the model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, counts, accuracy, len(X_test)


# Find tickets.csv in the same folder as app.py
csv_path = Path(__file__).parent / "tickets.csv"


if not csv_path.exists():

    st.error(
        "The tickets.csv file is missing. "
        "Please place it in the same folder as app.py."
    )

else:

    try:

        # Read existing dataset
        csv_contents = csv_path.read_text(encoding="utf-8")

        # Train and evaluate model
        model, counts, accuracy, test_examples = train_model(
            csv_contents
        )

        st.success("Your AI model is ready!")

        # Dataset overview
        st.header("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Technology", counts["Technology"])
        col2.metric("Billing", counts["Billing"])
        col3.metric("Account Access", counts["Account Access"])

        st.write("**Total Requests: 90**")

        # Model performance
        st.header("Model Performance")

        col1, col2 = st.columns(2)

        col1.metric("Test Accuracy", f"{accuracy:.1%}")
        col2.metric("Test Examples", test_examples)

        st.caption(
            "Accuracy measures performance on fictional test data, "
            "not confidence in an individual prediction."
        )

        st.divider()

        # Classify support requests
        st.header("Classify a Request")

        user_request = st.text_area(
            "Enter your support request:",
            height=180,
            placeholder="Describe your problem here..."
        )

        if st.button("Classify Request", type="primary"):

            if not user_request.strip():

                st.warning(
                    "Please enter a support request first."
                )

            else:

                prediction = model.predict(
                    [user_request.strip()]
                )[0]

                st.subheader("Predicted Category")

                st.success(prediction)

        st.divider()

        # Example requests
        st.header("Example Requests")

        st.markdown("""
        **Technology**

        My computer keeps crashing when I open programs.

        **Billing**

        I was charged twice for my subscription.

        **Account Access**

        I forgot my password and cannot sign in.
        """)

        st.divider()

        # How it works
        st.header("How It Works")

        st.markdown("""
        1. **Load Data:** The app reads 90 fictional support requests
           from tickets.csv.

        2. **Train:** TF-IDF changes text into numbers, and
           Logistic Regression learns patterns from the requests.

        3. **Test:** The model is evaluated using 18 separate
           fictional test requests.

        4. **Predict:** The trained model predicts a category
           for a new support request.
        """)

        st.info(
            "Classroom prototype trained on fictional examples. "
            "Predictions may be incorrect. Unrelated requests may "
            "still receive a category."
        )

    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:

        st.error(
            f"Unable to use your tickets.csv file: {error}"
        )
