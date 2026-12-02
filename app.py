from pathlib import Path

import pandas as pd
import streamlit as st

from src.model_lr import load_model, predict_ticket


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "logistic_regression_pipeline.pkl"
)


@st.cache_resource
def get_model():
    """Load the team's saved model once per app session."""
    return load_model(MODEL_PATH)


st.set_page_config(page_title="Support Ticket Classifier")
st.title("Support Ticket Classifier")
st.write("Enter a support ticket in English to predict its support queue.")

with st.form("single_ticket"):
    subject = st.text_input("Ticket subject")
    body = st.text_area("Ticket description")
    submitted = st.form_submit_button("Classify ticket")

if submitted:
    ticket = " ".join(part for part in (subject.strip(), body.strip()) if part)
    if not ticket:
        st.warning("Enter a ticket subject or description.")
    else:
        try:
            model = get_model()
            queue = predict_ticket(ticket, model)
        except FileNotFoundError:
            st.error("The saved model is missing from the models folder.")
        except ValueError as error:
            st.error(str(error))
        else:
            st.success(f"Predicted queue: {queue}")


st.divider()
st.subheader("Classify tickets from a CSV file")
st.write("Upload a CSV with two columns: subject and body.")

st.download_button(
    "Download a sample CSV",
    data=(
        "subject,body\n"
        "Duplicate payment,I was charged twice for the same order.\n"
        "Login issue,I cannot sign in to my account.\n"
    ),
    file_name="sample_tickets.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None and st.button("Classify CSV"):
    try:
        tickets = pd.read_csv(uploaded_file, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        st.error("The CSV file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        st.error("The file could not be read. Upload a valid UTF-8 CSV.")
    else:
        required_columns = {"subject", "body"}
        if not required_columns.issubset(tickets.columns):
            st.error("The CSV must contain both subject and body columns.")
        elif not isinstance(tickets.index, pd.RangeIndex):
            st.error("Some CSV rows have more fields than the header.")
        elif tickets.empty:
            st.error("The CSV has column headers but no tickets.")
        else:
            try:
                model = get_model()
            except FileNotFoundError:
                st.error("The saved model is missing from the models folder.")
            else:
                results = []
                for subject, body in tickets[["subject", "body"]].fillna("").itertuples(
                    index=False, name=None
                ):
                    text = f"{subject.strip()} {body.strip()}".strip()
                    try:
                        queue = predict_ticket(text, model)
                    except ValueError:
                        results.append(("—", "Enter a usable subject or description."))
                    else:
                        results.append((queue, "Classified"))

                tickets[["Predicted queue", "Status"]] = results
                st.dataframe(tickets, hide_index=True)
st.divider()
st.subheader("Explore the ticket dataset")

charts_dir = Path(__file__).resolve().parent / "outputs" / "eda"
charts = {
    image.stem.replace("_", " ").capitalize(): image
    for image in sorted(charts_dir.glob("*.png"))
}

if charts:
    selected_chart = st.selectbox("Choose a chart", list(charts))
    st.image(str(charts[selected_chart]))
else:
    st.warning("No charts were found in outputs/eda.")