"""
Tests for src/preprocessing.py (Member 2: Text Preprocessing).

Run from the project root:
    python -m pytest tests/test_preprocessing.py -v

The tests use small hand-made examples that copy the real patterns found in
the dataset (literal "\\n", <br> tags, privacy placeholders, missing subjects),
plus one optional test on the real English dataset if it is available.
"""

import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make "src" importable when pytest is run from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (  # noqa: E402
    CLEAN_COLUMN,
    COMBINED_COLUMN,
    TFIDF_TOKEN_PATTERN,
    clean_text,
    combine_text_columns,
    preprocess_data,
    run_preprocessing,
)

REAL_DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "english_tickets.csv"


# ---------------------------------------------------------------------------
# 1. Missing values and unexpected input types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, np.nan, float("nan"), pd.NA, pd.NaT])
def test_missing_values_return_empty_string(value):
    assert clean_text(value) == ""


def test_numbers_are_converted_to_text():
    assert clean_text(12345) == "12345"
    assert clean_text(3.5) == "3.5"


def test_bytes_are_decoded():
    assert clean_text(b"Printer ERROR") == "printer error"


def test_list_input_does_not_crash():
    # Unusual input should not raise an exception.
    assert isinstance(clean_text(["a", "b"]), str)


def test_output_is_always_a_string():
    for value in [None, "", "text", 1, 2.5, b"x", True]:
        assert isinstance(clean_text(value), str)


# ---------------------------------------------------------------------------
# 2. Empty strings and whitespace
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["", "   ", "\n\n", "\t \r\n "])
def test_empty_or_blank_strings(value):
    assert clean_text(value) == ""


def test_extra_spaces_are_collapsed_and_stripped():
    assert clean_text("   My   order    is   late   ") == "my order is late"


def test_real_line_breaks_and_tabs_become_single_spaces():
    assert clean_text("Line one\n\nLine two\tend") == "line one line two end"


# ---------------------------------------------------------------------------
# 3. Dataset-specific artefacts: literal "\n" and <br>
# ---------------------------------------------------------------------------

def test_literal_backslash_n_is_replaced():
    # The dataset stores the two characters "\" and "n", not a real newline.
    text = "Dear Customer Support Team,\\n\\nI am writing to report a problem."
    assert clean_text(text) == "dear customer support team i am writing to report a problem"


def test_literal_escape_does_not_glue_words_together():
    assert clean_text("Hello\\nWorld") == "hello world"


@pytest.mark.parametrize("tag", ["<br>", "<br/>", "<br />", "<BR>"])
def test_html_br_tags_are_replaced(tag):
    assert clean_text(f"Dear Support,{tag}{tag}Please help") == "dear support please help"


# ---------------------------------------------------------------------------
# 4. Privacy placeholders
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "placeholder",
    ["<tel_num>", "<acc_num>", "<name>", "<email>", "[Your Name]", "[Name]",
     "[Customer Name]", "[Tel Number]", "[tel_num]"],
)
def test_privacy_placeholders_are_removed(placeholder):
    result = clean_text(f"Please call {placeholder} today")
    assert result == "please call today"


def test_placeholder_words_do_not_remain():
    result = clean_text("Account <acc_num>, phone <tel_num>. Best regards, [Your Name]")
    for leftover in ["acc_num", "tel_num", "your name", "<", ">", "[", "]"]:
        assert leftover not in result
    assert result == "account phone best regards"


def test_normal_brackets_content_is_kept():
    # Only known placeholders are removed; other bracketed words stay.
    assert "platform" in clean_text("Migrating from [current platform] soon")


# ---------------------------------------------------------------------------
# 5. URLs and e-mail addresses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "url",
    ["https://example.com", "http://support.example.org/page?id=5&x=1",
     "www.example.com/help"],
)
def test_urls_are_removed(url):
    assert clean_text(f"See {url} for details") == "see for details"


@pytest.mark.parametrize("email", ["john.doe@example.com", "support+it@corp.co.uk"])
def test_emails_are_removed(email):
    assert clean_text(f"Contact {email} please") == "contact please"


# ---------------------------------------------------------------------------
# 6. Special characters and consistent format
# ---------------------------------------------------------------------------

def test_text_is_lowercased():
    assert clean_text("URGENT: Server DOWN") == "urgent server down"


def test_special_characters_are_removed():
    assert clean_text("Help!!! Why??? #fail @@@ (urgent) *now*") == "help why fail urgent now"


def test_symbols_do_not_glue_words_together():
    assert clean_text("billing/payment;refund") == "billing payment refund"


def test_loose_hyphens_and_quotes_are_removed():
    assert clean_text(" -- 'quoted' - text -- ") == "quoted text"


# ---------------------------------------------------------------------------
# 7. Meaningful information is preserved
# ---------------------------------------------------------------------------

def test_numbers_are_kept():
    result = clean_text("Laser Printer on macOS 15 with Outlook 2021 and a 6TB drive")
    assert result == "laser printer on macos 15 with outlook 2021 and a 6tb drive"


def test_decimal_numbers_are_kept():
    assert clean_text("Upgrade to version 2.5 costs $49.99.") == "upgrade to version 2.5 costs 49.99"


def test_hyphenated_words_are_kept():
    assert clean_text("Wi-Fi and real-time e-mail") == "wi-fi and real-time e-mail"


@pytest.mark.parametrize(
    "text, expected",
    [("It doesn't work", "it doesn't work"),
     ("I can't log in", "i can't log in"),
     ("It won’t start", "it won't start"),      # curly apostrophe
     ("The system is NOT working", "the system is not working")],
)
def test_negations_are_kept(text, expected):
    assert clean_text(text) == expected


def test_german_characters_are_kept():
    result = clean_text("The Smart-Türklingel and PC-Lüfter need a Straßen update")
    assert result == "the smart-türklingel and pc-lüfter need a straßen update"


def test_stopwords_are_not_removed():
    # Words like "the", "is", "not", "to" must stay.
    assert clean_text("The app is not able to sync") == "the app is not able to sync"


def test_no_stemming_or_lemmatization():
    assert clean_text("Printers were crashing repeatedly") == "printers were crashing repeatedly"


# ---------------------------------------------------------------------------
# 8. Normal customer support tickets
# ---------------------------------------------------------------------------

def test_normal_ticket_message():
    ticket = ("Dear Customer Support,\\n\\nI was charged twice for my subscription "
              "in March. Could you please refund the extra payment?\\n\\nBest regards,"
              "\\n\\n[Your Name]")
    expected = ("dear customer support i was charged twice for my subscription in march "
                "could you please refund the extra payment best regards")
    assert clean_text(ticket) == expected


def test_clean_text_is_idempotent():
    # Cleaning already-clean text should not change it.
    once = clean_text("Dear Team,<br>My VPN (v2.1) doesn't connect!!")
    assert clean_text(once) == once


# ---------------------------------------------------------------------------
# 9. combine_text_columns()
# ---------------------------------------------------------------------------

def test_combine_subject_and_body():
    df = pd.DataFrame({"subject": ["Login issue"], "body": ["Cannot sign in."]})
    assert combine_text_columns(df).tolist() == ["Login issue Cannot sign in."]


def test_combine_with_missing_subject_keeps_body():
    df = pd.DataFrame({"subject": [None, np.nan], "body": ["Body one", "Body two"]})
    assert combine_text_columns(df).tolist() == ["Body one", "Body two"]


def test_combine_single_column_name():
    df = pd.DataFrame({"body": ["  only body  "]})
    assert combine_text_columns(df, "body").tolist() == ["only body"]


# ---------------------------------------------------------------------------
# 10. preprocess_data()
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df():
    """Small dataset that copies the structure of english_tickets.csv."""
    return pd.DataFrame({
        "subject": ["Billing Error", None, "VPN   Problem"],
        "body": ["I was charged twice.\\n\\nPlease refund.",
                 "Hi,<br>call me at <tel_num>.",
                 "VPN v2.1 doesn't connect! See https://vpn.example.com"],
        "answer": ["We refunded you.", "We will call.", "Try again."],
        "queue": ["Billing and Payments", "Customer Service", "IT Support"],
        "language": ["en", "en", "en"],
    })


def test_new_columns_are_added(sample_df):
    result = preprocess_data(sample_df)
    assert COMBINED_COLUMN in result.columns
    assert CLEAN_COLUMN in result.columns


def test_all_original_columns_are_preserved(sample_df):
    result = preprocess_data(sample_df)
    for column in sample_df.columns:
        assert column in result.columns
        pd.testing.assert_series_equal(result[column], sample_df[column])


def test_target_column_is_unchanged(sample_df):
    result = preprocess_data(sample_df)
    assert result["queue"].tolist() == sample_df["queue"].tolist()


def test_no_rows_are_dropped(sample_df):
    result = preprocess_data(sample_df)
    assert len(result) == len(sample_df)
    assert result.index.equals(sample_df.index)


def test_input_dataframe_is_not_modified(sample_df):
    original = sample_df.copy()
    preprocess_data(sample_df)
    pd.testing.assert_frame_equal(sample_df, original)


def test_expected_clean_text_values(sample_df):
    result = preprocess_data(sample_df)
    assert result[CLEAN_COLUMN].tolist() == [
        "billing error i was charged twice please refund",
        "hi call me at",
        "vpn problem vpn v2.1 doesn't connect see",
    ]


def test_ticket_text_combines_subject_and_body(sample_df):
    result = preprocess_data(sample_df)
    assert result[COMBINED_COLUMN].iloc[0] == "Billing Error I was charged twice.\\n\\nPlease refund."
    # Missing subject -> body only, no leading space
    assert result[COMBINED_COLUMN].iloc[1] == "Hi,<br>call me at <tel_num>."


def test_answer_column_is_not_used_as_input(sample_df):
    # The agent's answer must not leak into the model input.
    result = preprocess_data(sample_df)
    assert "refunded" not in result[CLEAN_COLUMN].iloc[0]


def test_single_text_column_as_string(sample_df):
    result = preprocess_data(sample_df, text_columns="body")
    assert result[CLEAN_COLUMN].iloc[0] == "i was charged twice please refund"


def test_works_without_target_column():
    # New tickets in the Streamlit app have no label yet.
    df = pd.DataFrame({"subject": ["Help"], "body": ["Printer is broken"]})
    result = preprocess_data(df)
    assert result[CLEAN_COLUMN].iloc[0] == "help printer is broken"


def test_empty_clean_text_rows_are_kept_and_logged(caplog):
    df = pd.DataFrame({"subject": [None], "body": ["<tel_num>"], "queue": ["IT Support"]})
    with caplog.at_level(logging.WARNING):
        result = preprocess_data(df)
    assert len(result) == 1
    assert result[CLEAN_COLUMN].iloc[0] == ""
    assert "empty clean_text" in caplog.text


def test_empty_dataframe():
    df = pd.DataFrame({"subject": [], "body": [], "queue": []})
    result = preprocess_data(df)
    assert result.empty
    assert CLEAN_COLUMN in result.columns


def test_invalid_input_type_raises_type_error():
    with pytest.raises(TypeError):
        preprocess_data(["not", "a", "dataframe"])


def test_missing_text_column_raises_value_error(sample_df):
    with pytest.raises(ValueError, match="not found"):
        preprocess_data(sample_df, text_columns=["subject", "description"])


def test_empty_text_column_list_raises_value_error(sample_df):
    with pytest.raises(ValueError):
        preprocess_data(sample_df, text_columns=[])


# ---------------------------------------------------------------------------
# 11. run_preprocessing() - load, process and save
# ---------------------------------------------------------------------------

def test_run_preprocessing_saves_csv_and_keeps_input(tmp_path, sample_df):
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "out" / "cleaned.csv"
    sample_df.to_csv(input_path, index=False)
    input_bytes_before = input_path.read_bytes()

    result = run_preprocessing(input_path, output_path)

    assert output_path.exists()
    saved = pd.read_csv(output_path, keep_default_na=False)
    assert saved[CLEAN_COLUMN].tolist() == result[CLEAN_COLUMN].tolist()
    assert input_path.read_bytes() == input_bytes_before  # original untouched


def test_run_preprocessing_refuses_to_overwrite_input(tmp_path, sample_df):
    input_path = tmp_path / "input.csv"
    sample_df.to_csv(input_path, index=False)
    with pytest.raises(ValueError, match="must differ"):
        run_preprocessing(input_path, input_path)


def test_run_preprocessing_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_preprocessing(tmp_path / "missing.csv", tmp_path / "out.csv")


# ---------------------------------------------------------------------------
# 12. Shared TF-IDF token pattern (used by both models)
# ---------------------------------------------------------------------------

def test_token_pattern_keeps_preserved_information():
    import re
    tokens = re.findall(TFIDF_TOKEN_PATTERN, clean_text("It DOESN'T work on Wi-Fi 2.5, v2.1!"))
    assert tokens == ["it", "doesn't", "work", "on", "wi-fi", "2.5", "v2.1"]


def test_token_pattern_works_with_tfidf():
    sklearn_text = pytest.importorskip("sklearn.feature_extraction.text")
    vectorizer = sklearn_text.TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN)
    vectorizer.fit([clean_text("The printer doesn't print"), clean_text("Refund 49.99 please")])
    vocabulary = set(vectorizer.vocabulary_)
    assert {"doesn't", "49.99", "printer", "refund"} <= vocabulary


# ---------------------------------------------------------------------------
# 13. Real dataset check (skipped if the file is not available)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REAL_DATA_PATH.exists(), reason="english_tickets.csv not found")
def test_real_dataset_is_cleaned_correctly():
    df = pd.read_csv(REAL_DATA_PATH)
    result = preprocess_data(df)

    assert len(result) == len(df)                                  # no rows dropped
    assert result["queue"].equals(df["queue"])                     # label untouched
    assert (result[CLEAN_COLUMN].str.len() > 0).all()              # no empty tickets
    assert not result[CLEAN_COLUMN].str.contains(r"\\n", regex=False).any()
    assert not result[CLEAN_COLUMN].str.contains("<br", regex=False).any()
    assert not result[CLEAN_COLUMN].str.contains("tel_num|acc_num|your name").any()
    assert not result[CLEAN_COLUMN].str.contains(r"[A-Z]").any()   # lowercase
    assert not result[CLEAN_COLUMN].str.contains(r"\s{2,}").any()  # single spaces
    assert not math.isnan(result[CLEAN_COLUMN].str.len().mean())
