"""
Text preprocessing module (Member 2: Text Preprocessing & Data Transformation).

This module prepares customer support ticket text for the machine learning
models (Naive Bayes and Logistic Regression) and for the Streamlit app.

Main functions
--------------
clean_text(text)
    Cleans ONE piece of text (for example, a single ticket typed into the app).
combine_text_columns(df, columns)
    Joins several text columns (subject + body) into one string per row.
preprocess_data(df, text_columns=("subject", "body"))
    Returns a NEW DataFrame with two extra columns:
        - ticket_text : subject and body joined together (before cleaning)
        - clean_text  : cleaned version of ticket_text (input for the models)
run_preprocessing(input_path, output_path)
    Loads Member 1's English dataset, preprocesses it and saves the result.

Design decisions (based on inspecting the real dataset)
-------------------------------------------------------
- Missing subjects (about 16% of rows) become empty strings; no rows are dropped.
- The dataset contains the literal two characters "\\n" and HTML "<br>" tags
  instead of real line breaks, so both are replaced with a space.
- Privacy placeholders such as <tel_num>, <acc_num>, <name> and [Your Name]
  are removed because they carry no information about the ticket category.
- URLs and e-mail addresses are removed (none exist in the dataset, but users
  may type them into the Streamlit app).
- Numbers ("macOS 15", "6TB"), hyphenated words ("wi-fi"), negations ("don't")
  and German characters ("ä", "ö", "ü", "ß") are kept.
- No stemming, lemmatization or stopword removal is applied. Words such as
  "not" can change the meaning of a ticket, and feature extraction (TF-IDF)
  is handled by the model developers.
- The cleaning is applied to each row independently and does not learn
  anything from the dataset, so it cannot cause data leakage.

Usage
-----
    from src.preprocessing import clean_text, preprocess_data

    clean_text("My printer is NOT working!!")   # -> "my printer is not working"
    cleaned_df = preprocess_data(df)            # adds ticket_text and clean_text

    # Model developers: use the shared token pattern with TF-IDF
    from src.preprocessing import TFIDF_TOKEN_PATTERN
    TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN)

Run from the project root to create Data/processed/cleaned_tickets.csv:
    python -m src.preprocessing
"""

import logging
import re
from pathlib import Path

import pandas as pd

# A logger named after this module ("src.preprocessing"). The logging
# configuration (level, format) is decided by whoever runs the code.
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------

# Project root = the folder that contains "src", "Data", "notebooks", ...
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Member 1's English-only dataset (input) and our cleaned dataset (output).
DEFAULT_INPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "english_tickets.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "cleaned_tickets.csv"

# Columns that contain the ticket text, and the label column.
DEFAULT_TEXT_COLUMNS = ("subject", "body")
TARGET_COLUMN = "queue"

# Names of the two new columns created by preprocess_data().
COMBINED_COLUMN = "ticket_text"
CLEAN_COLUMN = "clean_text"

# Recommended token pattern for scikit-learn's TfidfVectorizer / CountVectorizer.
# The default pattern splits "doesn't" -> "doesn", "wi-fi" -> "wi", "fi" and
# drops "2.5". This pattern keeps such tokens whole, so both models (Naive
# Bayes and Logistic Regression) see the information preserved by clean_text().
# Usage: TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN)
TFIDF_TOKEN_PATTERN = r"(?u)\b[\w'.\-]*\w\b"

# ---------------------------------------------------------------------------
# Regular expressions (compiled once so they are fast to reuse)
# ---------------------------------------------------------------------------

# The literal two characters backslash + n / r / t (written as "\\n" in text).
LITERAL_ESCAPES_PATTERN = re.compile(r"\\[nrt]")

# HTML line breaks: <br>, <br/>, <br />, <BR> ...
HTML_BREAK_PATTERN = re.compile(r"<\s*br\s*/?\s*>", flags=re.IGNORECASE)

# Anonymisation placeholders found in the dataset, e.g. <tel_num>, [Your Name].
PLACEHOLDER_PATTERN = re.compile(
    r"<\s*(?:tel_num|acc_num|name|email)\s*>"
    r"|\[\s*(?:your name|name|customer name|tel number|tel_num|"
    r"your company|date)\s*\]",
    flags=re.IGNORECASE,
)

# Web addresses starting with http://, https:// or www.
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)

# E-mail addresses such as name@example.com
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

# Any character that is NOT a letter, digit, underscore, whitespace,
# apostrophe, hyphen or full stop. (\w also matches letters like ä, ö, ü.)
SPECIAL_CHARS_PATTERN = re.compile(r"[^\w\s'.\-]")

# A full stop that is NOT between two digits ("15.2" keeps its dot).
NON_DECIMAL_DOT_PATTERN = re.compile(r"(?<!\d)\.|\.(?!\d)")

# A hyphen or apostrophe that is not inside a word
# ("wi-fi" and "don't" are kept, " - " and quotes like 'this' are removed).
LOOSE_PUNCTUATION_PATTERN = re.compile(r"(?<!\w)['\-]|['\-](?!\w)")

# One or more whitespace characters (spaces, tabs, real line breaks).
WHITESPACE_PATTERN = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _is_missing(value):
    """Return True if a value is None, NaN or pandas' missing marker (pd.NA)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # pd.isna() on a list or array returns many values, not one.
        # Such objects are not "missing", so we answer False.
        return False


def _to_text(value):
    """Convert any input into a string. Missing values become an empty string."""
    if _is_missing(value):
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def clean_text(text):
    """
    Clean a single customer support ticket text.

    The same function is used for training data and for new tickets in the
    Streamlit app, so both models always receive text in the same format.

    Steps (in order):
        1.  Missing values (None, NaN) become an empty string; other types
            (numbers, bytes) are converted to text.
        2.  Literal "\\n", "\\r", "\\t" sequences are replaced with a space.
        3.  HTML <br> tags are replaced with a space.
        4.  Privacy placeholders (<tel_num>, <acc_num>, <name>, [Your Name], ...)
            are removed.
        5.  URLs and e-mail addresses are removed.
        6.  Curly apostrophes (’) are changed to straight ones (').
        7.  Text is converted to lowercase.
        8.  Special symbols are replaced with a space; letters (including
            German characters), digits, in-word hyphens/apostrophes and
            decimal points are kept.
        9.  Repeated spaces and line breaks are collapsed into one space,
            and leading/trailing spaces are removed.

    Parameters
    ----------
    text : any
        The text to clean. Usually a string, but any type is accepted.

    Returns
    -------
    str
        The cleaned text. Returns "" if the input is missing or contains
        nothing meaningful.

    Examples
    --------
    >>> clean_text("Dear Team,\\\\n\\\\nMy laptop WON'T start!!")
    "dear team my laptop won't start"
    >>> clean_text(None)
    ''
    """
    text = _to_text(text)
    if not text:
        return ""

    # Formatting artefacts -> space (so neighbouring words do not stick together)
    text = LITERAL_ESCAPES_PATTERN.sub(" ", text)
    text = HTML_BREAK_PATTERN.sub(" ", text)

    # Information that does not help classification -> removed
    text = PLACEHOLDER_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)

    # Consistent format
    text = text.replace("’", "'").replace("‘", "'")
    text = text.lower()

    # Symbols -> space, while keeping meaningful characters
    text = SPECIAL_CHARS_PATTERN.sub(" ", text)
    text = NON_DECIMAL_DOT_PATTERN.sub(" ", text)
    text = LOOSE_PUNCTUATION_PATTERN.sub(" ", text)

    # Whitespace normalisation
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def combine_text_columns(df, columns=DEFAULT_TEXT_COLUMNS, separator=" "):
    """
    Join several text columns into one string per row.

    Missing values are treated as empty strings, so a ticket without a
    subject still keeps its body (no rows are dropped).

    Parameters
    ----------
    df : pandas.DataFrame
        The dataset.
    columns : str or list of str
        Column name(s) to combine, e.g. ("subject", "body").
    separator : str
        Text placed between the columns (a single space by default).

    Returns
    -------
    pandas.Series
        One combined string per row, with outer spaces removed.
    """
    if isinstance(columns, str):
        columns = [columns]
    columns = list(columns)

    # For each row, convert every chosen column to text and join them.
    # (Building plain Python strings also works for an empty DataFrame.)
    combined = [
        separator.join(_to_text(value) for value in row).strip()
        for row in df[columns].itertuples(index=False, name=None)
    ]
    return pd.Series(combined, index=df.index, dtype=object)


def preprocess_data(df, text_columns=DEFAULT_TEXT_COLUMNS):
    """
    Prepare a ticket dataset for machine learning.

    The input DataFrame is NOT changed. A copy is returned that contains
    all original columns (including the target "queue") plus:
        - ticket_text : the text columns joined together (uncleaned)
        - clean_text  : the cleaned text, ready for TF-IDF and the models

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset with the ticket text columns (e.g. Member 1's
        english_tickets.csv).
    text_columns : str or list of str
        Column(s) containing ticket text. Default: ("subject", "body").
        A single column name such as "body" is also accepted.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame with the same rows plus the two new columns.

    Raises
    ------
    TypeError
        If df is not a pandas DataFrame.
    ValueError
        If no text columns are given or a text column does not exist.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    if isinstance(text_columns, str):
        text_columns = [text_columns]
    text_columns = list(text_columns)
    if not text_columns:
        raise ValueError("At least one text column must be provided.")

    missing_columns = [col for col in text_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Text column(s) not found in the dataset: {missing_columns}")

    if TARGET_COLUMN not in df.columns:
        logger.warning(
            "Target column '%s' not found. This is fine for new tickets, "
            "but training data needs it.", TARGET_COLUMN
        )

    logger.info("Preprocessing %d rows using text column(s): %s",
                len(df), text_columns)
    for column in text_columns:
        missing = int(df[column].isna().sum())
        if missing:
            logger.info("Column '%s' has %d missing values -> treated as empty text.",
                        column, missing)

    # Work on a copy so the caller's DataFrame stays unchanged.
    processed = df.copy()
    processed[COMBINED_COLUMN] = combine_text_columns(processed, text_columns)
    processed[CLEAN_COLUMN] = processed[COMBINED_COLUMN].map(clean_text)

    empty_rows = int((processed[CLEAN_COLUMN] == "").sum())
    if empty_rows:
        logger.warning("%d rows have empty clean_text after preprocessing.", empty_rows)

    logger.info("Preprocessing finished: %d rows, %d columns.",
                processed.shape[0], processed.shape[1])
    return processed


def save_processed_data(df, output_path=DEFAULT_OUTPUT_PATH):
    """
    Save a processed DataFrame to CSV (creating the folder if needed).

    Parameters
    ----------
    df : pandas.DataFrame
        The processed dataset.
    output_path : str or Path
        Where to save the CSV file.

    Returns
    -------
    Path
        The path of the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved processed data to %s", output_path)
    return output_path


def run_preprocessing(input_path=DEFAULT_INPUT_PATH, output_path=DEFAULT_OUTPUT_PATH,
                      text_columns=DEFAULT_TEXT_COLUMNS):
    """
    Full preprocessing step: load -> preprocess -> save.

    Uses Member 1's load_dataset() so loading behaves the same way across
    the project. The input file is only read, never modified.

    Parameters
    ----------
    input_path : str or Path
        CSV file to read (default: Data/processed/english_tickets.csv).
    output_path : str or Path
        CSV file to write (default: Data/processed/cleaned_tickets.csv).
    text_columns : str or list of str
        Column(s) containing ticket text.

    Returns
    -------
    pandas.DataFrame
        The processed dataset.

    Raises
    ------
    ValueError
        If the output path is the same as the input path (this would
        overwrite the original data).
    """
    # Imported here so clean_text() can be used without the data loader.
    from src.data_loader import load_dataset

    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input path; "
                         "the original dataset must not be overwritten.")

    logger.info("Loading dataset from %s", input_path)
    df = load_dataset(str(input_path))

    processed = preprocess_data(df, text_columns)
    save_processed_data(processed, output_path)
    return processed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        result = run_preprocessing()
        print(result[[COMBINED_COLUMN, CLEAN_COLUMN, TARGET_COLUMN]].head())
    except (FileNotFoundError, ValueError) as error:
        logger.error("Preprocessing failed: %s", error)
        raise SystemExit(1)
