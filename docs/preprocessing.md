# Text Preprocessing & Data Transformation (Member 2)

Module: `src/preprocessing.py` · Tests: `tests/test_preprocessing.py`
Input: `Data/processed/english_tickets.csv` (Member 1) · Output: `Data/processed/cleaned_tickets.csv`

## 1. What is text preprocessing?

Machine learning models cannot read raw text the way people do. Ticket text
contains formatting leftovers, inconsistent capitalisation, symbols and
anonymisation markers. Text preprocessing converts this raw text into a
clean, consistent format, so that the same word always looks the same
(for example, `Refund`, `REFUND` and `refund!!` all become `refund`) and the
model learns from the words that describe the customer's problem.

## 2. Input data and design decisions

The English dataset prepared by Member 1 has 16,338 tickets and 16 columns.

| Column | Role in this step |
|---|---|
| `subject` | Ticket title. Combined into the model input. Missing in 2,607 rows (16%). |
| `body` | Ticket message. Combined into the model input. Never missing. |
| `queue` | **Target label** (10 support categories). Kept unchanged. |
| `answer`, `type`, `priority`, `tag_1`–`tag_8` | Kept in the file but **not used as input**. They are written by support staff after the ticket arrives, so using them would leak information the model cannot have for a new ticket. |

The cleaning steps were chosen after measuring the real data:

| Finding in the dataset | Rows affected | Decision |
|---|---|---|
| Literal `\n` characters instead of real line breaks | 740 (4.5%) | Replace with a space |
| HTML `<br>` tags | 341 (2.1%) | Replace with a space |
| Privacy placeholders `<tel_num>`, `<acc_num>`, `<name>`, `[Your Name]` | ~300 | Remove |
| URLs / e-mail addresses | 0 | Removed anyway, since users may type them in the Streamlit app |
| Product names and versions with numbers (`macOS 15`, `ISO 27001`) | ~1,570 | Keep |
| German product names (`Smart-CPAP-Gerät`) | 56 | Keep letters such as ä, ö, ü, ß |
| Duplicate tickets | 0 | Nothing to do |

## 3. Cleaning steps and why each is needed

`clean_text()` applies these steps in order:

1. **Handle missing or unexpected values.** `None`/`NaN` become `""`. Numbers and bytes are converted to text, so the function never crashes.
2. **Replace literal `\n` and `<br>` with spaces.** These are formatting leftovers, not words. A space (rather than nothing) stops words from being glued together (`Hello\nWorld` becomes `hello world`, not `hellonworld`).
3. **Remove privacy placeholders.** `<tel_num>` and similar markers were inserted to hide personal data. They appear in every category, so they say nothing about the category.
4. **Remove URLs and e-mail addresses.** These are unique strings that do not repeat across tickets and would only add noise.
5. **Lowercase.** `Printer` and `printer` should count as the same word.
6. **Remove special symbols carefully.** Symbols such as `! ? , ( ) / $ %` are replaced with spaces. The step keeps:
   * letters, including German letters,
   * digits and decimal numbers (`2.5`, `49.99`),
   * hyphens inside words (`wi-fi`, `real-time`),
   * apostrophes inside words, so negations survive (`doesn't`, `can't`).
7. **Normalise whitespace.** Repeated spaces, tabs and line breaks become one space, and leading/trailing spaces are removed.

**What is deliberately *not* done:**

* **No stopword removal.** Words like `not` and `no` change the meaning of a ticket.
* **No stemming or lemmatisation.** TF-IDF already works well on full words, and these steps can merge words with different meanings.
* **No dropped rows.** A ticket without a subject still has a body.

**Data leakage:** each ticket is cleaned on its own, using fixed rules. Nothing is learned from the dataset, so cleaning before the train/test split is safe. The TF-IDF vectoriser (which *does* learn a vocabulary) must be fitted on the training split only, by the model developers.

## 4. Results

* 16,338 rows in, 16,338 rows out. All 16 original columns are unchanged, including `queue`.
* Two new columns: `ticket_text` (subject + body) and `clean_text` (model input).
* After cleaning: 0 literal `\n`, 0 `<br>` tags, 0 placeholders, 0 uppercase letters, 0 empty texts.
* Average length: 58.8 words per ticket.
* 77 automated tests pass (`python -m pytest tests/ -v`).

### Before-and-after examples (real tickets from the dataset)

| # | What it shows | Original text (`ticket_text`) | Processed text (`clean_text`) |
|---|---|---|---|
| 1 | Literal `\n` | Inquiry About Product Details Dear Customer Support,\n\nI am seeking comprehensive information about your product range. … Your assistance is greatly appreciated.\n\nThanks a lot. | inquiry about product details dear customer support i am seeking comprehensive information about your product range … your assistance is greatly appreciated thanks a lot |
| 2 | `<br>` tags | Request for Support with Digital Campaign Customer Support,&lt;br&gt;Our recent digital campaign for the marketing agency has underperformed, … inadequate content.&lt;br&gt; | request for support with digital campaign customer support our recent digital campaign for the marketing agency has underperformed … inadequate content |
| 3 | Privacy placeholder | … Please let me know a suitable time to reach me at &lt;tel_num&gt;. | … please let me know a suitable time to reach me at |
| 4 | Numbers and hyphens kept | Security Recommendations Can you offer instructions on … Smart-Thermometer data with EMR/PACS platforms to guarantee adherence to HIPAA, GDPR, and ISO 27001 standards? | security recommendations can you offer instructions on … smart-thermometer data with emr pacs platforms to guarantee adherence to hipaa gdpr and iso 27001 standards |
| 5 | German characters kept | Patient Data Security Could you please provide detailed security protocols … for the Smart-CPAP-Gerät? | patient data security could you please provide detailed security protocols … for the smart-cpap-gerät |
| 6 | Missing subject (body only) | Can you offer assistance with integrating scalable SaaS project management software into Express.js and iOS platforms? | can you offer assistance with integrating scalable saas project management software into express js and ios platforms |
| 7 | Negation kept | … Despite attempting to modify the targeting budget, we haven't seen any improvement. | … despite attempting to modify the targeting budget we haven't seen any improvement |

## 5. How to use the module

Run all commands from the project root folder.

**Create the cleaned dataset:**

```bash
python -m src.preprocessing
```

**Run the tests:**

```bash
python -m pytest tests/ -v
```

**Use in Python code (models, notebook, Streamlit):**

```python
import pandas as pd
from src.preprocessing import clean_text, preprocess_data, TFIDF_TOKEN_PATTERN

# Option A - use the ready-made file
df = pd.read_csv("Data/processed/cleaned_tickets.csv", keep_default_na=False)

# Option B - preprocess a DataFrame yourself
df = preprocess_data(pd.read_csv("Data/processed/english_tickets.csv"))

X = df["clean_text"]    # model input
y = df["queue"]         # target label
```

In the notebook (which runs from the `notebooks/` folder), add the project
root to the path first:

```python
import sys; sys.path.append("..")
from src.preprocessing import clean_text, preprocess_data
```

## 6. Connection to the machine learning models

```
english_tickets.csv ──► preprocess_data() ──► cleaned_tickets.csv
   (Member 1)              (Member 2)          clean_text + queue
                                                      │
                          train/test split ◄──────────┘
                                 │
           TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN)
                    fit on TRAIN data only
                    ┌────────────┴────────────┐
              Naive Bayes            Logistic Regression
                    └────────────┬────────────┘
   Streamlit: user text ──► clean_text() ──► same vectorizer ──► prediction
```

Rules for the model developers and the Streamlit developer:

1. **Both models use the same input:** `X = df["clean_text"]`, `y = df["queue"]`.
   Do not use `answer`, `type`, `priority` or the `tag_*` columns as features.
2. **Use the shared token pattern:**
   `TfidfVectorizer(token_pattern=TFIDF_TOKEN_PATTERN)`. Scikit-learn's default
   pattern splits `doesn't` into `doesn`, `wi-fi` into `wi` + `fi`, and drops
   `2.5`, which undoes part of the cleaning.
3. **Fit TF-IDF on the training split only**, then call `.transform()` on the test split.
4. **Streamlit must call `clean_text()`** on the user's text before calling
   the saved vectorizer and model. New input is then cleaned exactly like the
   training data. If the app has separate subject and body boxes, join them
   with a space first, as `preprocess_data()` does.
5. When reading `cleaned_tickets.csv`, pass `keep_default_na=False` so
   text is never turned into `NaN`.

## 7. Limitations

* Rules are written for this dataset's English tickets. Other formatting
  (other HTML tags, emojis) is reduced to plain words or removed.
* Dots inside names that are not numbers are split (`Express.js` becomes `express js`).
* Some labels in the dataset look inconsistent (for example, product-information
  requests labelled "Returns and Exchanges"). Preprocessing cannot fix noisy
  labels, and this will limit model accuracy.
