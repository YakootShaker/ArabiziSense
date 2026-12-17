"""Helper CLI for preparing, validating, and scoring the team's self-annotated dataset."""

import argparse
import csv
import re
from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
SELF_DIR = ROOT / "data" / "self_annotated"

VALID_LANGS = {"Arabic", "English", "Other"}
VALID_SENTIMENTS = {"positive", "neutral", "negative"}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"@\w+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-()]{7,}\d)\b")
TOKEN_RE = re.compile(r"\d+:\d+|\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)


def anonymize_text(text: str) -> str:
    """Strip URLs, @handles, emails, and phone numbers from raw public text."""
    text = URL_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = PHONE_RE.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Split text into word and punctuation tokens."""
    return TOKEN_RE.findall(text)


def load_raw_posts(raw_path: Path) -> list[tuple[str, str]]:
    """Read raw posts from text file (either 'source<TAB>text' or plain text per line)."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw posts file not found: {raw_path}\n"
            "Create it with one anonymized public post per line (or 'source<TAB>text')."
        )
    rows: list[tuple[str, str]] = []
    for raw_line in raw_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            source, text = line.split("\t", 1)
        else:
            source, text = "public_social", line
        cleaned = anonymize_text(text)
        if cleaned:
            rows.append((source.strip() or "public_social", cleaned))
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write rows to UTF-8-SIG CSV."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cmd_prepare(raw_file: Path) -> None:
    """Generate annotator 1 & 2 CSV sheets from raw public posts."""
    posts = load_raw_posts(raw_file)
    if not posts:
        raise ValueError(f"No valid posts found in {raw_file}.")

    sent_rows, tok_rows = [], []
    for idx, (source, text) in enumerate(posts, start=1):
        sent_rows.append({"id": idx, "text": text, "sentiment": "", "source": source})
        for tok_idx, tok in enumerate(tokenize(text)):
            tok_rows.append({
                "id": idx,
                "token_index": tok_idx,
                "token": tok,
                "lang": "",
                "normalized": "",
            })

    sent_cols = ["id", "text", "sentiment", "source"]
    tok_cols = ["id", "token_index", "token", "lang", "normalized"]
    for suffix in ("ann1", "ann2"):
        write_csv(SELF_DIR / f"sentences_{suffix}.csv", sent_cols, sent_rows)
        write_csv(SELF_DIR / f"tokens_{suffix}.csv", tok_cols, tok_rows)

    print(f"Prepared {len(sent_rows)} sentences and {len(tok_rows)} tokens for ann1 & ann2 in {SELF_DIR}")


def validate_labels(df: pd.DataFrame, col: str, allowed: set[str], name: str) -> pd.Series:
    """Validate non-empty labels belong to allowed set."""
    vals = df[col].astype(str).str.strip()
    if col == "sentiment":
        vals = vals.str.lower()
    missing = vals.eq("") | df[col].isna()
    if missing.any():
        raise ValueError(f"{name}: {int(missing.sum())} missing '{col}' values.")
    bad = sorted(set(vals) - allowed)
    if bad:
        raise ValueError(f"{name}: invalid '{col}' labels {bad}. Allowed: {sorted(allowed)}")
    return vals


def cmd_validate_iaa() -> None:
    """Validate both annotators' sheets and compute Cohen's kappa."""
    s1 = pd.read_csv(SELF_DIR / "sentences_ann1.csv", encoding="utf-8-sig", keep_default_na=False)
    s2 = pd.read_csv(SELF_DIR / "sentences_ann2.csv", encoding="utf-8-sig", keep_default_na=False)
    t1 = pd.read_csv(SELF_DIR / "tokens_ann1.csv", encoding="utf-8-sig", keep_default_na=False)
    t2 = pd.read_csv(SELF_DIR / "tokens_ann2.csv", encoding="utf-8-sig", keep_default_na=False)

    if list(s1["id"]) != list(s2["id"]) or list(t1[["id", "token_index"]].itertuples(index=False)) != list(t2[["id", "token_index"]].itertuples(index=False)):
        raise ValueError("Annotator 1 and Annotator 2 files are misaligned by id/token_index.")

    y_sent1 = validate_labels(s1, "sentiment", VALID_SENTIMENTS, "sentences_ann1.csv")
    y_sent2 = validate_labels(s2, "sentiment", VALID_SENTIMENTS, "sentences_ann2.csv")
    y_lang1 = validate_labels(t1, "lang", VALID_LANGS, "tokens_ann1.csv")
    y_lang2 = validate_labels(t2, "lang", VALID_LANGS, "tokens_ann2.csv")

    sent_kappa = cohen_kappa_score(y_sent1, y_sent2)
    lang_kappa = cohen_kappa_score(y_lang1, y_lang2)

    print(f"Sentences: {len(s1)} | Sentiment agreement: {(y_sent1 == y_sent2).mean():.3f} | Cohen's kappa: {sent_kappa:.4f}")
    print(f"Tokens:    {len(t1)} | LID agreement:       {(y_lang1 == y_lang2).mean():.3f} | Cohen's kappa: {lang_kappa:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate Option 1 self-annotated data.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare", help="Tokenize raw_posts.txt into ann1 & ann2 annotation CSVs.")
    p_prep.add_argument("--raw", type=Path, default=SELF_DIR / "raw_posts.txt")
    sub.add_parser("validate-iaa", help="Validate ann1 & ann2 CSVs and compute Cohen's kappa.")
    args = parser.parse_args()

    if args.cmd == "prepare":
        cmd_prepare(args.raw)
    elif args.cmd == "validate-iaa":
        cmd_validate_iaa()


if __name__ == "__main__":
    main()
