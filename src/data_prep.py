"""Dataset loading, merging, cleaning, auditing and splitting.
Label convention for the whole project: 1 = FAKE, 0 = REAL."""
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split

from cleaning import clean_text


# ---------------------------------------------------------------- loading
def _find(raw_dir, name):
    hits = glob.glob(os.path.join(raw_dir, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under {raw_dir}")
    return hits[0]


def load_isot(raw_dir):
    """ISOT 'Fake and Real News': Fake.csv + True.csv. We ignore 'subject' and 'date' (leakage)."""
    fake = pd.read_csv(_find(raw_dir, "Fake.csv"))
    true = pd.read_csv(_find(raw_dir, "True.csv"))
    fake["label"], true["label"] = 1, 0
    df = pd.concat([fake, true], ignore_index=True)[["title", "text", "label"]]
    df["title"] = df["title"].fillna("")
    df = df.dropna(subset=["text"]).copy()
    df["source"] = "isot"
    return df


def load_welfake(raw_dir, verbose=True):
    """WELFake. The raw 'label' is kept as-is; call apply_welfake_label() to convert.
    The file has messy quoting, so rows that cannot be parsed are skipped - we report how many survive."""
    path = _find(raw_dir, "WELFake_Dataset.csv")
    df = pd.read_csv(path, engine="python", encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")
    n_parsed = len(df)
    df = df[["title", "text", "label"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df = df.dropna(subset=["text"]).copy()
    df["title"] = df["title"].fillna("")
    df["source"] = "welfake"
    if verbose:
        print(f"WELFake: parsed {n_parsed} rows, kept {len(df)} usable rows (the full dataset has roughly 72k).")
    return df


_LIAR_COLS = ["id", "label", "statement", "subject", "speaker", "job_title", "state", "party",
              "barely_true_ct", "false_ct", "half_true_ct", "mostly_true_ct", "pants_fire_ct", "context"]
_LIAR_FAKE = {"pants-fire", "false", "barely-true"}
_LIAR_REAL = {"mostly-true", "true"}   # 'half-true' is dropped: it is neither


def load_liar(raw_dir):
    """LIAR (train/valid/test .tsv, no header). Returns binary labels, 1 = FAKE, 0 = REAL.
    Used ONLY for testing models on data they never saw."""
    frames = []
    for name in ("train.tsv", "valid.tsv", "test.tsv"):
        frames.append(pd.read_csv(_find(raw_dir, name), sep="\t", header=None, names=_LIAR_COLS, quoting=3))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["label"].isin(_LIAR_FAKE | _LIAR_REAL)].copy()
    df["label"] = df["label"].isin(_LIAR_FAKE).astype(int)
    df["content"] = df["statement"].map(clean_text)
    df["source"] = "liar"
    return df[["content", "label", "source"]].reset_index(drop=True)


# ---------------------------------------------------------------- helpers
def _key(text, n=150):
    """Fingerprint used to find duplicates / overlaps between datasets."""
    return re.sub(r"\W+", "", text.lower())[:n]


def infer_welfake_fake_label(wel, isot):
    """WELFake's documented label meaning is unreliable. WELFake and ISOT overlap, so we can
    check which raw value corresponds to ISOT's known fake articles. Returns 0, 1 or None."""
    w = pd.DataFrame({"k": wel["text"].map(clean_text).map(_key), "raw": wel["label"]})
    i = pd.DataFrame({"k": isot["text"].map(clean_text).map(_key), "lab": isot["label"]})
    m = w.merge(i.drop_duplicates("k"), on="k")
    if len(m) < 30:
        return None, len(m), None
    agree = float((m["raw"] == m["lab"]).mean())
    if agree > 0.85:
        return 1, len(m), agree       # raw 1 == fake
    if agree < 0.15:
        return 0, len(m), agree       # raw 0 == fake
    return None, len(m), agree


def apply_welfake_label(wel, fake_label):
    wel = wel.copy()
    wel["label"] = (wel["label"] == fake_label).astype(int)
    return wel


# ---------------------------------------------------------------- cleaning
def clean_and_filter(df, min_words=30):
    """Returns (clean_df, stats). Order matters: earlier frames in df win when duplicates exist."""
    df = df.copy()
    stats = {"start": len(df)}
    df["content"] = (df["title"].fillna("") + ". " + df["text"]).map(clean_text)
    df["n_words"] = df["content"].str.split().str.len()
    df = df[df["n_words"] >= min_words]
    stats["after_min_length"] = len(df)

    df["key"] = df["content"].map(_key)
    # same article carrying different labels = unreliable, drop all copies
    conflict = df.groupby("key")["label"].nunique()
    bad = conflict[conflict > 1].index
    stats["dropped_conflicting_labels"] = int(df["key"].isin(bad).sum())
    df = df[~df["key"].isin(bad)]

    df = df.drop_duplicates("key")      # also removes ISOT/WELFake overlap
    stats["after_dedupe"] = len(df)
    df = df.drop(columns=["key"]).reset_index(drop=True)
    return df, stats


# ---------------------------------------------------------------- audits
def _fit_eval(Xtr_text, ytr, Xte_text, yte, max_features=30000):
    v = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(v.fit_transform(Xtr_text), ytr)
    p = clf.predict(v.transform(Xte_text))
    return {"accuracy": round(accuracy_score(yte, p), 4), "f1": round(f1_score(yte, p), 4)}


def shortcut_audit(train, test, n_words=15, cap=20000, seed=0):
    """If a model that sees only the FIRST or LAST few words is already near-perfect,
    the dataset has formatting/source shortcuts and full-text accuracy is inflated."""
    tr = train.sample(min(cap, len(train)), random_state=seed)
    te = test.sample(min(cap // 4, len(test)), random_state=seed)
    first = lambda s: " ".join(s.split()[:n_words])
    last = lambda s: " ".join(s.split()[-n_words:])
    return {
        f"first_{n_words}_words": _fit_eval(tr.content.map(first), tr.label, te.content.map(first), te.label),
        f"last_{n_words}_words": _fit_eval(tr.content.map(last), tr.label, te.content.map(last), te.label),
    }


def cross_source_eval(df, cap=20000, seed=0):
    """Train on one source, test on the other. This is the honest generalisation number."""
    out = {}
    sources = df["source"].unique()
    for a in sources:
        for b in sources:
            if a == b:
                continue
            tr = df[df.source == a]
            te = df[df.source == b]
            tr = tr.sample(min(cap, len(tr)), random_state=seed)
            te = te.sample(min(cap, len(te)), random_state=seed)
            out[f"train_{a} -> test_{b}"] = _fit_eval(tr.content, tr.label, te.content, te.label)
    return out


# ---------------------------------------------------------------- splitting
def split_and_save(df, out_dir, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    df = df[["content", "label", "source"]].reset_index(drop=True)
    strat = df["source"] + "_" + df["label"].astype(str)
    train, temp = train_test_split(df, test_size=0.2, stratify=strat, random_state=seed)
    strat_t = temp["source"] + "_" + temp["label"].astype(str)
    val, test = train_test_split(temp, test_size=0.5, stratify=strat_t, random_state=seed)
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return train, val, test
