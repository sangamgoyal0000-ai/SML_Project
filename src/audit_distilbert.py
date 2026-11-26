"""Read-only TruthLens dataset and saved DistilBERT audit.
Place in src/ and run from the project root. No training or web requests.
"""
import argparse
import hashlib
import re
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
LABELS = [0, 1]
NAMES = ['REAL', 'FAKE']


def fingerprint(text):
    normalized = re.sub(r'[^\w]+', ' ', str(text).casefold()).strip()
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def read_split(path):
    df = pd.read_csv(path, low_memory=False)
    if not {'content', 'label'}.issubset(df.columns):
        raise ValueError(f'{path.name}: expected content and label; got {list(df.columns)}')
    before = len(df)
    df = df.dropna(subset=['content', 'label']).copy()
    df['content'] = df['content'].astype(str)
    df = df[df['content'].str.strip().ne('')].copy()
    df['label'] = pd.to_numeric(df['label'], errors='raise')
    if not df['label'].isin(LABELS).all():
        raise ValueError(f'Unexpected labels in {path.name}')
    df['label'] = df['label'].astype(int)
    if 'source' not in df:
        df['source'] = 'unknown'
    df['source'] = df['source'].fillna('unknown').astype(str)
    df['hash'] = df['content'].map(fingerprint)
    print(f'\n{path.name}: {len(df)} valid rows; {before-len(df)} dropped')
    print(pd.crosstab(df['source'], df['label']).to_string())
    print('Repeated normalized rows:', int(df['hash'].duplicated().sum()))
    print('Conflicting label hashes:', int((df.groupby('hash')['label'].nunique() > 1).sum()))
    return df


def clean_unique(df, blocked):
    conflict = df.groupby('hash')['label'].nunique()
    return df.loc[~df['hash'].isin(blocked | set(conflict[conflict > 1].index))].drop_duplicates('hash').copy()


def sample_rows(df, n):
    if len(df) <= n:
        return df.reset_index(drop=True)
    # Reproducible random sample, preserving natural distribution in expectation.
    return df.sample(n=n, random_state=SEED).reset_index(drop=True)


def read_liar_test(raw):
    paths = [raw / 'liar' / 'test.tsv', raw / 'test.tsv']
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        print('LIAR test.tsv not found; skipping short political claim benchmark.')
        return None
    df = pd.read_csv(path, sep='\t', header=None, dtype=str, quoting=3)
    if df.shape[1] < 3:
        raise ValueError('LIAR TSV needs ID, label, statement columns')
    df = df.iloc[:, 1:3].copy()
    df.columns = ['original_label', 'content']
    mapping = {'true': 0, 'mostly-true': 0, 'false': 1, 'barely-true': 1, 'pants-fire': 1}
    df['label'] = df['original_label'].str.strip().str.lower().map(mapping)
    df = df.dropna(subset=['content', 'label']).copy()
    df = df[df['content'].str.strip().ne('')].copy()
    df['label'] = df['label'].astype(int)
    df['source'] = 'liar_test'
    df['hash'] = df['content'].map(fingerprint)
    print(f'\nLIAR official test: {len(df)} mapped rows; half-true/unmapped excluded')
    return df


def evaluate(name, df, classifier):
    if df.empty:
        print(f'{name}: no eligible rows; skipped')
        return
    print(f'\n=== {name} ({len(df)} rows) ===', flush=True)
    predictions = []
    start = time.perf_counter()
    for i, text in enumerate(df['content'], 1):
        result = classifier.predict(text)
        label = str(result['prediction']).upper()
        if label not in NAMES:
            raise ValueError(f'Unexpected model prediction: {label}')
        predictions.append(NAMES.index(label))
        if i % 50 == 0:
            print(f'Processed {i}/{len(df)}', flush=True)
    print(classification_report(df['label'], predictions, labels=LABELS, target_names=NAMES, digits=4, zero_division=0))
    print('Confusion matrix (rows actual REAL/FAKE, columns predicted REAL/FAKE):')
    print(confusion_matrix(df['label'], predictions, labels=LABELS))
    for source, group in df.assign(prediction=predictions).groupby('source'):
        acc = (group['label'] == group['prediction']).mean()
        print(f'Source {source}: n={len(group)}, accuracy={acc:.4f}')
    print(f'Inference seconds: {time.perf_counter()-start:.2f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=400, help='Maximum rows per benchmark')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    processed = ROOT / 'data' / 'processed'
    print('TRUTHLENS DISTILBERT AUDIT')
    print('Project:', ROOT)
    print('This script does not change training data or saved models.')
    train = read_split(processed / 'train.csv')
    val_path = next((processed / n for n in ('val.csv', 'valid.csv', 'validation.csv') if (processed / n).is_file()), None)
    if val_path is None:
        raise FileNotFoundError('No val.csv, valid.csv or validation.csv in data/processed')
    val = read_split(val_path)
    test = read_split(processed / 'test.csv')
    tr, va, te = (set(df['hash']) for df in (train, val, test))
    print('\nExact normalized hash overlap:')
    print('Train / validation:', len(tr & va))
    print('Train / test:', len(tr & te))
    print('Validation / test:', len(va & te))
    print('Zero overlap does not rule out near duplicates, shared publishers or topic leakage.')
    clean_test = clean_unique(test, tr | va)
    print('Eligible article test rows:', len(clean_test))
    print('Warning: the saved model must have been trained on these exact splits for this to be held out.')
    liar = read_liar_test(ROOT / 'data' / 'raw')
    if liar is not None:
        liar = clean_unique(liar, tr | va | te)
    # Use the existing runtime inference path, not a separate tokenizer configuration.
    from models import TruthLensModels
    classifier = TruthLensModels().distilbert
    article_sample = sample_rows(clean_test, args.samples)
    evaluate('Article test sample', article_sample, classifier)
    # Same rows, truncated to test sensitivity to dataset shortcuts.
    prefix = article_sample.copy()
    prefix['content'] = prefix['content'].map(lambda t: ' '.join(t.split()[:15]))
    evaluate('Same articles, first 15 words only (diagnostic)', prefix, classifier)
    if liar is not None:
        evaluate('LIAR binary-mapped short political claims', sample_rows(liar, args.samples), classifier)
    print('\nLIAR uses a simplified binary mapping, not the original six-class task.')
    print('Scores are classification results, not evidence-based factual accuracy.')
    print('AUDIT COMPLETED')


if __name__ == '__main__':
    main()
