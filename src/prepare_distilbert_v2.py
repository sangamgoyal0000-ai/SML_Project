"""Build conservative v2 article splits without modifying existing data or model.
Place in src/ and run from the project root. Requires existing data_prep.py.
"""
import hashlib
import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd
from cleaning import clean_text
from data_prep import load_isot, load_welfake, infer_welfake_fake_label, apply_welfake_label

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'
OLD = ROOT / 'data' / 'processed'
NEW = ROOT / 'data' / 'processed_v2'
SPLITS = ('test', 'val', 'train')  # preserve holdouts; never move a holdout into training


def normalize(text):
    return ' '.join(re.findall(r'\w+', str(text).casefold()))


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


# Strip narrow, recognizable formatting markers only, not arbitrary source mentions.
WIRE_PREFIX = re.compile(r'^\s*(?:[A-Z][A-Z .\-/,]{0,75}\s*)?\((?:Reuters|AP|AFP)\)\s*[-–—:]?\s*', re.I)
END_MARKER = re.compile(r'\s*(?:Reporting by|Editing by|Additional reporting by)\s+[^\n]{1,250}\s*$', re.I)
HEADLINE_MARKER = re.compile(r'^\s*(?:BREAKING(?: NEWS)?|EXCLUSIVE)\s*[:!\-–—]+\s*', re.I)


def clean_article(title, body):
    body = WIRE_PREFIX.sub('', str(body), count=1)
    # Do not strip quotes, numbers, negation, or source names in the article itself.
    body = END_MARKER.sub('', body)
    title = HEADLINE_MARKER.sub('', str(title), count=1)
    body = str(clean_text(body))
    content = str(clean_text(title + '. ' + body))
    return content, body


def body_keys(body):
    words = normalize(body).split()
    keys = [('body', digest(' '.join(words)))]
    # Conservative near-duplicate heuristic: identical first 80 body words.
    # Not a general semantic near-duplicate detector.
    if len(words) >= 80:
        keys.append(('prefix80', digest(' '.join(words[:80]))))
    return keys


class Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[b] = a


def deduplicate(rows):
    groups = Groups(len(rows))
    seen = {}
    for i, row in enumerate(rows):
        keys = body_keys(row['body']) + [('content', digest(normalize(row['content'])))]
        for key in keys:
            if key in seen:
                groups.join(i, seen[key])
            else:
                seen[key] = i
    labels = {}
    for i, row in enumerate(rows):
        labels.setdefault(groups.root(i), set()).add(row['label'])
    keep = set()
    result = {s: [] for s in SPLITS}
    stats = Counter()
    # rows are in test -> val -> train priority order
    for i, row in enumerate(rows):
        g = groups.root(i)
        if len(labels[g]) > 1:
            stats['conflicting_group_rows_removed'] += 1
        elif g in keep:
            stats['duplicate_group_rows_removed'] += 1
        else:
            keep.add(g)
            result[row['split']].append(row)
    return result, dict(stats)


def main():
    print('Preparing v2 splits; original files remain unchanged.', flush=True)
    old = {}
    wanted = set()
    for split in SPLITS:
        frame = pd.read_csv(OLD / f'{split}.csv').dropna(subset=['content', 'label', 'source'])
        frame['label'] = frame.label.astype(int)
        if not set(frame.label).issubset({0, 1}):
            raise ValueError(f'Invalid labels in {split}')
        old[split] = frame
        wanted.update((digest(str(x.content)), int(x.label), str(x.source)) for x in frame.itertuples(index=False))
        print(f'Original {split}: {len(frame)}', flush=True)

    isot = load_isot(str(RAW))
    wel = load_welfake(str(RAW))
    fake_label, overlap, agreement = infer_welfake_fake_label(wel, isot)
    print(f'WELFake label audit: raw FAKE={fake_label}, overlap={overlap}, agreement={agreement}', flush=True)
    if fake_label not in (0, 1):
        raise RuntimeError('WELFake label mapping inconclusive; no files written.')
    wel = apply_welfake_label(wel, fake_label)

    # Reconstruct the exact old cleaned representation, so new splits retain old membership.
    # Multiple raw matches with different cleaned bodies are excluded as ambiguous.
    matched = {}
    ambiguous = set()
    for frame in (isot, wel):
        for x in frame.itertuples(index=False):
            title, body = str(x.title), str(x.text)
            old_content = str(clean_text(title + '. ' + body))
            key = (digest(old_content), int(x.label), str(x.source))
            if key not in wanted:
                continue
            content, body_clean = clean_article(title, body)
            if key in matched and normalize(matched[key][1]) != normalize(body_clean):
                ambiguous.add(key)
            else:
                matched[key] = (content, body_clean)
        print(f'Raw reconstruction progress: {len(matched)} matches', flush=True)

    rows = []
    report = {'original_counts': {}, 'matched_counts': {}, 'eligible_counts': {}}
    for split in SPLITS:
        frame = old[split]
        report['original_counts'][split] = len(frame)
        found = eligible = 0
        for x in frame.itertuples(index=False):
            key = (digest(str(x.content)), int(x.label), str(x.source))
            if key not in matched or key in ambiguous:
                continue
            found += 1
            content, body = matched[key]
            if len(normalize(body).split()) < 30:
                continue
            eligible += 1
            rows.append({'split': split, 'content': content, 'body': body,
                         'original_content': str(x.content), 'label': int(x.label), 'source': str(x.source)})
        report['matched_counts'][split] = found
        report['eligible_counts'][split] = eligible
        print(f'{split}: matched {found}/{len(frame)}, eligible {eligible}', flush=True)
        if found < 0.90 * len(frame):
            raise RuntimeError(f'Less than 90% of {split} reconstructed. Check cleaning/data versions. No v2 files written.')

    result, stats = deduplicate(rows)
    report.update(stats)
    report['ambiguous_raw_keys'] = len(ambiguous)
    report['final_counts'] = {}
    output = {}
    all_keys = set()
    for split in SPLITS:
        frame = pd.DataFrame(result[split])
        if frame.empty or set(frame.label) != {0, 1}:
            raise RuntimeError(f'Insufficient classes in {split}; no v2 files written.')
        keys = {k for r in result[split] for k in body_keys(r['body']) + [('content', digest(normalize(r['content'])))]}
        if all_keys.intersection(keys):
            raise AssertionError('Cross-split body/content key overlap')
        all_keys.update(keys)
        report['final_counts'][split] = len(frame)
        print(f'Final {split}: {len(frame)}', flush=True)
        print(frame.groupby(['source', 'label']).size().unstack(fill_value=0), flush=True)
        output[split] = frame[['content', 'label', 'source', 'original_content']]

    NEW.mkdir(parents=True, exist_ok=True)
    for split, frame in output.items():
        frame.to_csv(NEW / f'{split}.csv', index=False)
    report['cross_split_key_overlap'] = 0
    report['label_mapping'] = {'0': 'REAL', '1': 'FAKE'}
    (NEW / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    print('DATASET V2 READY:', NEW, flush=True)


if __name__ == '__main__':
    main()
