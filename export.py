import csv
import hashlib
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

KEYS = ['search_id', 'item_id']
COLUMNS = [*KEYS, 'score']

def export_predictions(work_dir, template_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    expected = pd.read_csv(template_path, usecols=KEYS,
                           dtype={k:'string' for k in KEYS}, keep_default_na=False)
    candidates = pd.read_parquet(work_dir / 'test_keys.parquet').astype({k:'string' for k in KEYS})
    candidates['score'] = np.load(work_dir / 'scores.npy')
    if len(candidates) != len(expected):
        raise ValueError('Test and template have different lengths')
    merged = expected.merge(candidates, on=KEYS, how='left', validate='one_to_one', sort=False)
    if not np.isfinite(merged.score.to_numpy()).all():
        raise ValueError('Missing or non-finite score')
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.submission-',
                                     suffix='.csv', delete=False) as handle:
        temp = Path(handle.name)
    try:
        merged.to_csv(temp, columns=COLUMNS, index=False, float_format='%.17g')
        with temp.open(newline='') as actual, template_path.open(newline='') as sample:
            rows, template_rows = csv.reader(actual), csv.reader(sample)
            if next(rows) != COLUMNS or next(template_rows) != COLUMNS:
                raise ValueError('Unexpected CSV header')
            count = 0
            for row, expected_row in zip(rows, template_rows, strict=True):
                if len(row) != 3 or row[:2] != expected_row[:2] or not math.isfinite(float(row[2])):
                    raise ValueError(f'Invalid CSV data on line {count+2}')
                count += 1
        if count != len(merged):
            raise ValueError('Unexpected CSV row count')
        destination.hardlink_to(temp)
    finally:
        temp.unlink()
    print(f'{destination} | rows={count} | searches={merged.search_id.nunique()} | bytes={destination.stat().st_size}')
    with destination.open('rb') as f:
        print(hashlib.file_digest(f,'sha256').hexdigest())
