from collections import Counter
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as parquet

KEYS = ['search_id', 'item_id']
TEXT = ['query', 'title']
CAT = ['category', 'location_id']
RE_TOKEN = re.compile(r'[^\W\d_]+|\d+', re.UNICODE)


def read(data_dir, stem):
    t = csv.read_csv(data_dir / f'{stem}.csv.gz', convert_options=csv.ConvertOptions(
        column_types={k: pa.string() for k in KEYS + TEXT}))
    t = t.take(pc.sort_indices(t, sort_keys=[(k, 'ascending') for k in KEYS]))
    print(stem, t.shape, flush=True)
    return t


def encode(column):
    encoded = pc.dictionary_encode(column.combine_chunks())
    return encoded.indices.to_numpy(zero_copy_only=False).astype('int32'), encoded.dictionary


def tokens(text):
    return RE_TOKEN.findall(text.lower().replace('ё', 'е').replace('[скрыто]', ''))


def stem(token):
    return token[:5] if len(token) > 5 and not token.isdecimal() else token


def text_features(query, title):
    qi, qv = encode(query)
    ti, tv = encode(title)
    print(f'Text dictionaries: {len(qv)} queries, {len(tv)} titles', flush=True)
    queries = []
    for line in qv.to_pylist():
        seq = tokens(line)
        words = frozenset(seq)
        queries.append((seq, words, frozenset(map(stem, words)), frozenset(w for w in words if w.isdecimal()), ' '.join(seq)))
    titles = []
    freq = Counter()
    for line in tv.to_pylist():
        seq = tokens(line)
        words = frozenset(seq)
        roots = frozenset(map(stem, words))
        titles.append((len(seq), words, roots, frozenset(w for w in words if w.isdecimal()), ' ' + ' '.join(seq) + ' '))
        freq.update(roots)
    idf = {word: np.log1p(len(titles) / (count + 1)) for word, count in freq.items()}
    texts = np.full((len(qi), 14), np.nan, dtype='float32')
    for i, (q, t) in enumerate(zip(qi, ti)):
        qseq, qw, qr, qn, qs = queries[q]
        tl, tw, tr, tn, ts = titles[t]
        if not qw or not tw:
            texts[i, :2] = len(qseq), tl
            continue
        inter = qw & tw
        roots = qr & tr
        wm = sum(idf.get(word, 0) for word in roots)
        qmass = sum(idf.get(word, 12) for word in qr)
        tmass = sum(idf[word] for word in tr)
        texts[i] = (len(qseq), tl, len(inter), len(inter)/len(qw), len(inter)/len(tw),
                    len(roots), len(roots)/len(qr), len(roots)/len(tr),
                    wm/qmass, wm/tmass, len(qn & tn), len(qn - tn),
                    qs != '' and (' ' + qs + ' ') in ts, len(qr - tr))
    names = ['query_length','title_length','exact_terms','exact_recall','exact_precision',
             'prefix_terms','prefix_recall','prefix_precision','idf_recall','idf_precision',
             'matched_numbers','missing_numbers','exact_phrase','unmatched_prefix_terms']
    return qi, pd.DataFrame(texts, columns=names)


def prepare(data_dir, work_dir):
    train, test = read(data_dir, 'train'), read(data_dir, 'test')
    ntrain = len(train)
    target = train['target'].to_numpy().astype('int8')
    data = pa.concat_tables([train.drop(['target']), test])
    search, _ = encode(data['search_id'])
    item, _ = encode(data['item_id'])
    if len(np.unique(search[:ntrain])) + len(np.unique(search[ntrain:])) != search.max() + 1:
        raise ValueError('Search IDs overlap across splits')
    if np.any((np.diff(search) == 0) & (np.diff(item) == 0)):
        raise ValueError('Duplicate search/item pairs')
    parquet.write_table(test.select(KEYS), work_dir / 'test_keys.parquet')
    day = data['day'].to_numpy().astype('int8')
    frame = data.drop(KEYS+TEXT+['day']).to_pandas().astype('float32')
    qi, tf = text_features(data['query'], data['title'])
    del data, train, test
    frame = pd.concat([frame, tf], axis=1, copy=False)
    group = frame.groupby(search, sort=False)
    frame['candidate_count'] = group['pctr'].transform('size').astype('float32')
    frame['price'] = np.log1p(frame['price'].where(frame['price'] >= 0))
    frame['item_age_days'] = np.log1p(frame['item_age_days'].where(frame['item_age_days'] >= 0))
    for f in ['pctr', 'price', 'item_age_days', 'user_item_views_7d', 'user_logcat_views_7d',
              'exact_recall', 'idf_recall', 'idf_precision', 'user_logcat_view_share_7d']:
        frame[f+'_rank'] = group[f].rank(method='average', pct=True).astype('float32')
        frame[f+'_relative_mean'] = (frame[f] - group[f].transform('mean')).astype('float32')
        if f in ['pctr', 'price', 'idf_recall']:
            frame[f+'_max_delta'] = (frame[f] - group[f].transform('max')).astype('float32')
            frame[f+'_group_mean'] = group[f].transform('mean').astype('float32')
        if f in ['pctr', 'price']:
            frame[f+'_group_std'] = group[f].transform('std').astype('float32')
    frame['location_share'] = frame.groupby([search,frame.location_id],sort=False)['pctr'].transform('size').astype('float32') / frame.candidate_count
    frame['match_price'] = frame['price'] - group['price'].transform('median')
    frame['location_frequency'] = frame.groupby('location_id',sort=False)['pctr'].transform('size').astype('float32')
    qitem = pd.factorize(pd.MultiIndex.from_arrays([qi,item]),sort=False)[0].astype('int32')
    qlocation = pd.factorize(pd.MultiIndex.from_arrays([qi,frame.location_id]),sort=False)[0].astype('int32')
    catloc = pd.factorize(pd.MultiIndex.from_arrays([frame.category,frame.location_id]),sort=False)[0].astype('int32')
    catqid = pd.factorize(pd.MultiIndex.from_arrays([frame.category,qi]),sort=False)[0].astype('int32')
    np.savez(work_dir / 'keys.npz', search=search, item=item, day=day, target=target,
             query=qi, qitem=qitem, qlocation=qlocation, catloc=catloc, catqid=catqid)
    print('Features:',frame.shape,flush=True)
    frame.to_parquet(work_dir / 'features.parquet',index=False)
    print('Features saved',flush=True)
