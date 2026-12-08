import lightgbm as lgb
import numpy as np
import pandas as pd

DISCOUNT = 1 / np.log2(np.arange(2, 12))
CATS = ['category','location_id']
PARAMS = dict(
    learning_rate=.055, max_bin=127, num_leaves=31, min_data_in_leaf=125,
    feature_fraction=.84, lambda_l2=2, num_threads=7, verbosity=-1,
    force_col_wise=True, seed=103, ndcg_eval_at=[10],
)


def layout(search):
    start = np.flatnonzero(np.r_[True, search[1:] != search[:-1]])
    return start, np.diff(np.r_[start, len(search)]).astype('int32')


def dcg(search, target, score, start):
    # Stable ties preserve the lexicographic item order from preparation.
    permutation = np.lexsort((-score, search))
    position = np.arange(len(search)) - np.repeat(start, np.diff(np.r_[start, len(search)]))
    top = position < 10
    return np.add.reduceat(target[permutation] * np.where(top, DISCOUNT[np.minimum(position, 9)], 0.), start)


def group_norm(search, target):
    start, size = layout(search)
    ideal = dcg(search, target, target, start)
    return np.repeat(ideal, size)


def metric(search, y):
    start, _ = layout(search)
    ideal = dcg(search,y,y,start)
    valid = ideal > 0
    def calculate(pred, mask=None):
        value = dcg(search,y,pred,start)
        selected = valid if mask is None else valid & mask
        return float(np.mean(value[selected] / ideal[selected]))
    return calculate, start


def add_history(frame, codes, fit_days, days, y):
    train_day = days[:len(y)]
    pctr = frame['pctr'].to_numpy()[:len(y)]
    reference = np.isin(train_day, fit_days)
    safe_pctr = np.nan_to_num(pctr, nan=0.0)
    # Exclude each training row's day. Validation and test use only fit_days.
    for name in ['item', 'qitem', 'query', 'catloc', 'qlocation', 'catqid']:
        code = codes[name].astype('int64')
        code_train = code[:len(y)]
        n = code.max()+1
        stats = [
            np.full(len(days), np.nan, dtype='float32')
            for _ in range(5 if name in ['item','qitem','catloc'] else 3)
        ]
        for when in [*fit_days,None]:
            if when is None:
                rows = reference
                selected = np.flatnonzero(~np.isin(days,fit_days))
            else:
                rows = reference & (train_day != when)
                selected = np.flatnonzero(days == when)
            co = code_train[rows]
            batch = code[selected]
            count = np.bincount(co,minlength=n)[batch]
            click = np.bincount(co,weights=(y[rows]>0),minlength=n)[batch]
            contact = np.bincount(co,weights=(y[rows]==3),minlength=n)[batch]
            stats[0][selected] = np.log1p(count)
            stats[1][selected] = (click+.20)/(count+10)
            stats[2][selected] = (contact+.012)/(count+25)
            if len(stats) == 5:
                pred = np.bincount(co,weights=safe_pctr[rows],minlength=n)[batch]
                stats[3][selected] = (pred+1.)/(count+10)
                stats[4][selected] = (click+.20)/(pred+1.)
        for stat, arr in zip(['count','opened','contact','mean_pctr','open_over_pctr'],stats):
            frame[f'{name}_history_{stat}'] = arr


def scaled(score, search, starts):
    size = np.diff(np.r_[starts,len(search)])
    mean = np.add.reduceat(score,starts) / size
    delta = score - np.repeat(mean,size)
    std = np.sqrt(np.add.reduceat(delta**2,starts) / size)
    return delta / np.repeat(np.maximum(std, 1.e-6),size)


def combine(scores, weights, search):
    start, _ = layout(search)
    return sum(weight * scaled(score,search,start) for weight,score in zip(weights,scores) if weight)


def fit_one(kind, x, y, search, norm, *, validation=None, rounds=350, seed=103):
    parameters = dict(PARAMS,seed=seed)
    if kind == 'rank':
        parameters.update(objective='lambdarank', metric='ndcg', label_gain=[0,1,2,3],
                          lambdarank_truncation_level=13)
        train_label = y
    else:
        parameters.update(objective='poisson',metric='None', min_data_in_leaf=180)
        train_label = (y/norm).astype('float32')
    data = lgb.Dataset(x,label=train_label,group=layout(search)[1],
                       categorical_feature=CATS,free_raw_data=True)
    opt = {}
    if validation is not None:
        vx,vy,vs,vn = validation
        exact,_ = metric(vs,vy)
        lv = vy if kind=='rank' else vy / vn
        valid = lgb.Dataset(vx,label=lv,group=layout(vs)[1],reference=data)
        opt = dict(valid_sets=[valid],valid_names=['validation'],
                   callbacks=[lgb.early_stopping(38,first_metric_only=True),lgb.log_evaluation(25)])
        if kind!='rank':
            def evaluate(pred, dataset):
                return 'ndcg@10_exact',exact(pred),True
            opt['feval'] = evaluate
    return lgb.train(parameters,data,num_boost_round=rounds,**opt)


def train_and_predict(work_dir):
    data = np.load(work_dir / 'keys.npz')
    days,search,y = (data[key] for key in ['day','search','target'])
    train_mask = np.isin(days[:len(y)],[0,1,2])
    val_mask = ~train_mask
    norm = group_norm(search[:len(y)],y)
    x = pd.read_parquet(work_dir / 'features.parquet')
    print('Base features',x.shape,flush=True)
    for cat in CATS:
        x[cat] = x[cat].fillna(-1).astype('int32')
    x = x.replace([np.inf,-np.inf],np.nan)
    pctr = np.nan_to_num(x.pctr.to_numpy().astype('float64'), nan=-1.0)
    print('Train and validation positive groups:', np.count_nonzero(np.r_[True, np.diff(search[:len(y)]) != 0] & train_mask & (norm>0)), np.count_nonzero(np.r_[True, np.diff(search[:len(y)]) != 0] & val_mask & (norm>0)),flush=True)
    print('Calculate validation history',flush=True)
    add_history(x,data,[0,1,2],days,y)
    t = np.flatnonzero(train_mask & (norm>0))
    v = np.flatnonzero(val_mask & (norm>0))
    fit_x,val_x = x.iloc[t],x.iloc[v]
    fit_search,val_search = search[t],search[v]
    exact, starts = metric(val_search,y[v])
    print(f'pctr validation NDCG@10 {exact(pctr[v]):.8f}',flush=True)
    models = {}
    predictions = []
    for kind in ['rank','poisson']:
        m = fit_one(kind,fit_x,y[t],fit_search,norm[t],
                    validation=(val_x,y[v],val_search,norm[v]))
        prediction = m.predict(val_x,raw_score=True,num_threads=7)
        predictions.append(prediction)
        models[kind] = m.best_iteration or m.current_iteration()
        m.save_model(str(work_dir / f'{kind}_validation.txt'))
        print(f'{kind} round={models[kind]} exact NDCG@10 {exact(prediction):.8f}',flush=True)
    predictions.append(pctr[v])
    sets = []
    for base in [0,.10,.20,.35,.50,1.]:
        for rank_ratio in [0,.25,.5,.75,1.] if base<1 else [0.]:
            weights = ((1-base)*rank_ratio,(1-base)*(1-rank_ratio),base)
            pred = combine(predictions,weights,val_search)
            measures = [exact(pred,days[v][starts]==d) for d in (3,4)]
            sets.append((exact(pred),weights,measures))
    sets.sort(reverse=True)
    print('Best blends',sets[:10],flush=True)
    best, weights, measures = sets[0]
    simple,_,simple_days = next(row for row in sets if row[1] == (0.,0.,1.))
    print('CHOSEN',best,weights,measures, 'BASELINE',simple,simple_days,flush=True)
    del fit_x,val_x
    add_history(x,data,[0,1,2,3,4],days,y)
    f = np.flatnonzero(norm>0)
    fit_x = x.iloc[f]
    test_x = x.iloc[len(y):]
    test_search = search[len(y):]
    scores = [None,None,pctr[len(y):]]
    for i,kind in enumerate(['rank','poisson']):
        if weights[i] == 0:
            continue
        rounds = max(1,round(models[kind]*1.12))
        print(f'Refit {kind}, rounds={rounds}',flush=True)
        m = fit_one(kind,fit_x,y[f],search[f],norm[f],rounds=rounds)
        m.save_model(str(work_dir / f'{kind}_final.txt'))
        scores[i] = m.predict(test_x,raw_score=True,num_threads=7)
    pred = combine(scores,weights,test_search)
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite test scores')
    np.save(work_dir / 'scores.npy',pred)
    print('SCORES',len(pred),float(pred.min()),float(pred.max()),flush=True)
