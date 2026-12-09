import lightgbm as lgb
import numpy as np
import pandas as pd

DISCOUNT = 1 / np.log2(np.arange(2, 12))
CATEGORICAL_FEATURES = ['category', 'location_id']
VALIDATION_FIT_DAYS = (0, 1, 2)
ALL_TRAIN_DAYS = (0, 1, 2, 3, 4)
MODEL_KINDS = ('rank', 'poisson')
PARAMS = dict(
    learning_rate=0.055,
    max_bin=127,
    num_leaves=31,
    min_data_in_leaf=125,
    feature_fraction=0.84,
    lambda_l2=2,
    num_threads=7,
    verbosity=-1,
    force_col_wise=True,
    seed=103,
    ndcg_eval_at=[10],
)


def layout(search_ids):
    starts = np.flatnonzero(np.r_[True, search_ids[1:] != search_ids[:-1]])
    sizes = np.diff(np.r_[starts, len(search_ids)]).astype('int32')
    return starts, sizes


def dcg(search_ids, target, scores, starts):
    # Stable ties preserve the lexicographic item order from preparation.
    ranked_rows = np.lexsort((-scores, search_ids))
    sizes = np.diff(np.r_[starts, len(search_ids)])
    positions = np.arange(len(search_ids)) - np.repeat(starts, sizes)
    discount = np.where(positions < 10, DISCOUNT[np.minimum(positions, 9)], 0.0)
    return np.add.reduceat(target[ranked_rows] * discount, starts)


def ideal_dcg_per_row(search_ids, target):
    starts, sizes = layout(search_ids)
    ideal = dcg(search_ids, target, target, starts)
    return np.repeat(ideal, sizes)


def ndcg_evaluator(search_ids, target):
    starts, _ = layout(search_ids)
    ideal = dcg(search_ids, target, target, starts)
    positive_searches = ideal > 0

    def calculate(scores, search_mask=None):
        gains = dcg(search_ids, target, scores, starts)
        selected = positive_searches if search_mask is None else positive_searches & search_mask
        return float(np.mean(gains[selected] / ideal[selected]))

    return calculate, starts


def add_history(features, codes, fit_days, days, target):
    train_days = days[:len(target)]
    train_pctr = features['pctr'].to_numpy()[:len(target)]
    safe_pctr = np.nan_to_num(train_pctr, nan=0.0)
    fit_mask = np.isin(train_days, fit_days)
    outside_fit = np.flatnonzero(~np.isin(days, fit_days))

    for key in ('item', 'qitem', 'query', 'catloc', 'qlocation', 'catqid'):
        group_codes = codes[key].astype('int64')
        train_codes = group_codes[:len(target)]
        num_groups = group_codes.max() + 1
        stat_names = ['count', 'opened', 'contact']
        use_pctr_history = key in ('item', 'qitem', 'catloc')
        if use_pctr_history:
            stat_names += ['mean_pctr', 'open_over_pctr']
        history = {name: np.full(len(days), np.nan, dtype='float32') for name in stat_names}

        # Training rows use the other fit days. Validation and test use all fit days.
        for omitted_day in (*fit_days, None):
            if omitted_day is None:
                reference_mask = fit_mask
                destination_rows = outside_fit
            else:
                reference_mask = fit_mask & (train_days != omitted_day)
                destination_rows = np.flatnonzero(days == omitted_day)

            reference_codes = train_codes[reference_mask]
            lookup_codes = group_codes[destination_rows]
            outcomes = target[reference_mask]
            appearances = np.bincount(reference_codes, minlength=num_groups)[lookup_codes]
            actions = np.bincount(
                reference_codes, weights=(outcomes > 0), minlength=num_groups
            )[lookup_codes]
            contacts = np.bincount(
                reference_codes, weights=(outcomes == 3), minlength=num_groups
            )[lookup_codes]

            history['count'][destination_rows] = np.log1p(appearances)
            history['opened'][destination_rows] = (actions + 0.20) / (appearances + 10)
            history['contact'][destination_rows] = (contacts + 0.012) / (appearances + 25)
            if use_pctr_history:
                expected_opens = np.bincount(
                    reference_codes, weights=safe_pctr[reference_mask], minlength=num_groups
                )[lookup_codes]
                history['mean_pctr'][destination_rows] = (expected_opens + 1.0) / (appearances + 10)
                history['open_over_pctr'][destination_rows] = (actions + 0.20) / (expected_opens + 1.0)

        for name, values in history.items():
            features[f'{key}_history_{name}'] = values


def standardize_within_search(scores, starts):
    sizes = np.diff(np.r_[starts, len(scores)])
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    std = np.sqrt(np.add.reduceat(centered**2, starts) / sizes)
    return centered / np.repeat(np.maximum(std, 1e-6), sizes)


def combine(scores, weights, search_ids):
    starts, _ = layout(search_ids)
    return sum(
        weight * standardize_within_search(model_scores, starts)
        for weight, model_scores in zip(weights, scores)
        if weight
    )


def fit_model(kind, features, target, search_ids, ideal_dcg, *, validation=None, rounds=350):
    parameters = dict(PARAMS)
    if kind == 'rank':
        parameters.update(
            objective='lambdarank',
            metric='ndcg',
            label_gain=[0, 1, 2, 3],
            lambdarank_truncation_level=13,
        )
        train_labels = target
    else:
        parameters.update(objective='poisson', metric='None', min_data_in_leaf=180)
        # IDCG normalizes each search's gain in the evaluation metric.
        train_labels = (target / ideal_dcg).astype('float32')

    train_data = lgb.Dataset(
        features,
        label=train_labels,
        group=layout(search_ids)[1],
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )
    options = {}
    if validation is not None:
        val_features, val_target, val_search_ids, val_ideal_dcg = validation
        val_labels = val_target if kind == 'rank' else val_target / val_ideal_dcg
        val_data = lgb.Dataset(
            val_features, label=val_labels, group=layout(val_search_ids)[1], reference=train_data
        )
        options = dict(
            valid_sets=[val_data],
            valid_names=['validation'],
            callbacks=[lgb.early_stopping(38, first_metric_only=True), lgb.log_evaluation(25)],
        )
        if kind != 'rank':
            validate_ndcg, _ = ndcg_evaluator(val_search_ids, val_target)

            def evaluate(predictions, _dataset):
                return 'ndcg@10_exact', validate_ndcg(predictions), True

            options['feval'] = evaluate
    return lgb.train(parameters, train_data, num_boost_round=rounds, **options)


def train_and_predict(work_dir):
    data = np.load(work_dir / 'keys.npz')
    days, search_ids, target = (data[key] for key in ('day', 'search', 'target'))
    train_size = len(target)
    train_search_ids = search_ids[:train_size]
    fit_mask = np.isin(days[:train_size], VALIDATION_FIT_DAYS)
    ideal_dcg = ideal_dcg_per_row(train_search_ids, target)
    positive_search = ideal_dcg > 0
    train_rows = np.flatnonzero(fit_mask & positive_search)
    validation_rows = np.flatnonzero(~fit_mask & positive_search)

    features = pd.read_parquet(work_dir / 'features.parquet')
    print('Base features:', features.shape, flush=True)
    for category in CATEGORICAL_FEATURES:
        features[category] = features[category].fillna(-1).astype('int32')
    features = features.replace([np.inf, -np.inf], np.nan)
    pctr = np.nan_to_num(features.pctr.to_numpy().astype('float64'), nan=-1.0)

    add_history(features, data, VALIDATION_FIT_DAYS, days, target)
    train_features = features.iloc[train_rows]
    validation_features = features.iloc[validation_rows]
    fit_search_ids = train_search_ids[train_rows]
    val_search_ids = train_search_ids[validation_rows]
    val_target = target[validation_rows]
    validate_ndcg, val_starts = ndcg_evaluator(val_search_ids, val_target)
    validation_days = days[validation_rows][val_starts]
    validation = (validation_features, val_target, val_search_ids, ideal_dcg[validation_rows])

    print(f'pctr validation NDCG@10 {validate_ndcg(pctr[validation_rows]):.8f}', flush=True)
    best_iterations = {}
    validation_scores = []
    for kind in MODEL_KINDS:
        model = fit_model(
            kind, train_features, target[train_rows], fit_search_ids, ideal_dcg[train_rows],
            validation=validation,
        )
        predictions = model.predict(validation_features, raw_score=True, num_threads=7)
        validation_scores.append(predictions)
        best_iterations[kind] = model.best_iteration or model.current_iteration()
        model.save_model(str(work_dir / f'{kind}_validation.txt'))
        print(
            f'{kind} round={best_iterations[kind]} exact NDCG@10 {validate_ndcg(predictions):.8f}',
            flush=True,
        )
    validation_scores.append(pctr[validation_rows])

    blend_results = []
    for baseline_weight in (0, 0.10, 0.20, 0.35, 0.50, 1.0):
        model_weight = 1 - baseline_weight
        rank_shares = (0, 0.25, 0.5, 0.75, 1.0) if baseline_weight < 1 else (0.0,)
        for rank_share in rank_shares:
            weights = (model_weight * rank_share, model_weight * (1 - rank_share), baseline_weight)
            predictions = combine(validation_scores, weights, val_search_ids)
            by_day = [validate_ndcg(predictions, validation_days == day) for day in (3, 4)]
            blend_results.append((validate_ndcg(predictions), weights, by_day))
    blend_results.sort(reverse=True)
    best_ndcg, best_weights, by_day = blend_results[0]
    print('Selected NDCG@10:', best_ndcg, '| weights:', best_weights, '| by day:', by_day, flush=True)
    del train_features, validation_features, validation

    add_history(features, data, ALL_TRAIN_DAYS, days, target)
    refit_rows = np.flatnonzero(positive_search)
    refit_features = features.iloc[refit_rows]
    test_features = features.iloc[train_size:]
    test_search_ids = search_ids[train_size:]
    test_scores = [None, None, pctr[train_size:]]
    for i, kind in enumerate(MODEL_KINDS):
        if best_weights[i] == 0:
            continue
        rounds = max(1, round(best_iterations[kind] * 1.12))
        print(f'Refit {kind}, rounds={rounds}', flush=True)
        model = fit_model(
            kind, refit_features, target[refit_rows], train_search_ids[refit_rows],
            ideal_dcg[refit_rows], rounds=rounds,
        )
        model.save_model(str(work_dir / f'{kind}_final.txt'))
        test_scores[i] = model.predict(test_features, raw_score=True, num_threads=7)

    predictions = combine(test_scores, best_weights, test_search_ids)
    if not np.isfinite(predictions).all():
        raise ValueError('Non-finite test scores')
    np.save(work_dir / 'scores.npy', predictions)
    print('Scores:', len(predictions), float(predictions.min()), float(predictions.max()), flush=True)
