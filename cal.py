import itertools
import numpy as np
import pandas as pd


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        r_pearson = 0.0
    else:
        r_pearson = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'Pearson_r': r_pearson, 'Bias': bias}


class SimpleGradientBoosting:
    def __init__(self, n_estimators=600, learning_rate=0.05, max_depth=3,
                 min_samples_leaf=20, max_bins=64, l2_reg=1.0,
                 subsample=0.8, colsample=0.5, early_stopping_rounds=25, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.l2_reg = l2_reg
        self.subsample = subsample
        self.colsample = colsample
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed

        self.base_pred = 0.0
        self.trees = []
        self.edges = []
        self.best_iter = 0

    def _fit_bins(self, X):
        X_bin = np.empty(X.shape, dtype=np.int32)
        self.edges = []
        q = np.linspace(0, 1, self.max_bins + 1)[1:-1]

        for j in range(X.shape[1]):
            edges_j = np.unique(np.quantile(X[:, j], q))
            self.edges.append(edges_j)
            X_bin[:, j] = np.digitize(X[:, j], edges_j, right=False)
        return X_bin

    def _build_tree(self, X_bin, r, feat_indices, depth=0):
        n = len(r)
        leaf_val = float(np.sum(r) / (n + self.l2_reg))

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.var(r) < 1e-12:
            return {'is_leaf': True, 'value': leaf_val}

        total_sum = np.sum(r)
        base_score = (total_sum ** 2) / (n + self.l2_reg)

        best_gain = 1e-9
        best_f, best_thresh, best_b_idx = None, None, None

        for j in feat_indices:
            edges_j = self.edges[j]
            if len(edges_j) == 0:
                continue

            n_bins = len(edges_j) + 1
            col_bins = X_bin[:, j]

            cnt_bins = np.bincount(col_bins, minlength=n_bins)
            sum_bins = np.bincount(col_bins, weights=r, minlength=n_bins)

            n_left = np.cumsum(cnt_bins)[:-1]
            s_left = np.cumsum(sum_bins)[:-1]
            n_right = n - n_left
            s_right = total_sum - s_left

            valid = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            scores = np.full(len(n_left), -np.inf)
            scores[valid] = (s_left[valid] ** 2) / (n_left[valid] + self.l2_reg) + \
                            (s_right[valid] ** 2) / (n_right[valid] + self.l2_reg)

            b_idx = int(np.argmax(scores))
            gain = scores[b_idx] - base_score
            if gain > best_gain:
                best_gain = gain
                best_f = int(j)
                best_b_idx = b_idx
                best_thresh = float(edges_j[b_idx])

        if best_f is None:
            return {'is_leaf': True, 'value': leaf_val}

        left_mask = X_bin[:, best_f] <= best_b_idx
        return {
            'is_leaf': False,
            'feature': best_f,
            'threshold': best_thresh,
            'left': self._build_tree(X_bin[left_mask], r[left_mask], feat_indices, depth + 1),
            'right': self._build_tree(X_bin[~left_mask], r[~left_mask], feat_indices, depth + 1)
        }

    def _predict_tree(self, node, X):
        if node['is_leaf']:
            return np.full(X.shape[0], node['value'], dtype=np.float64)

        out = np.empty(X.shape[0], dtype=np.float64)
        left_mask = X[:, node['feature']] < node['threshold']
        if np.any(left_mask):
            out[left_mask] = self._predict_tree(node['left'], X[left_mask])
        if np.any(~left_mask):
            out[~left_mask] = self._predict_tree(node['right'], X[~left_mask])
        return out

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        self.base_pred = float(np.mean(y_train))
        train_preds = np.full(len(y_train), self.base_pred, dtype=np.float64)
        X_bin = self._fit_bins(X_train)

        has_val = (X_val is not None) and (y_val is not None)
        if has_val:
            X_val = np.asarray(X_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float64)
            val_preds = np.full(len(y_val), self.base_pred, dtype=np.float64)

        self.trees = []
        self.best_iter = 0
        best_val_rmse = np.inf
        no_improve = 0

        n_samples, n_features = X_train.shape
        sub_n = max(1, int(n_samples * self.subsample))
        feat_n = max(1, int(n_features * self.colsample))

        for m in range(1, self.n_estimators + 1):
            residuals = y_train - train_preds
            row_idx = rng.choice(n_samples, size=sub_n, replace=False) if self.subsample < 1.0 else np.arange(n_samples)
            feat_idx = rng.choice(n_features, size=feat_n, replace=False) if self.colsample < 1.0 else np.arange(n_features)

            tree = self._build_tree(X_bin[row_idx], residuals[row_idx], feat_idx, depth=0)
            self.trees.append(tree)
            train_preds += self.learning_rate * self._predict_tree(tree, X_train)

            if has_val:
                val_preds += self.learning_rate * self._predict_tree(tree, X_val)
                val_rmse = float(np.sqrt(np.mean((y_val - val_preds) ** 2)))

                if val_rmse < best_val_rmse - 1e-4:
                    best_val_rmse = val_rmse
                    self.best_iter = m
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping_rounds and no_improve >= self.early_stopping_rounds:
                        break
            else:
                self.best_iter = m

        if has_val and self.best_iter > 0:
            self.trees = self.trees[:self.best_iter]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        preds = np.full(X.shape[0], self.base_pred, dtype=np.float64)
        for tree in self.trees:
            preds += self.learning_rate * self._predict_tree(tree, X)
        return preds


# 1. Загрузка и подготовка данных
emb = pd.read_csv('embeddings_tft_temp_800_200.csv')
cth = pd.read_csv('cloud_top_height.csv')
cth = cth.loc[:, ~cth.columns.str.contains('^Unnamed')]

if 'place_id' in emb.columns and emb['place_id'].nunique() > 1:
    emb = emb[emb['place_id'] == 4].copy()

emb['timestamp_end_utc'] = emb['timestamp_end_utc'].astype(np.int64)
emb = emb.sort_values('timestamp_end_utc').drop_duplicates(subset=['timestamp_end_utc'])

# Округляем время спутникового измерения до ближайшего часа и переводим в Unix-время
cth_dt = pd.to_datetime(cth['date'], utc=True, errors='coerce').dt.round('h')
cth['timestamp'] = (cth_dt - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
cth = cth.dropna(subset=['height', 'timestamp']).copy()
cth['timestamp'] = cth['timestamp'].round().astype(np.int64)

# Если в один час попали несколько пролётов спутника, усредняем высоту
cth_hourly = cth.groupby('timestamp', as_index=False)['height'].mean()
cth_hourly = cth_hourly.rename(columns={'height': 'target'})

te_cols = [c for c in emb.columns if c.startswith('te')]

data = emb[['timestamp_end_utc', 'datetime_end_utc'] + te_cols].merge(
    cth_hourly,
    left_on='timestamp_end_utc',
    right_on='timestamp',
    how='inner'
).sort_values('timestamp_end_utc').reset_index(drop=True)

dt = pd.to_datetime(data['datetime_end_utc'], utc=True)
data['hour_sin'] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
data['hour_cos'] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
data['doy_sin']  = np.sin(2 * np.pi * dt.dt.day_of_year / 365.25)
data['doy_cos']  = np.cos(2 * np.pi * dt.dt.day_of_year / 365.25)

active_te = [c for c in te_cols if data[c].nunique() > 1]
feature_cols = active_te + ['hour_sin', 'hour_cos', 'doy_sin', 'doy_cos']
data = data.dropna(subset=feature_cols + ['target']).reset_index(drop=True)

# 2. Хронологическое разбиение с буфером 48 часов
n_total = len(data)
val_start_ts = int(data.loc[int(n_total * 0.70), 'timestamp_end_utc'])
test_start_ts = int(data.loc[int(n_total * 0.85), 'timestamp_end_utc'])
gap_sec = 48 * 3600

train_mask    = data['timestamp_end_utc'] < (val_start_ts - gap_sec)
val_mask      = (data['timestamp_end_utc'] >= val_start_ts) & (data['timestamp_end_utc'] < (test_start_ts - gap_sec))
trainval_mask = data['timestamp_end_utc'] < (test_start_ts - gap_sec)
test_mask     = data['timestamp_end_utc'] >= test_start_ts

X_train, y_train       = data.loc[train_mask, feature_cols].to_numpy(dtype=np.float64),    data.loc[train_mask, 'target'].to_numpy(dtype=np.float64)
X_val, y_val           = data.loc[val_mask, feature_cols].to_numpy(dtype=np.float64),      data.loc[val_mask, 'target'].to_numpy(dtype=np.float64)
X_trainval, y_trainval = data.loc[trainval_mask, feature_cols].to_numpy(dtype=np.float64), data.loc[trainval_mask, 'target'].to_numpy(dtype=np.float64)
X_test, y_test         = data.loc[test_mask, feature_cols].to_numpy(dtype=np.float64),     data.loc[test_mask, 'target'].to_numpy(dtype=np.float64)

# 3. Детерминированный перебор по расширенной сетке (48 комбинаций)
param_grid = {
    'max_depth': [2, 3, 4],
    'min_samples_leaf': [20, 60],
    'l2_reg': [1.0, 25.0],
    'colsample': [0.3, 0.7],
    'learning_rate': [0.03, 0.06],
}
keys = list(param_grid.keys())
trials = [dict(zip(keys, vals)) for vals in itertools.product(*param_grid.values())]

best_val_rmse = np.inf
best_val_metrics = None
best_params = None
best_trees = 1

for params in trials:
    m = SimpleGradientBoosting(
        n_estimators=600,
        max_bins=64,
        subsample=0.8,
        early_stopping_rounds=25,
        seed=42,
        **params
    )
    m.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    m_va = calc_metrics(y_val, m.predict(X_val))

    if m_va['RMSE'] < best_val_rmse:
        best_val_rmse = m_va['RMSE']
        best_val_metrics = m_va
        best_params = params
        best_trees = max(1, m.best_iter)

# 4. Финальное обучение и оценка
final_model = SimpleGradientBoosting(
    n_estimators=best_trees,
    max_bins=64,
    subsample=0.8,
    early_stopping_rounds=None,
    seed=42,
    **best_params
)
final_model.fit(X_trainval, y_trainval)

pred_tv   = final_model.predict(X_trainval)
pred_test = final_model.predict(X_test)
base_pred = np.full(len(y_test), np.mean(y_trainval))

m_base = calc_metrics(y_test, base_pred)
m_tv   = calc_metrics(y_trainval, pred_tv)
m_test = calc_metrics(y_test, pred_test)

summary = pd.DataFrame([
    {'Выборка': 'Baseline (среднее)',    **m_base},
    {'Выборка': 'Val (при подборе)',     **best_val_metrics},
    {'Выборка': 'Train+Val (обучение)',  **m_tv},
    {'Выборка': 'Test (финальный тест)', **m_test},
])

overfit_pct = (m_test['RMSE'] - m_tv['RMSE']) / m_tv['RMSE'] * 100.0
r2_drop = m_tv['R2'] - m_test['R2']

params_str = ", ".join(f"{k}={v}" for k, v in best_params.items())
report_lines = [
    f"Подобранные параметры: {params_str}, деревьев={best_trees}",
    summary.round({'RMSE': 1, 'MAE': 1, 'R2': 3, 'Pearson_r': 3, 'Bias': 1}).to_string(index=False),
    f"Разрыв RMSE (Test vs Train+Val): {m_test['RMSE'] - m_tv['RMSE']:+.1f} м ({overfit_pct:+.1f}%)",
    f"Падение R2 (Train+Val -> Test): {r2_drop:+.3f}",
]
report_text = "\n".join(report_lines)

print(report_text)

with open('results_top.txt', 'w', encoding='utf-8') as f:
    f.write(report_text + '\n')