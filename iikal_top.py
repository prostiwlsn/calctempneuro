import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna

from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge, RidgeCV, SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

optuna.logging.set_verbosity(optuna.logging.WARNING)

EMB_PATH = "embeddings_tft_temp_800_200.csv"
CTH_PATH = "cloud_top_height.csv"
RANDOM_STATE = 42


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


class GlobalScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = float(np.sqrt(np.mean(np.var(X, axis=0)))) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


class PLSWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, n_components=30):
        self.n_components = n_components

    def fit(self, X, y):
        self.model_ = PLSRegression(n_components=min(self.n_components, X.shape[1]))
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X).ravel()


def load_and_prepare():
    emb_df = pd.read_csv(EMB_PATH)
    cth_df = pd.read_csv(CTH_PATH)

    te_cols = sorted(
        [c for c in emb_df.columns if c.startswith("te") and c[2:].isdigit()],
        key=lambda x: int(x[2:]),
    )

    # Если в файле эмбеддингов несколько станций, оставляем Томск (данные CTH по Томску)
    if "place_name" in emb_df.columns and emb_df["place_id"].nunique() > 1:
        tomsk_mask = emb_df["place_name"].astype(str).str.contains("tomsk", case=False, na=False)
        if tomsk_mask.any():
            emb_df = emb_df[tomsk_mask].reset_index(drop=True)

    # Подготовка даты и таргета height из cloud_top_height.csv
    cth_df = cth_df.copy()
    cth_df["dt_utc"] = pd.to_datetime(cth_df["date"], utc=True, errors="coerce")
    cth_df["height"] = pd.to_numeric(cth_df["height"], errors="coerce")
    cth_df = cth_df.dropna(subset=["dt_utc", "height"])
    cth_df = cth_df[cth_df["height"] > 0].reset_index(drop=True)

    # Округление времени пролёта спутника до ближайшего ровного часа (версионно-независимо)
    ts_exact = (cth_df["dt_utc"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    cth_df["timestamp"] = (np.round(ts_exact / 3600.0) * 3600).astype(np.int64)
    cth_df["abs_diff_sec"] = np.abs(ts_exact - cth_df["timestamp"])

    n_raw = len(cth_df)
    cth_clean = (
        cth_df.sort_values(["timestamp", "abs_diff_sec"])
        .drop_duplicates(subset=["timestamp"], keep="first")
        .reset_index(drop=True)
    )
    print(f"Строк в cloud_top_height: {n_raw} | уникальных часов после округления: {len(cth_clean)}")

    # Подбор оптимального сдвига timestamp относительно конца окна эмбеддингов
    offsets_h = [-6, -4, -3, -2, -1, 0, 1, 2]
    offset_scores = {}
    emb_base = emb_df[["timestamp_end_utc"] + te_cols].copy()
    emb_base["timestamp_end_utc"] = emb_base["timestamp_end_utc"].astype(np.int64)

    for off in offsets_h:
        emb_base["cand_ts"] = emb_base["timestamp_end_utc"] + off * 3600
        emb_tmp = emb_base.drop_duplicates(subset=["cand_ts"])
        merged_tmp = pd.merge(
            cth_clean[["timestamp", "height"]],
            emb_tmp[["cand_ts"] + te_cols],
            left_on="timestamp",
            right_on="cand_ts",
            how="inner",
        ).sort_values("timestamp").reset_index(drop=True)

        if len(merged_tmp) < 300:
            continue

        sub = merged_tmp.iloc[: int(len(merged_tmp) * 0.7)]
        dt = pd.to_datetime(sub["timestamp"], unit="s", utc=True)
        groups = (dt.dt.isocalendar().year * 100 + dt.dt.isocalendar().week).astype(int)
        gkf = GroupKFold(n_splits=min(4, groups.nunique()))
        oof = np.zeros(len(sub))
        X_sub, y_sub = sub[te_cols].values, sub["height"].values
        for tr_idx, va_idx in gkf.split(X_sub, y_sub, groups):
            pipe = Pipeline([("sc", GlobalScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 15)))])
            pipe.fit(X_sub[tr_idx], y_sub[tr_idx])
            oof[va_idx] = pipe.predict(X_sub[va_idx])
        offset_scores[off] = rmse(y_sub, oof)

    print("\nПроверка сдвига timestamp относительно timestamp_end_utc:")
    for off, sc in sorted(offset_scores.items(), key=lambda x: x[1]):
        print(f"  offset {off:+3d}h -> CV RMSE: {sc:.2f}")

    best_off = min(offset_scores, key=offset_scores.get) if offset_scores else 0
    print(f"Выбранный сдвиг окна эмбеддингов: {best_off:+d}h")

    emb_df["target_ts"] = emb_df["timestamp_end_utc"].astype(np.int64) + best_off * 3600
    emb_clean = emb_df.sort_values("target_ts").drop_duplicates(subset=["target_ts"])

    df = pd.merge(
        cth_clean[["timestamp", "height"]],
        emb_clean[["target_ts"] + te_cols],
        left_on="timestamp",
        right_on="target_ts",
        how="inner",
    ).sort_values("timestamp").reset_index(drop=True)

    df = df.dropna(subset=["height"] + te_cols).reset_index(drop=True)
    print(f"Итоговый объединённый датасет: {len(df)} строк")
    print(
        f"Статистика height (м): mean={df['height'].mean():.1f}, std={df['height'].std():.1f}, "
        f"min={df['height'].min():.1f}, max={df['height'].max():.1f}"
    )
    return df, te_cols


def build_optuna_model(model_type, params, seed=RANDOM_STATE):
    scaler_cls = GlobalScaler if params.get("scaler", "global") == "global" else StandardScaler

    steps = [("sc", scaler_cls())]
    if params.get("use_pca", False):
        steps.append(("pca", PCA(n_components=params["pca_n"], random_state=seed)))

    if model_type == "Ridge":
        steps.append(("m", Ridge(alpha=params["alpha"])))
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())

    if model_type == "ElasticNet":
        steps.append(("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=4000, random_state=seed)))
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())

    if model_type == "KernelRidge":
        steps.append(("m", KernelRidge(kernel=params["kernel"], alpha=params["alpha"], gamma=params["gamma"])))
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())

    if model_type == "SVR":
        steps.append(("m", SVR(kernel="rbf", C=params["C"], gamma=params["gamma"], epsilon=params["epsilon"])))
        return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())

    if model_type == "MLP":
        arch_map = {
            "256_128_64": (256, 128, 64),
            "256_128": (256, 128),
            "128_64": (128, 64),
        }
        steps.append(("m", MLPRegressor(
            hidden_layer_sizes=arch_map[params["arch"]],
            activation=params["activation"],
            alpha=params["alpha"],
            batch_size=256,
            learning_rate_init=params["lr"],
            max_iter=120,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=8,
            random_state=seed,
        )))
        pipe = Pipeline(steps)
        if params["target_mode"] == "centered":
            return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler(with_std=False))
        return pipe


def tune_model_optuna(model_type, X_tv, y_tv, splits, n_trials):
    t0 = time.time()

    def objective(trial):
        params = {
            "scaler": trial.suggest_categorical("scaler", ["global", "standard"]),
            "use_pca": trial.suggest_categorical("use_pca", [False, True]),
        }
        if params["use_pca"]:
            params["pca_n"] = trial.suggest_int("pca_n", 15, 95)

        if model_type == "Ridge":
            params["alpha"] = trial.suggest_float("alpha", 1e-1, 1e4, log=True)
        elif model_type == "ElasticNet":
            params["alpha"] = trial.suggest_float("alpha", 1e-4, 2.0, log=True)
            params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.05, 0.95)
        elif model_type == "KernelRidge":
            params["kernel"] = trial.suggest_categorical("kernel", ["rbf", "laplacian"])
            params["alpha"] = trial.suggest_float("alpha", 0.05, 5.0, log=True)
            params["gamma"] = trial.suggest_float("gamma", 2e-4, 2e-2, log=True)
        elif model_type == "SVR":
            params["C"] = trial.suggest_float("C", 0.5, 8.0, log=True)
            params["gamma"] = trial.suggest_float("gamma", 2e-4, 1e-2, log=True)
            params["epsilon"] = trial.suggest_float("epsilon", 0.05, 0.3)
        elif model_type == "MLP":
            params["arch"] = trial.suggest_categorical("arch", ["256_128_64", "256_128", "128_64"])
            params["activation"] = trial.suggest_categorical("activation", ["relu", "tanh"])
            params["target_mode"] = trial.suggest_categorical("target_mode", ["raw", "centered"])
            params["alpha"] = trial.suggest_float("alpha", 1.0, 50.0, log=True)
            params["lr"] = trial.suggest_float("lr", 5e-4, 4e-3, log=True)

        oof = np.zeros(len(X_tv))
        for step, (tr_idx, va_idx) in enumerate(splits):
            model = build_optuna_model(model_type, params, seed=RANDOM_STATE + step)
            model.fit(X_tv[tr_idx], y_tv[tr_idx])
            oof[va_idx] = model.predict(X_tv[va_idx])

            if step in (1, 2):
                val_idx_so_far = np.concatenate([splits[i][1] for i in range(step + 1)])
                partial_rmse = rmse(y_tv[val_idx_so_far], oof[val_idx_so_far])
                trial.report(partial_rmse, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return rmse(y_tv, oof)

    def progress_cb(study, trial):
        if (trial.number + 1) % 5 == 0 or (trial.number + 1) == n_trials:
            try:
                best_str = f"{study.best_value:.2f}"
            except ValueError:
                best_str = "n/a"
            print(f"  [{model_type}] {trial.number + 1}/{n_trials} ({time.time() - t0:.1f}с) | лучший Val RMSE: {best_str}", flush=True)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, callbacks=[progress_cb], show_progress_bar=False)
    return study.best_value, study.best_params


def build_other_factories():
    factories = {
        "Perceptron_Linear": lambda seed, n_est=None: TransformedTargetRegressor(
            regressor=Pipeline([
                ("sc", GlobalScaler()),
                ("m", SGDRegressor(loss="squared_error", penalty="l2", alpha=0.05, max_iter=2000, tol=1e-4, random_state=seed)),
            ]),
            transformer=StandardScaler(),
        ),
        "Perceptron_1Layer": lambda seed, n_est=None: Pipeline([
            ("sc", GlobalScaler()),
            ("m", MLPRegressor(
                hidden_layer_sizes=(100,),
                activation="relu",
                alpha=5.0,
                batch_size=256,
                learning_rate_init=1e-3,
                max_iter=150,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=seed,
            )),
        ]),
        "RandomTree": lambda seed, n_est=None: DecisionTreeRegressor(
            splitter="random", max_depth=6, min_samples_leaf=40, random_state=seed
        ),
        "ExtraTree": lambda seed, n_est=None: ExtraTreeRegressor(
            max_depth=6, min_samples_leaf=40, random_state=seed
        ),
        "BayesianRidge": lambda seed, n_est=None: TransformedTargetRegressor(
            regressor=Pipeline([("sc", GlobalScaler()), ("m", BayesianRidge())]),
            transformer=StandardScaler(),
        ),
        "PLS_30": lambda seed, n_est=None: Pipeline([
            ("sc", StandardScaler()),
            ("m", PLSWrapper(n_components=30)),
        ]),
        "KNN_Cosine": lambda seed, n_est=None: Pipeline([
            ("sc", StandardScaler()),
            ("m", KNeighborsRegressor(n_neighbors=40, weights="distance", metric="cosine", n_jobs=-1)),
        ]),
        "KNN_Global_Cos": lambda seed, n_est=None: Pipeline([
            ("sc", GlobalScaler()),
            ("m", KNeighborsRegressor(n_neighbors=40, weights="distance", metric="cosine", n_jobs=-1)),
        ]),
        "KNN_PCA30_Cos": lambda seed, n_est=None: Pipeline([
            ("sc", GlobalScaler()),
            ("pca", PCA(n_components=30, random_state=seed)),
            ("m", KNeighborsRegressor(n_neighbors=40, weights="distance", metric="cosine", n_jobs=-1)),
        ]),
        "ExtraTrees": lambda seed, n_est=None: ExtraTreesRegressor(
            n_estimators=500, max_depth=14, min_samples_leaf=15, max_features=0.4, random_state=seed, n_jobs=-1
        ),
        "ExtraTrees_PCA25": lambda seed, n_est=None: Pipeline([
            ("sc", GlobalScaler()),
            ("pca", PCA(n_components=25, random_state=seed)),
            ("m", ExtraTreesRegressor(n_estimators=500, max_depth=14, min_samples_leaf=15, max_features=0.5, random_state=seed, n_jobs=-1)),
        ]),
        "RandomForest": lambda seed, n_est=None: RandomForestRegressor(
            n_estimators=400, max_depth=12, min_samples_leaf=20, max_features=0.35, random_state=seed, n_jobs=-1
        ),
        "RandomForest_PCA99": lambda seed, n_est=None: Pipeline([
            ("sc", GlobalScaler()),
            ("pca", PCA(n_components=0.99)),
            ("m", RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=20, max_features=0.4, random_state=seed, n_jobs=-1)),
        ]),
        "HistGBR": lambda seed, n_est=None: HistGradientBoostingRegressor(
            max_iter=n_est if n_est is not None else 1000,
            learning_rate=0.02, max_depth=4, max_leaf_nodes=15, min_samples_leaf=60,
            l2_regularization=25.0, early_stopping=(n_est is None), n_iter_no_change=40, random_state=seed,
        ),
    }

    if HAS_LGBM:
        factories["LightGBM"] = lambda seed, n_est=None: lgb.LGBMRegressor(
            n_estimators=n_est if n_est is not None else 2500,
            learning_rate=0.02, max_depth=4, num_leaves=15, colsample_bytree=0.4,
            subsample=0.8, subsample_freq=1, min_child_samples=60,
            reg_alpha=5.0, reg_lambda=30.0, random_state=seed, n_jobs=-1, verbose=-1,
        )
    if HAS_CATBOOST:
        factories["CatBoost"] = lambda seed, n_est=None: CatBoostRegressor(
            iterations=n_est if n_est is not None else 3000,
            learning_rate=0.025, depth=5, l2_leaf_reg=20.0,
            random_seed=seed, early_stopping_rounds=100 if n_est is None else None, verbose=0,
        )
    if HAS_XGB:
        factories["XGBoost"] = lambda seed, n_est=None: xgb.XGBRegressor(
            n_estimators=n_est if n_est is not None else 2500,
            learning_rate=0.02, max_depth=4, colsample_bytree=0.4, subsample=0.8,
            min_child_weight=30, reg_alpha=5.0, reg_lambda=30.0, eval_metric="rmse",
            early_stopping_rounds=80 if n_est is None else None, random_state=seed, n_jobs=-1,
        )
    return factories


def evaluate_other_models(factories, X_tv, y_tv, splits):
    oof_preds = {name: np.zeros(len(X_tv)) for name in factories}
    best_iters = {name: [] for name in factories}

    print(f"\nОценка остальных {len(factories)} моделей (те же 5 фолдов GroupKFold)...", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        X_tr, X_va = X_tv[tr_idx], X_tv[va_idx]
        y_tr, y_va = y_tv[tr_idx], y_tv[va_idx]

        for name, make_fn in factories.items():
            model = make_fn(RANDOM_STATE + fold, None)
            if name == "LightGBM":
                model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(80, verbose=False)])
                best_iters[name].append(model.best_iteration_)
            elif name == "CatBoost":
                model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
                best_iters[name].append(model.get_best_iteration() + 1)
            elif name == "XGBoost":
                model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                best_iters[name].append(model.best_iteration + 1)
            elif name == "HistGBR":
                model.fit(X_tr, y_tr)
                best_iters[name].append(model.n_iter_)
            else:
                model.fit(X_tr, y_tr)

            oof_preds[name][va_idx] = model.predict(X_va)

        print(f"  Fold {fold}/{len(splits)} завершён", flush=True)

    scores = {name: rmse(y_tv, pred) for name, pred in oof_preds.items()}
    return scores, best_iters


def main():
    print("Загрузка и подготовка данных (верхняя граница ОВЯ)...")
    df, te_cols = load_and_prepare()

    split_idx = int(len(df) * 0.8)
    X_all = df[te_cols].values
    y_all = df["height"].values

    X_train_val, X_test = X_all[:split_idx], X_all[split_idx:]
    y_train_val, y_test = y_all[:split_idx], y_all[split_idx:]

    dt_all = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    print("\nРазбиение 80/20 (последние 20% с конца таймлайна):")
    print(f"  train+val (первые 80%):   {len(X_train_val)} строк | {dt_all.iloc[0]} .. {dt_all.iloc[split_idx - 1]}")
    print(f"  test      (последние 20%): {len(X_test)} строк | {dt_all.iloc[split_idx]} .. {dt_all.iloc[-1]}")

    dt_tv = dt_all.iloc[:split_idx]
    groups_tv = (dt_tv.dt.isocalendar().year * 100 + dt_tv.dt.isocalendar().week).astype(int).values
    splits = list(GroupKFold(n_splits=5).split(X_train_val, y_train_val, groups_tv))

    trials_budget = {
        "Ridge": 25,
        "ElasticNet": 25,
        "KernelRidge": 35,
        "SVR": 25,
        "MLP": 15,
    }

    all_candidates = []
    optuna_best_params = {}

    for model_type, n_trials in trials_budget.items():
        print(f"\nПодбор {model_type} через Optuna ({n_trials} попыток)...", flush=True)
        best_val_rmse, best_params = tune_model_optuna(model_type, X_train_val, y_train_val, splits, n_trials=n_trials)
        optuna_best_params[model_type] = best_params
        disp_name = f"{model_type} (Optuna)"
        all_candidates.append((disp_name, best_val_rmse, lambda mt=model_type, bp=best_params: build_optuna_model(mt, bp, seed=RANDOM_STATE)))

    other_factories = build_other_factories()
    other_scores, best_iters = evaluate_other_models(other_factories, X_train_val, y_train_val, splits)

    for name, score in other_scores.items():
        n_est = max(50, int(np.mean(best_iters[name]) * 1.1)) if best_iters[name] else None
        all_candidates.append((name, score, lambda n=name, ne=n_est: other_factories[n](RANDOM_STATE, ne)))

    all_candidates.sort(key=lambda x: x[1])
    print("\n--- Итоговый рейтинг всех моделей по Val (OOF) RMSE ---")
    for rank, (name, score, _) in enumerate(all_candidates, 1):
        print(f"  {rank:2d}. {name:22s} | Val RMSE: {score:.2f}")

    best_name, best_val_rmse, build_best_fn = all_candidates[0]
    final_model = build_best_fn()
    final_model.fit(X_train_val, y_train_val)
    test_pred = final_model.predict(X_test)

    print("\n================ ИТОГОВАЯ ОДИНОЧНАЯ МОДЕЛЬ (RMSE) ================")
    print(f"Лучшая модель                : {best_name}")
    raw_type = best_name.replace(" (Optuna)", "")
    if raw_type in optuna_best_params:
        print(f"Подобранные параметры        : {optuna_best_params[raw_type]}")
    print(f"Baseline (среднее train+val) : {rmse(y_test, np.full_like(y_test, y_train_val.mean())):.2f}")
    print(f"Val (OOF) RMSE               : {best_val_rmse:.2f}")
    print(f"Test RMSE                    : {rmse(y_test, test_pred):.2f}")


if __name__ == "__main__":
    main()