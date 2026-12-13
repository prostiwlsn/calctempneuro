import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import optuna

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)

EMB_PATH = "embeddings_tft_temp_800_200.csv"
CBH_PATH = "cloud_bottom_height.csv"
SCATTER_PATH = "bottom_scatter.png"
RESULTS_PATH = "results_bottom.txt"
RANDOM_STATE = 42


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(a))


class GlobalScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = float(np.sqrt(np.mean(np.var(X, axis=0)))) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


def load_and_prepare():
    emb_df = pd.read_csv(EMB_PATH)
    cbh_df = pd.read_csv(CBH_PATH)

    te_cols = sorted(
        [c for c in emb_df.columns if c.startswith("te") and c[2:].isdigit()],
        key=lambda x: int(x[2:]),
    )

    emb_coords = emb_df[["latitude", "longitude"]].drop_duplicates().reset_index(drop=True)
    cbh_coords = cbh_df[["latitude", "longitude"]].drop_duplicates().reset_index(drop=True)
    cbh_coords["grid_id"] = np.arange(len(cbh_coords))

    map_rows = []
    for _, r in emb_coords.iterrows():
        dists = [haversine_km(r["latitude"], r["longitude"], c["latitude"], c["longitude"]) for _, c in cbh_coords.iterrows()]
        map_rows.append({
            "latitude": r["latitude"],
            "longitude": r["longitude"],
            "grid_id": int(cbh_coords.loc[int(np.argmin(dists)), "grid_id"]),
        })

    emb_df = emb_df.merge(pd.DataFrame(map_rows), on=["latitude", "longitude"], how="left")
    cbh_df = cbh_df.merge(cbh_coords, on=["latitude", "longitude"], how="left")

    offsets_h = [-3, -2, -1, 0]
    offset_scores = {}
    emb_base = emb_df[["grid_id", "timestamp_end_utc"] + te_cols].copy()
    emb_base["timestamp_end_utc"] = emb_base["timestamp_end_utc"].astype(np.int64)

    for off in offsets_h:
        emb_base["cand_ts"] = emb_base["timestamp_end_utc"] + off * 3600
        merged_tmp = pd.merge(
            cbh_df[["grid_id", "timestamp", "cbh"]],
            emb_base[["grid_id", "cand_ts"] + te_cols],
            left_on=["grid_id", "timestamp"],
            right_on=["grid_id", "cand_ts"],
            how="inner",
        ).sort_values("timestamp").reset_index(drop=True)

        sub = merged_tmp.iloc[: int(len(merged_tmp) * 0.7)]
        dt = pd.to_datetime(sub["timestamp"], unit="s", utc=True)
        groups = (dt.dt.isocalendar().year * 100 + dt.dt.isocalendar().week).astype(int)
        gkf = GroupKFold(n_splits=min(4, groups.nunique()))
        oof = np.zeros(len(sub))
        X_sub, y_sub = sub[te_cols].values, sub["cbh"].values
        for tr_idx, va_idx in gkf.split(X_sub, y_sub, groups):
            pipe = Pipeline([("sc", GlobalScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 15)))])
            pipe.fit(X_sub[tr_idx], y_sub[tr_idx])
            oof[va_idx] = pipe.predict(X_sub[va_idx])
        offset_scores[off] = rmse(y_sub, oof)

    best_off = min(offset_scores, key=offset_scores.get)

    emb_df["target_ts"] = emb_df["timestamp_end_utc"].astype(np.int64) + best_off * 3600
    emb_clean = emb_df.sort_values("target_ts").drop_duplicates(subset=["grid_id", "target_ts"])
    cbh_clean = cbh_df.sort_values("timestamp").drop_duplicates(subset=["grid_id", "timestamp"])

    df = pd.merge(
        cbh_clean[["grid_id", "timestamp", "cbh"]],
        emb_clean[["grid_id", "target_ts"] + te_cols],
        left_on=["grid_id", "timestamp"],
        right_on=["grid_id", "target_ts"],
        how="inner",
    ).sort_values("timestamp").reset_index(drop=True)

    df = df.dropna(subset=["cbh"] + te_cols)
    df = df[df["cbh"] > 0].reset_index(drop=True)
    return df, te_cols


def build_kernel_ridge(params):
    scaler_cls = GlobalScaler if params.get("scaler", "global") == "global" else StandardScaler
    return TransformedTargetRegressor(
        regressor=Pipeline([
            ("sc", scaler_cls()),
            ("m", KernelRidge(kernel=params["kernel"], alpha=params["alpha"], gamma=params["gamma"])),
        ]),
        transformer=StandardScaler(),
    )


def tune_kernel_ridge(X_tv, y_tv, splits, n_trials=35):
    def objective(trial):
        params = {
            "scaler": trial.suggest_categorical("scaler", ["global", "standard"]),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "laplacian"]),
            "alpha": trial.suggest_float("alpha", 0.05, 5.0, log=True),
            "gamma": trial.suggest_float("gamma", 2e-4, 2e-2, log=True),
        }

        oof = np.zeros(len(X_tv))
        for step, (tr_idx, va_idx) in enumerate(splits):
            model = build_kernel_ridge(params)
            model.fit(X_tv[tr_idx], y_tv[tr_idx])
            oof[va_idx] = model.predict(X_tv[va_idx])

            if step in (1, 2):
                val_idx_so_far = np.concatenate([splits[i][1] for i in range(step + 1)])
                partial_rmse = rmse(y_tv[val_idx_so_far], oof[val_idx_so_far])
                trial.report(partial_rmse, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return rmse(y_tv, oof)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_value, study.best_params


def save_scatter_plot(y_true, y_pred, test_rmse, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.scatter(y_true, y_pred, alpha=0.35, s=18, edgecolors="none", label="Тестовая выборка (20%)")
    lims = [min(y_true.min(), y_pred.min()) - 200, max(y_true.max(), y_pred.max()) + 200]
    ax.plot(lims, lims, "r--", linewidth=2, label="Идеал (y_pred = y_true)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Фактическая высота нижней границы ОВЯ (м)")
    ax.set_ylabel("Предсказанная высота нижней границы ОВЯ (м)")
    ax.set_title(f"Нижняя граница ОВЯ: KernelRidge (Test RMSE = {test_rmse:.2f} м)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    df, te_cols = load_and_prepare()

    split_idx = int(len(df) * 0.8)
    X_all = df[te_cols].values
    y_all = df["cbh"].values

    X_train_val, X_test = X_all[:split_idx], X_all[split_idx:]
    y_train_val, y_test = y_all[:split_idx], y_all[split_idx:]

    dt_tv = pd.to_datetime(df["timestamp"].iloc[:split_idx], unit="s", utc=True)
    groups_tv = (dt_tv.dt.isocalendar().year * 100 + dt_tv.dt.isocalendar().week).astype(int).values
    splits = list(GroupKFold(n_splits=5).split(X_train_val, y_train_val, groups_tv))

    val_rmse, best_params = tune_kernel_ridge(X_train_val, y_train_val, splits, n_trials=35)

    final_model = build_kernel_ridge(best_params)
    final_model.fit(X_train_val, y_train_val)
    test_pred = final_model.predict(X_test)
    test_rmse = rmse(y_test, test_pred)

    save_scatter_plot(y_test, test_pred, test_rmse, SCATTER_PATH)

    report = "\n".join([
        "================ РЕЗУЛЬТАТЫ: НИЖНЯЯ ГРАНИЦА ОВЯ (RMSE) ================",
        "Модель                : KernelRidge (Optuna)",
        f"Подобранные параметры : {best_params}",
        f"Val (OOF) RMSE        : {val_rmse:.2f}",
        f"Test RMSE             : {test_rmse:.2f}",
    ])
    print(report)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()