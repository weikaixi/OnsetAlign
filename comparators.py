"""Signal-based comparator fits. Manual event histories never enter the predictors."""

import os
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

SEED = 42

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def make_model(kind):

    if kind == "lr":
        est = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        )

    elif kind == "rf":
        est = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=N_JOBS,
            random_state=SEED,
        )

    elif kind == "xgb":
        from xgboost import XGBClassifier

        est = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=N_JOBS,
            random_state=SEED,
        )

    elif kind == "lgbm":
        from lightgbm import LGBMClassifier

        est = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            verbosity=-1,
            n_jobs=N_JOBS,
            random_state=SEED,
        )

    elif kind == "catboost":
        from catboost import CatBoostClassifier

        est = CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            verbose=False,
            allow_writing_files=False,
            thread_count=N_JOBS,
            random_seed=SEED,
        )

    else:
        raise ValueError(kind)

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        est,
    )


def inputs(x131):
    import numpy as np

    a = x131[:, 32:64].reshape(-1, 2, 16)[:, :, [1, 3, 5, 7]]
    a = a / np.maximum(a.sum(2, keepdims=True), 1e-7)
    return np.column_stack((a.reshape(-1, 8), x131[:, 96:129])).astype("f")


def fit_predict(model, train_x, y, test_x):
    blocks = {"concat": slice(None), "eeg": slice(0, 8), "spo": slice(8, 41)}
    kind = "xgb" if model in blocks else model
    cols = blocks.get(model, slice(None))
    clf = make_model(kind)
    clf.fit(train_x[:, cols], y)
    return clf.predict_proba(test_x[:, cols])[:, 1]
