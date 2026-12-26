"""Original V1 full-train tree branch."""

import pandas as pd
from catboost import CatBoostClassifier

from common import KEY, OUT, TARGETS, TREES, tasks


def fit(x, y, z, cfg, seed):
    if cfg.get("lgb"):
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=cfg["trees"],
            num_leaves=15,
            learning_rate=0.045,
            min_child_samples=70,
            reg_lambda=5.0,
            colsample_bytree=0.45,
            max_bin=63,
            random_state=seed,
            n_jobs=cfg["threads"],
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(x, y)
        return model.predict_proba(z, num_iteration=cfg["trees"])[:, 1]

    model = CatBoostClassifier(
        iterations=cfg["trees"],
        depth=5,
        learning_rate=0.06,
        l2_leaf_reg=5,
        border_count=64,
        one_hot_max_size=4,
        task_type="CPU",
        random_seed=seed,
        thread_count=cfg["threads"],
        rsm=min(1.0, 260 / x.shape[1]),
        cat_features=["label_type"] if "label_type" in x else [],
        scale_pos_weight=1.0,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(x, y)
    return model.predict_proba(z, ntree_end=cfg["trees"], thread_count=cfg["threads"])[:, 1]


def run():
    train, test = tasks()
    for name in ("raw", "lgb", "means"):
        cfg = TREES[name]
        data = pd.concat([pd.read_parquet(OUT / f"{b}.parquet") for b in cfg["blocks"]], axis=1)
        assert data.index.is_unique and data.columns.is_unique

        def matrix(d):
            frame = data.loc[d["index"]].reset_index(drop=True)
            frame["label_type"] = pd.Categorical(d.label_type, categories=TARGETS)
            return frame

        for seed in cfg["seeds"]:
            print(name, seed)
            path = OUT / f"{name}_full_{seed}_{cfg['trees']}"
            path.mkdir()
            values = fit(matrix(train), train.y.to_numpy(), matrix(test), cfg, seed)
            test[KEY].assign(score=values).to_parquet(path / "test.parquet", index=False)
