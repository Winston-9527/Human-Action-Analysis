"""E4 路线 A：561 维手工特征 + 8 个传统模型。超参在训练集按受试者 5 折 (P2) 上网格搜索，评分 Macro-F1。"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from har_data import load_all
from models import BASE, GRID
from protocols import RES, metrics, p2_folds, per_class_f1

OUT = RES / "e4"; OUT.mkdir(parents=True, exist_ok=True)
(OUT / "preds").mkdir(exist_ok=True)
Xtr_df, ytr, str_, Xte_df, yte, ste = load_all()
Xtr, Xte = Xtr_df.values, Xte_df.values
folds = p2_folds(str_)

# 可指定只跑部分模型：python e4_models.py SVM-RBF kNN；结果与已有结果合并
only = sys.argv[1:] or list(BASE)
old = pd.read_csv(OUT / "classical_results.csv") if (OUT / "classical_results.csv").exists() and sys.argv[1:] else None
rows = [] if old is None else [r for r in old.to_dict("records") if r["model"] not in only]
best = json.loads((OUT / "best_params.json").read_text()) if old is not None else {}
for name in only:
    t0 = time.time()
    gs = GridSearchCV(BASE[name](), GRID[name], cv=folds, scoring="f1_macro", n_jobs=1 if name in ("RandomForest", "LightGBM") else 4, refit=False)
    gs.fit(Xtr, ytr)
    search_s = time.time() - t0
    pd.DataFrame(gs.cv_results_).to_csv(OUT / f"grid_{name}.csv", index=False)
    bp = gs.best_params_
    best[name] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in bp.items()}
    i = gs.best_index_
    m = BASE[name]().set_params(**bp)
    t1 = time.time(); m.fit(Xtr, ytr); fit_s = time.time() - t1
    t2 = time.time(); p = m.predict(Xte); pred_ms = (time.time() - t2) / len(Xte) * 1000
    np.save(OUT / "preds" / f"{name}.npy", p)
    r = dict(model=name, best_params=json.dumps(best[name]), cv_f1_mean=gs.cv_results_["mean_test_score"][i],
             cv_f1_std=gs.cv_results_["std_test_score"][i], **metrics(yte, p),
             fit_seconds=fit_s, predict_ms_per_sample=pred_ms, search_seconds=search_s)
    r.update({f"f1_c{k}": v for k, v in enumerate(per_class_f1(yte, p))})
    rows.append(r)
    print(name, bp, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    (OUT / "best_params.json").write_text(json.dumps(best, indent=2))
res = pd.DataFrame(rows).set_index("model").loc[[m for m in BASE if m in {r["model"] for r in rows}]].reset_index()
res.round(5).to_csv(OUT / "classical_results.csv", index=False)
