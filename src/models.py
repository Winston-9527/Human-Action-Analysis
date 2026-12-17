"""传统模型库与超参搜索空间（E4），其他实验通过 make_model 复用 E4 选出的最优超参。"""
from __future__ import annotations

import json

from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from protocols import BASE_RES, SEED

ZH = {"LogReg": "逻辑回归", "LinearSVM": "线性SVM", "SVM-RBF": "RBF-SVM", "kNN": "kNN",
      "DecisionTree": "决策树", "RandomForest": "随机森林", "LightGBM": "LightGBM", "MLP": "MLP",
      "LDA+kNN": "LDA降维+kNN"}


def _scaled(est):
    return Pipeline([("sc", StandardScaler()), ("clf", est)])


BASE = {
    "LogReg": lambda: _scaled(LogisticRegression(max_iter=5000)),
    "LinearSVM": lambda: _scaled(LinearSVC(max_iter=20000, dual="auto")),
    "SVM-RBF": lambda: _scaled(SVC()),
    "kNN": lambda: _scaled(KNeighborsClassifier()),
    "DecisionTree": lambda: Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
    "RandomForest": lambda: Pipeline([("clf", RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED))]),
    "LightGBM": lambda: Pipeline([("clf", LGBMClassifier(learning_rate=0.05, verbose=-1, random_state=SEED, n_jobs=-1))]),
    "MLP": lambda: _scaled(MLPClassifier(max_iter=500, early_stopping=True, random_state=SEED)),
    # E3 发现：有监督降维到 5 维后再用 kNN，交叉验证表现最好，作为"降维 + 分类器"组合纳入对比
    "LDA+kNN": lambda: Pipeline([("sc", StandardScaler()), ("lda", LinearDiscriminantAnalysis(n_components=5)),
                                 ("clf", KNeighborsClassifier())]),
}

GRID = {
    "LogReg": {"clf__C": [0.01, 0.1, 1, 10]},
    "LinearSVM": {"clf__C": [0.001, 0.01, 0.05, 0.1, 1]},
    "SVM-RBF": {"clf__C": [1, 10, 100, 1000], "clf__gamma": ["scale", 1e-3, 1e-4, 1e-5]},
    "kNN": {"clf__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51], "clf__weights": ["uniform", "distance"]},
    "DecisionTree": {"clf__max_depth": [5, 10, 20, None], "clf__min_samples_leaf": [1, 5, 20]},
    "RandomForest": {"clf__max_features": ["sqrt", 0.1, 0.3], "clf__min_samples_leaf": [1, 5]},
    "LightGBM": {"clf__num_leaves": [15, 31], "clf__colsample_bytree": [0.3, 0.7], "clf__n_estimators": [300, 600]},
    "MLP": {"clf__hidden_layer_sizes": [(256, 128), (512, 256)], "clf__alpha": [1e-4, 1e-3, 1e-2]},
    "LDA+kNN": {"clf__n_neighbors": [5, 15, 31, 51], "clf__weights": ["uniform", "distance"]},
}


def best_params() -> dict:
    return json.loads((BASE_RES / "e4" / "best_params.json").read_text())


def make_model(name: str, params: dict | None = None):
    m = BASE[name]()
    if params is None:
        params = best_params().get(name, {})
    params = {k: (tuple(v) if k.endswith("hidden_layer_sizes") else v) for k, v in params.items()}
    return m.set_params(**params)
