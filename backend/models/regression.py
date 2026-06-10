import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from backend.models.base import Model
from backend.models.baselines import naive_return_pred
from backend.evaluation.metrics import regression_report
from backend.pipeline.splits import walk_forward_splits

class SklearnRegressor(Model):
    def __init__(self, name, estimator):
        self.name = name
        self.pipe = make_pipeline(StandardScaler(), estimator)
    def fit(self, X, y):
        self.pipe.fit(X, y); return self
    def predict(self, X):
        return self.pipe.predict(X)

def make_regressors():
    return [
        SklearnRegressor("linear", LinearRegression()),
        SklearnRegressor("ridge", Ridge(alpha=1.0)),
        SklearnRegressor("lasso", Lasso(alpha=1e-4, max_iter=10000)),
    ]

def evaluate_regressors(X, y, n_splits=5):
    names = [m.name for m in make_regressors()]
    report = {n: {"r2": [], "mae": [], "rmse": []} for n in names}
    naive_acc = {"r2": [], "mae": [], "rmse": []}
    for tr, te in walk_forward_splits(len(X), n_splits):
        for m in make_regressors():
            m.fit(X[tr], y[tr])
            rep = regression_report(y[te], m.predict(X[te]))
            for k in rep: report[m.name][k].append(rep[k])
        nrep = regression_report(y[te], naive_return_pred(len(te)))
        for k in nrep: naive_acc[k].append(nrep[k])
    agg = {name: {k: float(np.mean(v)) for k, v in d.items()} for name, d in report.items()}
    agg["naive"] = {k: float(np.mean(v)) for k, v in naive_acc.items()}
    return agg
