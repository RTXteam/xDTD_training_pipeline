"""Importable XGBoost-ensemble helpers: pickle-safe ensemble class, renormalized 2-class
metrics, and conversion of the ensemble to PyTorch for the RL (ADAC) reward model.

Why this module exists
----------------------
1. ``XGBoostEnsemble`` used to be defined inside ``run_xgboost_ensemble_3class.py``.  That file
   runs as ``__main__``, so joblib stored the class as ``__main__.XGBoostEnsemble`` and no other
   script (pre-train AC, ADAC, MoA selection, run_xDTD) could load the pickle.  Defining the class
   here (next to ``utils.py`` on ``sys.path``) makes the pickle loadable from every script.
   NOTE: never run this file as a script (``python xgb_ensemble.py``), or the class would be pickled
   as ``__main__.XGBoostEnsemble`` again.

2. The RL scripts turn the reward model into a PyTorch module with Hummingbird.  Hummingbird has no
   converter for a wrapper object, and (v0.4.12) its XGBoost *classifier* converter ignores the
   learned intercept ``base_score`` that XGBoost >= 2.0 stores (a per-class vector for
   ``multi:softprob``).  ``convert_to_pytorch`` converts each shard separately, passes the intercept
   through, averages the shard probabilities, and checks the result numerically against XGBoost
   before returning it, so a silent mismatch can never reach the RL reward.

Renormalized 2-class scores
---------------------------
The ensemble is trained on three classes (0 = TN, 1 = TP, 2 = synthetic negative).  The labelled
test set only has TN/TP pairs, so the evaluation drops P(Synth) and renormalizes the remaining two
columns to sum to one (``renormalize_two_class``).  This is the same "scaled to 2 class" evaluation
the original random-forest script used (it took ``probas[:, :2]`` on non-synthetic rows).
"""

import copy
import json

import numpy as np


# ─── Ensemble wrapper ─────────────────────────────────────────────────────────

class XGBoostEnsemble:
    """Mean-of-``predict_proba`` ensemble of fitted ``xgboost.XGBClassifier`` shards."""

    def __init__(self, models):
        self.models = list(models)

    @property
    def classes_(self):
        return self.models[0].classes_

    @property
    def n_features_in_(self):
        return self.models[0].n_features_in_

    def predict_proba(self, X):
        probas = np.stack([m.predict_proba(X) for m in self.models], axis=0)
        return probas.mean(axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def set_device(self, device):
        """Run every shard on ``device`` ('cpu', 'cuda', 'cuda:1').  Useful when no GPU is visible."""
        for model in self.models:
            model.set_params(device=device)
            model.get_booster().set_param({'device': device})
        return self


# ─── Renormalized 2-class evaluation ──────────────────────────────────────────

def renormalize_two_class(probas, eps=1e-12):
    """Drop the synthetic-negative column and renormalize P(TN), P(TP) so each row sums to 1.

    ``probas`` has columns [P(TN), P(TP), P(Synth)].  Returns columns [P(TN | TN or TP),
    P(TP | TN or TP)].  The arg-max of the renormalized pair is the same as the arg-max of the first
    two raw columns, i.e. a pair is called TP exactly when P(TP) > P(TN).
    """
    p = np.asarray(probas, dtype=np.float64)[:, :2]
    return p / np.clip(p.sum(axis=1, keepdims=True), eps, None)


def two_class_metrics(y_true, probas_2class):
    """TN (0) vs TP (1) metrics from renormalized probabilities (columns: P(TN), P(TP)).

    The decision rule is the arg-max of the two columns (equivalently P(TP) > 0.5).
    """
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)

    y_true = np.asarray(y_true)
    p = np.asarray(probas_2class, dtype=np.float64)
    y_pred = np.argmax(p, axis=1)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0)
    both_classes = len(np.unique(y_true)) == 2
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_precision': float(prec.mean()),
        'macro_recall': float(rec.mean()),
        'macro_f1': float(f1.mean()),
        'roc_auc': float(roc_auc_score(y_true, p[:, 1])) if both_classes else float('nan'),
        'average_precision': float(average_precision_score(y_true, p[:, 1])) if both_classes else float('nan'),
        'per_class': {
            name: {'precision': float(prec[i]), 'recall': float(rec[i]),
                   'f1': float(f1[i]), 'support': int(support[i])}
            for i, name in enumerate(['TN', 'TP'])
        },
        # rows = actual (TN, TP), columns = predicted (TN, TP)
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


# ─── XGBoost -> PyTorch (Hummingbird) conversion ──────────────────────────────

def xgb_base_margin(model):
    """Margin XGBoost starts every prediction from (the learned intercept), or None if unsupported.

    XGBoost >= 2.0 estimates ``base_score`` from the data; for ``multi:softprob`` it is a vector with
    one margin per class.  Hummingbird (<= 0.4.12) drops it when converting an XGBClassifier, which
    changes the softmax output unless all entries are equal.
    """
    config = json.loads(model.get_booster().save_config())
    objective = config['learner']['objective']['name']
    raw = str(config['learner']['learner_model_param']['base_score']).strip()
    values = [float(v) for v in raw.strip('[]').split(',') if v.strip()]
    n_classes = int(getattr(model, 'n_classes_', len(values)))

    if objective.startswith('multi:'):
        if len(values) == 1:                      # same margin for every class (cancels in softmax)
            values = values * n_classes
        return values if len(values) == n_classes else None
    if objective == 'binary:logistic':            # base_score is a probability; the margin is its logit
        p = min(max(values[0], 1e-15), 1.0 - 1e-15)
        return [float(np.log(p / (1.0 - p)))]
    return None


def _check_matrix(model, n_rows=512, seed=0):
    """Random inputs spanning each feature's split-threshold range so that every tree branch is exercised."""
    n_features = int(model.n_features_in_)
    rng = np.random.default_rng(seed)
    low, high = -np.ones(n_features), np.ones(n_features)
    try:
        trees = model.get_booster().trees_to_dataframe()
        trees = trees[trees['Feature'] != 'Leaf']
        feat = trees['Feature'].str.replace('f', '', regex=False).astype(int).to_numpy()
        split = trees['Split'].to_numpy(dtype=np.float64)
        lo_s = np.full(n_features, np.inf)
        hi_s = np.full(n_features, -np.inf)
        np.minimum.at(lo_s, feat, split)
        np.maximum.at(hi_s, feat, split)
        used = np.isfinite(lo_s)
        pad = 0.1 * np.where(used, hi_s - lo_s, 0.0) + 1e-3
        low = np.where(used, lo_s - pad, 0.0)
        high = np.where(used, hi_s + pad, 0.0)
    except Exception:                             # pandas missing or named features -> generic range
        pass
    return rng.uniform(low, high, size=(n_rows, n_features)).astype(np.float32)


def _convert_xgb_shard(shard, verify, tol, label, log):
    from hummingbird.ml import convert

    margin = xgb_base_margin(shard)
    extra_config = {'base_prediction': margin} if margin is not None else {}
    container = convert(shard, 'pytorch', extra_config=extra_config)

    if verify:
        X = _check_matrix(shard)
        reference = copy.deepcopy(shard)          # keep the caller's model untouched; compare on CPU
        reference.set_params(device='cpu')
        reference.get_booster().set_param({'device': 'cpu'})
        diff = float(np.abs(reference.predict_proba(X) - container.predict_proba(X)).max())
        if diff > tol:
            raise RuntimeError(
                f"{label}: PyTorch conversion differs from XGBoost (max |dp| = {diff:.3e} > {tol:g}); "
                f"refusing to use it as the RL reward model.")
        log(f"{label}: converted to PyTorch, max |p_xgboost - p_torch| = {diff:.2e} "
            f"(intercept={'yes' if margin is not None else 'none'})")
    return container


class TorchXGBoostEnsemble:
    """Average of Hummingbird-converted XGBoost shards with the same API as a Hummingbird container.

    ``.model`` is a ``torch.nn.ModuleList`` of the shard modules (``kg_env`` calls ``.model.eval()`` and
    ``utils.detach_module(.model)``), ``.to(device)`` moves all shards, and ``.predict_proba`` returns the
    mean of the shard probabilities as a numpy array (shape: n_rows x n_classes).
    """

    def __init__(self, containers):
        import torch

        self.containers = list(containers)
        self.model = torch.nn.ModuleList([c.model for c in self.containers])

    @property
    def classes_(self):
        return self.containers[0].classes_

    def to(self, device):
        for container in self.containers:
            container.to(device)
        return self

    def predict_proba(self, X):
        return np.mean([c.predict_proba(X) for c in self.containers], axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def convert_to_pytorch(model, verify=True, tol=1e-4, logger=None):
    """Drop-in replacement for ``hummingbird.ml.convert(model, 'pytorch')`` in the RL scripts.

    * ``XGBoostEnsemble``  -> ``TorchXGBoostEnsemble`` (each shard converted separately, probabilities averaged)
    * ``XGBClassifier``    -> Hummingbird container (with the intercept passed through)
    * anything else (e.g. the original random-forest reward model) -> plain Hummingbird conversion

    For XGBoost models the conversion is checked against XGBoost on inputs spanning the models' split
    ranges and a ``RuntimeError`` is raised when they disagree by more than ``tol``.
    """
    log = logger.info if logger is not None else (lambda *args, **kwargs: None)

    import xgboost as xgb

    if isinstance(model, XGBoostEnsemble):
        shards = model.models
    elif isinstance(model, xgb.XGBClassifier):
        shards = [model]
    else:
        from hummingbird.ml import convert
        return convert(model, 'pytorch')

    containers = [_convert_xgb_shard(shard, verify, tol, f"shard {i}", log)
                  for i, shard in enumerate(shards)]
    if isinstance(model, XGBoostEnsemble):
        return TorchXGBoostEnsemble(containers)
    return containers[0]
