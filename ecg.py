"""ECG heartbeat classification (MIT-BIH arrhythmia, 5 beat classes) with a record-disjoint split.

Data: IdaFLab/ECG-Arrhythmia on Hugging Face - 168,168 beats from 208 records, 34 columns
(record id, beat type, and 16 morphology/timing features for the current and the next beat).

The point of the experiment: split by PATIENT, not by beat. The same model trained with a
random beat-level split scores much higher, and that difference is leakage.
"""
import json
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

SEED = 0
rng = np.random.RandomState(SEED)

t0 = time.time()
t = pq.read_table("train.parquet")
rec = np.array(t.column("record").to_pylist())
lab = np.array(t.column("type").to_pylist())
feat_cols = [c for c in t.column_names if c not in ("record", "type")]
X = np.nan_to_num(np.column_stack([t.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in feat_cols]), nan=0.0, posinf=0.0, neginf=0.0)
print(f"beats {len(lab)} features {X.shape[1]} records {len(set(rec))} ({time.time()-t0:.1f}s)", flush=True)

classes = sorted(set(lab))
print("classes", {c: int((lab == c).sum()) for c in classes}, flush=True)


def split_by_record(rec, lab, frac=(0.7, 0.15, 0.15), seed=SEED):
    records = np.array(sorted(set(rec)))
    r = np.random.RandomState(seed).permutation(len(records))
    n1 = int(frac[0] * len(records)); n2 = n1 + int(frac[1] * len(records))
    tr = set(records[r[:n1]]); va = set(records[r[n1:n2]]); te = set(records[r[n2:]])
    m = lambda s: np.array([x in s for x in rec])
    return m(tr), m(va), m(te)


def split_random(lab, frac=(0.7, 0.15, 0.15), seed=SEED):
    n = len(lab)
    idx = np.random.RandomState(seed).permutation(n)
    n1 = int(frac[0] * n); n2 = n1 + int(frac[1] * n)
    m_tr = np.zeros(n, bool); m_va = np.zeros(n, bool); m_te = np.zeros(n, bool)
    m_tr[idx[:n1]] = True; m_va[idx[n1:n2]] = True; m_te[idx[n2:]] = True
    return m_tr, m_va, m_te


def evaluate(name, model, Xtr, ytr, Xte, yte, out):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    macro = f1_score(yte, pred, average="macro")
    out[name] = {"accuracy": float(acc), "macro_f1": float(macro),
                 "per_class_f1": {c: float(v) for c, v in
                                  zip(sorted(set(yte)), f1_score(yte, pred, average=None, labels=sorted(set(yte))))},
                 "confusion": confusion_matrix(yte, pred, labels=classes).tolist()}
    print(f"{name:28s} acc {acc*100:.2f}%  macro F1 {macro:.3f}", flush=True)
    return model


results = {"dataset": {"beats": int(len(lab)), "records": int(len(set(rec))),
                       "features": int(X.shape[1]),
                       "class_counts": {c: int((lab == c).sum()) for c in classes}},
           "patient_disjoint": {}, "beat_random": {}}

m_tr, m_va, m_te = split_by_record(rec, lab)
print(f"patient split: train {m_tr.sum()} val {m_va.sum()} test {m_te.sum()} "
      f"records {len(set(rec[m_tr]))}/{len(set(rec[m_va]))}/{len(set(rec[m_te]))}", flush=True)

import sys
WHICH = sys.argv[1] if len(sys.argv) > 1 else "all"
import os
if os.path.exists("results.json"):
    results = json.load(open("results.json"))
maj = np.full(m_te.sum(), np.bincount(np.unique(lab[m_tr], return_inverse=True)[1]).argmax())
maj_label = np.unique(lab[m_tr])[np.bincount(np.unique(lab[m_tr], return_inverse=True)[1]).argmax()]
results["patient_disjoint"]["majority"] = {
    "accuracy": float((lab[m_te] == maj_label).mean()),
    "macro_f1": float(f1_score(lab[m_te], np.full(m_te.sum(), maj_label), average="macro",
                               labels=classes))}
print(f"{'majority':28s} acc {results['patient_disjoint']['majority']['accuracy']*100:.2f}%", flush=True)

sc = StandardScaler().fit(X[m_tr])
if WHICH in ("all", "logreg"):
    evaluate("logreg", LogisticRegression(max_iter=1000, n_jobs=1),
             sc.transform(X[m_tr]), lab[m_tr], sc.transform(X[m_te]), lab[m_te], results["patient_disjoint"])
    json.dump(results, open("results.json", "w"), indent=1)
if WHICH in ("all", "gbm2"):
    try:
        evaluate("gradient_boosting_balanced", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, class_weight="balanced", random_state=SEED),
                 X[m_tr], lab[m_tr], X[m_te], lab[m_te], results["patient_disjoint"])
    except TypeError:
        evaluate("gradient_boosting_400", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=SEED),
                 X[m_tr], lab[m_tr], X[m_te], lab[m_te], results["patient_disjoint"])
    json.dump(results, open("results.json", "w"), indent=1)
if WHICH in ("all", "mlp"):
    from sklearn.neural_network import MLPClassifier
    evaluate("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=40, early_stopping=True, random_state=SEED),
             sc.transform(X[m_tr]), lab[m_tr], sc.transform(X[m_te]), lab[m_te], results["patient_disjoint"])
    json.dump(results, open("results.json", "w"), indent=1)
if WHICH in ("all", "gbm"):
    evaluate("gradient_boosting", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=SEED),
             X[m_tr], lab[m_tr], X[m_te], lab[m_te], results["patient_disjoint"])
    json.dump(results, open("results.json", "w"), indent=1)

# leakage experiment: identical model, identical budget, random beat split
r_tr, r_va, r_te = split_random(lab)
if WHICH not in ("all", "leak"):
    json.dump(results, open("results.json", "w"), indent=1)
    print("partial save"); raise SystemExit
print(f"random split: train {r_tr.sum()} test {r_te.sum()}", flush=True)
evaluate("gradient_boosting", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, random_state=SEED),
         X[r_tr], lab[r_tr], X[r_te], lab[r_te], results["beat_random"])

json.dump(results, open("results.json", "w"), indent=1)
print("wrote results.json", round(time.time() - t0, 1), "s")
