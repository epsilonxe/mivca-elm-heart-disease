"""Train ELM with MIVCA: 5-fold CV report + 80/20 hold-out, export model.json and web/model.js."""
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .elm import ELM
from .mivca import mivca
from .preprocess import FEATURES, Preprocessor

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets" / "heart.csv"
SEED = 0
J = 250


def metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    return {"precision": 100 * pre, "recall": 100 * rec, "f1": 100 * f1,
            "accuracy": 100 * (tp + tn) / len(y), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def fit(df_train, seed):
    pre = Preprocessor().fit(df_train)
    X = pre.transform(df_train)
    t = df_train["target"].to_numpy(float)
    elm = ELM(X.shape[1], J, seed)
    elm.beta = mivca(elm.hidden(X), t)
    return pre, elm


FEATURE_INFO = {
    "age": {"th": "อายุ", "en": "Age", "unit": "ปี", "unit_en": "yr", "min": 20, "max": 90},
    "sex": {"th": "เพศ", "en": "Sex", "levels": {"0": "หญิง", "1": "ชาย"}, "levels_en": {"0": "Female", "1": "Male"}},
    "cp": {"th": "อาการเจ็บหน้าอก", "en": "Chest pain type",
           "levels": {"0": "typical angina", "1": "atypical angina", "2": "non-anginal", "3": "ไม่มีอาการ"},
           "levels_en": {"0": "typical angina", "1": "atypical angina", "2": "non-anginal", "3": "asymptomatic"}},
    "restecg": {"th": "คลื่นไฟฟ้าหัวใจขณะพัก", "en": "Resting ECG",
                "levels": {"0": "ปกติ", "1": "ST-T ผิดปกติ", "2": "LV hypertrophy"},
                "levels_en": {"0": "normal", "1": "ST-T abnormality", "2": "LV hypertrophy"}},
    "thalach": {"th": "อัตราเต้นหัวใจสูงสุด", "en": "Max heart rate", "unit": "ครั้ง/นาที", "unit_en": "bpm", "min": 60, "max": 220},
    "oldpeak": {"th": "ST depression", "en": "ST depression", "unit": "mm", "unit_en": "mm", "min": 0, "max": 7},
    "slope": {"th": "ความชันช่วง ST", "en": "ST slope",
              "levels": {"0": "downsloping", "1": "flat", "2": "upsloping"},
              "levels_en": {"0": "downsloping", "1": "flat", "2": "upsloping"}},
    "ca": {"th": "หลอดเลือดใหญ่ (ca)", "en": "Major vessels (ca)",
           "levels": {"0": "0", "1": "1", "2": "2", "3": "3", "4": "4"},
           "levels_en": {"0": "0", "1": "1", "2": "2", "3": "3", "4": "4"}},
    "thal": {"th": "Thalassemia", "en": "Thalassemia",
             "levels": {"0": "ไม่ระบุ", "1": "fixed defect", "2": "normal", "3": "reversible defect"},
             "levels_en": {"0": "unspecified", "1": "fixed defect", "2": "normal", "3": "reversible defect"}},
}


def shapley(pre, elm, bg, x):
    """Exact interventional Shapley values over the 9 raw features.
    v(S) = mean over background rows of f(x_S, bg_{not S}); sum(phi) = f(x) - v(empty)."""
    n = len(FEATURES)
    cache = {}

    def v(mask):
        if mask not in cache:
            rows = bg.copy()
            for i, c in enumerate(FEATURES):
                if mask >> i & 1:
                    rows[c] = x[c]
            cache[mask] = float(elm.output(pre.transform(rows)).mean())
        return cache[mask]

    phi = []
    for i in range(n):
        tot = 0.0
        for mask in range(1 << n):
            if mask >> i & 1:
                continue
            k = bin(mask).count("1")
            tot += math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (v(mask | 1 << i) - v(mask))
        phi.append(tot)
    return phi, v(0)


def evaluate(pre, elm, df):
    return metrics(df["target"].to_numpy(int), elm.predict(pre.transform(df)))


def main():
    df = pd.read_csv(DATA)
    y = df["target"].to_numpy()

    # (a) stratified 5-fold CV
    rows, times = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y)):
        t0 = time.time()
        pre, elm = fit(df.iloc[tr], SEED + k)
        times.append(time.time() - t0)
        rows.append(evaluate(pre, elm, df.iloc[te]))
    cv = {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows], ddof=1)))
          for m in ["precision", "recall", "f1", "accuracy"]}
    print("5-fold CV (mean, sd):", {k: tuple(round(x, 2) for x in v) for k, v in cv.items()},
          f"time/fold={np.mean(times):.2f}s")

    # (b) 80/20 hold-out; shipped model = trained on the 80% part
    tr_df, te_df = train_test_split(df, test_size=0.2, stratify=y, random_state=SEED)
    pre, elm = fit(tr_df, SEED)
    ho = evaluate(pre, elm, te_df)
    tr_m = evaluate(pre, elm, tr_df)
    print("hold-out:", {k: round(v, 2) for k, v in ho.items()})
    print("train   :", {k: round(v, 2) for k, v in tr_m.items()})

    # test vectors (raw rows + expected raw output) for JS parity
    sample = te_df.sample(25, random_state=SEED)
    outs = elm.output(pre.transform(sample))
    vectors = [{"input": {c: float(r[c]) for c in FEATURES}, "output": float(o),
                "class": int(o > 0.5), "target": int(r["target"])}
               for (_, r), o in zip(sample.iterrows(), outs)]

    bg = (tr_df.groupby("target", group_keys=False).sample(10, random_state=SEED)[FEATURES]
          .reset_index(drop=True))  # class-balanced background
    baseline = float(elm.output(pre.transform(bg)).mean())
    for vec in vectors[:3]:
        vec["shapley"], _ = shapley(pre, elm, bg, vec["input"])
        assert abs(sum(vec["shapley"]) - (vec["output"] - baseline)) < 1e-9

    model = {
        "background": bg.values.tolist(), "baseline_output": baseline, "feature_info": FEATURE_INFO,
        "algorithm": "MIVCA-ELM", "n_hidden": J, "activation": "tanh", "threshold": 0.5,
        "features": FEATURES, "preprocess": pre.spec(),
        "a": elm.a.tolist(), "b": elm.b.tolist(), "beta": elm.beta.tolist(),
        "metrics": {"cv5": {k: {"mean": v[0], "sd": v[1]} for k, v in cv.items()},
                    "holdout": ho, "train": tr_m, "n_train": len(tr_df), "n_test": len(te_df)},
        "test_vectors": vectors,
    }
    out = Path(__file__).resolve().parents[2] / "export"
    out.mkdir(exist_ok=True)
    (out / "model.json").write_text(json.dumps(model))
    web = ROOT / "web"
    web.mkdir(exist_ok=True)
    (web / "model.js").write_text("const MODEL = " + json.dumps(model) + ";\n"
                                  "if (typeof module !== 'undefined') module.exports = MODEL;\n")
    print("exported", out / "model.json", "and", web / "model.js")


if __name__ == "__main__":
    main()
