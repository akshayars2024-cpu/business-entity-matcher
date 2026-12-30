import csv
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

folder = r"D:\MLproject\sample"

data = pd.read_csv(f"{folder}\\features.tsv", sep="\t")
truth = pd.read_csv(f"{folder}\\truth.tsv", sep="\t", dtype=str,
                    keep_default_na=False, quoting=csv.QUOTE_NONE)

actual = {}
for s1_id, cell in zip(truth.iloc[:, 0], truth.iloc[:, 1]):
    items = [i.strip(" []'\"") for i in cell.split(",")]
    actual[s1_id] = len([i for i in items if i])

ids = list(actual)
train_ids, rest = train_test_split(ids, test_size=0.4, random_state=42)
val_ids, test_ids = train_test_split(rest, test_size=0.5, random_state=42)

feats = [c for c in data.columns if c not in ("s1_id", "cand_id", "label")]
tr = data[data["s1_id"].isin(train_ids)]
va = data[data["s1_id"].isin(val_ids)].copy()
te = data[data["s1_id"].isin(test_ids)].copy()

model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05,
                           num_leaves=63, verbose=-1)
model.fit(tr[feats], tr["label"], eval_set=[(va[feats], va["label"])],
          callbacks=[lgb.early_stopping(50)])

def score(df, ids, t):
    chosen = df[df["prob"] >= t]
    pred = chosen.groupby("s1_id").size().to_dict()
    tp = chosen.groupby("s1_id")["label"].sum().to_dict()
    result = []
    for i in ids:
        p, a, c = pred.get(i, 0), actual[i], tp.get(i, 0)
        result.append(1.0 if p == 0 and a == 0 else 1.25 * c / (p + 0.25 * a))
    return np.mean(result)

va["prob"] = model.predict_proba(va[feats])[:, 1]
te["prob"] = model.predict_proba(te[feats])[:, 1]

best = max(np.arange(0.1, 0.96, 0.02), key=lambda t: score(va, val_ids, t))
print("threshold:", round(best, 2))
print("validation F0.5:", round(score(va, val_ids, best), 4))
print("test F0.5:", round(score(te, test_ids, best), 4))
print(pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False))
model.booster_.save_model(f"{folder}\\model.txt")