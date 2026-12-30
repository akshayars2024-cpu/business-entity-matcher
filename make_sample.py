import csv
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(r"D:\MLproject")
out = root / "sample"
out.mkdir(exist_ok=True)

def find(name):
    return next(root.rglob(name))

def chunks(name):
    return pd.read_csv(find(name), sep="\t", dtype=str, keep_default_na=False,
                       quoting=csv.QUOTE_NONE, chunksize=200_000)

rng = np.random.RandomState(42)

truth = pd.concat(chunks("train_ground_truth.tsv"))
truth = truth.sample(20_000, random_state=rng)
truth.to_csv(out / "truth.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE)

s1_ids = set(truth.iloc[:, 0])
match_ids = set()
for cell in truth.iloc[:, 1]:
    for item in cell.split(","):
        item = item.strip(" []'\"")
        if item:
            match_ids.add(item)

s1 = pd.concat(c[c["entity_id"].isin(s1_ids)] for c in chunks("train_source1.tsv"))
s1.to_csv(out / "source1.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE)
print("source1 rows:", len(s1))

found = 0
for n in (2, 3):
    parts = []
    for c in chunks(f"train_source{n}.tsv"):
        is_match = c["entity_id"].isin(match_ids)
        found += is_match.sum()
        others = c[~is_match].sample(frac=0.05, random_state=rng)
        parts.append(pd.concat([c[is_match], others]))
    df = pd.concat(parts)
    df.to_csv(out / f"source{n}.tsv", sep="\t", index=False, quoting=csv.QUOTE_NONE)
    print(f"source{n} rows:", len(df))

print("matches expected:", len(match_ids), "found:", found)
print(s1.head(3).to_string())
