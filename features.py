import csv, re
import pandas as pd
from rapidfuzz import fuzz

folder = r"D:\MLproject\sample"

def load(name):
    return pd.read_csv(f"{folder}\\{name}", sep="\t", dtype=str,
                       keep_default_na=False, quoting=csv.QUOTE_NONE)

s1 = load("source1_clean.tsv").set_index("entity_id")
others = pd.concat([load("source2_clean.tsv"),
                    load("source3_clean.tsv")]).set_index("entity_id")
pairs = load("candidates.tsv")
pairs["tfidf"] = pairs["tfidf"].astype(float)

a = s1.loc[pairs["s1_id"]]
b = others.loc[pairs["cand_id"]]

for col in ("name", "address"):
    x, y = a[col + "_clean"].tolist(), b[col + "_clean"].tolist()
    for f in (fuzz.ratio, fuzz.token_sort_ratio, fuzz.token_set_ratio):
        pairs[f"{col}_{f.__name__}"] = [f(p, q) for p, q in zip(x, y)]
    print(col, "done")

def numbers(text):
    return set(re.findall(r"\d+", text))

def overlap(p, q):
    n, m = numbers(p), numbers(q)
    return len(n & m) / len(n | m) if n | m else -1

pairs["number_overlap"] = [overlap(p, q) for p, q in
                           zip(a["address_clean"], b["address_clean"])]
pairs["gap"] = pairs.groupby("s1_id")["tfidf"].transform("max") - pairs["tfidf"]

truth = load("truth.tsv")
true_pairs = set()
for s1_id, cell in zip(truth.iloc[:, 0], truth.iloc[:, 1]):
    for item in cell.split(","):
        item = item.strip(" []'\"")
        if item:
            true_pairs.add((s1_id, item))

pairs["label"] = [int(p in true_pairs)
                  for p in zip(pairs["s1_id"], pairs["cand_id"])]
pairs.to_csv(f"{folder}\\features.tsv", sep="\t", index=False)
print("rows:", len(pairs), "matches:", pairs["label"].sum())