import csv
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

folder = r"D:\MLproject\sample"
K = 20

def load(name):
    return pd.read_csv(f"{folder}\\{name}", sep="\t", dtype=str,
                       keep_default_na=False, quoting=csv.QUOTE_NONE)

s1 = load("source1_clean.tsv")
others = pd.concat([load("source2_clean.tsv"), load("source3_clean.tsv")])
for df in (s1, others):
    df["text"] = df["name_clean"] + " " + df["address_clean"]

pairs = []
for country, query in s1.groupby("country"):
    cand = others[others["country"] == country]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3),
                          min_df=2, max_df=0.2, dtype=np.float32)
    C = vec.fit_transform(cand["text"]).T.tocsr()
    Q = vec.transform(query["text"])
    q_ids = query["entity_id"].values
    c_ids = cand["entity_id"].values
    for start in range(0, Q.shape[0], 100):
        scores = (Q[start:start + 100] @ C).toarray()
        top = np.argpartition(-scores, K, axis=1)[:, :K]
        for i, row in enumerate(top):
            for j in row:
                pairs.append((q_ids[start + i], c_ids[j], scores[i, j]))
        print(country, min(start + 100, Q.shape[0]), "/", Q.shape[0])

pairs = pd.DataFrame(pairs, columns=["s1_id", "cand_id", "tfidf"])
pairs.to_csv(f"{folder}\\candidates.tsv", sep="\t", index=False)

found = set(zip(pairs["s1_id"], pairs["cand_id"]))
truth = load("truth.tsv")
total = hit = 0
for s1_id, cell in zip(truth.iloc[:, 0], truth.iloc[:, 1]):
    for item in cell.split(","):
        item = item.strip(" []'\"")
        if item:
            total += 1
            hit += (s1_id, item) in found
print("pairs:", len(pairs), "recall:", round(hit / total, 4))
