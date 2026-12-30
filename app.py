import csv, re
import numpy as np
import pandas as pd
import lightgbm as lgb
import streamlit as st
from anyascii import anyascii
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

folder = r"D:\MLproject\sample"
SHORT = {"private": "pvt", "limited": "ltd", "incorporated": "inc",
         "corporation": "corp", "company": "co", "road": "rd",
         "street": "st", "avenue": "ave", "floor": "fl"}

def clean(text):
    text = anyascii(text).lower().replace("&", " and ")
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join(SHORT.get(w, w) for w in words)

@st.cache_resource
def setup(country):
    df = pd.concat([pd.read_csv(f"{folder}\\source{n}_clean.tsv", sep="\t",
                    dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
                    for n in (2, 3)])
    df = df[df["country"] == country].reset_index(drop=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3),
                          min_df=2, max_df=0.2, dtype=np.float32)
    C = vec.fit_transform(df["name_clean"] + " " + df["address_clean"]).T.tocsr()
    return df, vec, C, lgb.Booster(model_file=f"{folder}\\model.txt")

def numbers(text):
    return set(re.findall(r"\d+", text))

st.title("Business Entity Matcher")
name = st.text_input("Business name")
address = st.text_input("Address")
country = st.selectbox("Country", ["India", "US"])

if st.button("Find matches") and name:
    df, vec, C, model = setup(country)
    q = {"name": clean(name), "address": clean(address)}
    scores = (vec.transform([q["name"] + " " + q["address"]]) @ C).toarray()[0]
    top = np.argsort(-scores)[:20]
    res = df.iloc[top].copy()
    res["tfidf"] = scores[top]
    for col in ("name", "address"):
        for f in (fuzz.ratio, fuzz.token_sort_ratio, fuzz.token_set_ratio):
            res[f"{col}_{f.__name__}"] = [f(q[col], x) for x in res[col + "_clean"]]
    a = numbers(q["address"])
    res["number_overlap"] = [len(a & numbers(x)) / len(a | numbers(x))
                             if a | numbers(x) else -1 for x in res["address_clean"]]
    res["gap"] = res["tfidf"].max() - res["tfidf"]
    res["probability"] = model.predict(res[model.feature_name()])
    found = res[res["probability"] >= 0.66].sort_values("probability", ascending=False)
    st.write(f"{len(found)} matches found")
    st.dataframe(found[["business_name", "business_address", "probability"]])