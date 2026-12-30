import csv, re
from anyascii import anyascii
import pandas as pd

folder = r"D:\MLproject\sample"

SHORT = {"private": "pvt", "limited": "ltd", "incorporated": "inc",
         "corporation": "corp", "company": "co", "road": "rd",
         "street": "st", "avenue": "ave", "floor": "fl"}

def clean(text):
    text = anyascii(text).lower().replace("&", " and ")
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return " ".join(SHORT.get(w, w) for w in words)

for n in (1, 2, 3):
    df = pd.read_csv(f"{folder}\\source{n}.tsv", sep="\t", dtype=str,
                     keep_default_na=False, quoting=csv.QUOTE_NONE)
    df["name_clean"] = df["business_name"].map(clean)
    df["address_clean"] = df["business_address"].map(clean)
    df.to_csv(f"{folder}\\source{n}_clean.tsv", sep="\t", index=False,
              quoting=csv.QUOTE_NONE)
    print(f"source{n} done:", len(df))

print(df[["business_name", "name_clean"]].head(5).to_string())