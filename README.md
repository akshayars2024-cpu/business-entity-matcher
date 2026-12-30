# Business Entity Matcher

Finds records of the same business across noisy data sources.
Based on the Amazon ML Challenge 2026 problem (not a competition entry).

## Method
1. Clean names and addresses, including transliteration
2. Blocking: character TF-IDF, top 20 candidates per business
3. Similarity features with RapidFuzz
4. LightGBM classifier

## Results (20,000 businesses, 20% held out for testing)
| Other records kept | Test F0.5 |
|---|---|
| 1% | 0.974 |
| 5% | 0.9575 |

All true matches were kept, so full-data scores would likely be lower.

## Run
Add the dataset to this folder, update the paths in the scripts, then run:

    pip install -r requirements.txt
    python make_sample.py
    python clean.py
    python block.py
    python features.py
    python train.py
    python -m streamlit run app.py

## Demo
![Demo](demo.png)
