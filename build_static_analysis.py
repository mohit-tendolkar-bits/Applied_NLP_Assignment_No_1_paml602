import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import TruncatedSVD

from nlp_pipeline import clean_corpus

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "Tweets.csv")
texts = clean_corpus(df["text"], remove_stopwords=False)

vectorizer = CountVectorizer(min_df=2)
vectorizer.fit(texts)
terms = vectorizer.get_feature_names_out()
term_index = {term: i for i, term in enumerate(terms)}

cooc = sparse.lil_matrix((len(terms), len(terms)), dtype=np.float64)
for text in texts:
    words = [term_index[word] for word in text.split() if word in term_index]
    for i, left in enumerate(words):
        for right in words[i + 1:i + 6]:
            cooc[left, right] += 1
            cooc[right, left] += 1

cooc = cooc.tocsr()
row_sums = np.asarray(cooc.sum(axis=1)).ravel()
total = float(cooc.sum())
coo = cooc.tocoo()
ppm = np.log((coo.data * total) /
             (row_sums[coo.row] * row_sums[coo.col] + 1e-12))
ppm = np.maximum(0.0, ppm)
ppmi = sparse.csr_matrix((ppm, (coo.row, coo.col)), shape=cooc.shape)
vectors = TruncatedSVD(n_components=100, random_state=42).fit_transform(ppmi)
vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)


def neighbours(word, top_n=5):
    if word not in term_index:
        return []
    target = vectors[term_index[word]]
    scores = vectors @ target
    nearest = np.argsort(-scores)
    answer = []
    for index in nearest:
        candidate = terms[index]
        if candidate != word and candidate not in answer:
            answer.append((candidate, float(scores[index])))
        if len(answer) == top_n:
            break
    return answer


def analogy(a, b, c, top_n=5):
    if not all(word in term_index for word in (a, b, c)):
        return []
    target = vectors[term_index[a]] - vectors[term_index[b]] + vectors[term_index[c]]
    scores = vectors @ target
    nearest = np.argsort(-scores)
    excluded = {a, b, c}
    answer = []
    for index in nearest:
        candidate = terms[index]
        if candidate not in excluded:
            answer.append((candidate, float(scores[index])))
        if len(answer) == top_n:
            break
    return answer


result = {
    "delay": neighbours("delay"),
    "luggage": neighbours("luggage"),
    "cancelled": neighbours("cancelled"),
    "analogy": {
        "expression": "delay - late + bag",
        "results": analogy("delay", "late", "bag"),
    },
    "limitation": "A static vector gives one representation for all senses of a word; it cannot use surrounding context to distinguish flight delay, baggage delay or delayed payment.",
}

with open(ROOT / "results" / "static_neighbours.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
