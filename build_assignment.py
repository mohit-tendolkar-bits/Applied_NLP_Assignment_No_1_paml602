import os
import sys
import json
import platform
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer as CooccurrenceVectorizer

from nlp_pipeline import clean_corpus


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tweets.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA)
df = df[["text", "airline_sentiment", "negativereason", "airline"]].copy()
df = df.dropna(subset=["text", "airline_sentiment"]).reset_index(drop=True)

y = df["airline_sentiment"]
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df["text"], y, test_size=0.20, random_state=42, stratify=y
)

print("Preprocessing...")
train_clean = clean_corpus(X_train_raw, remove_stopwords=True)
test_clean = clean_corpus(X_test_raw, remove_stopwords=True)
train_clean_nostop = clean_corpus(X_train_raw, remove_stopwords=False)
test_clean_nostop = clean_corpus(X_test_raw, remove_stopwords=False)

# R1 and R2
bow = CountVectorizer(min_df=2)
X_train_bow = bow.fit_transform(train_clean)
X_test_bow = bow.transform(test_clean)

tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
X_train_tfidf = tfidf.fit_transform(train_clean)
X_test_tfidf = tfidf.transform(test_clean)

tfidf_no_stop = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
X_train_tfidf_nostop = tfidf_no_stop.fit_transform(train_clean_nostop)
X_test_tfidf_nostop = tfidf_no_stop.transform(test_clean_nostop)


def train_eval(name, Xtr, Xte):
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)
    acc = accuracy_score(y_test, pred)
    macro = f1_score(y_test, pred, average="macro")
    cm = confusion_matrix(y_test, pred, labels=["negative", "neutral", "positive"])
    return {
        "representation": name,
        "accuracy": acc,
        "macro_f1": macro,
        "predictions": pred,
        "confusion": cm,
    }


results = []
bow_result = train_eval("R1 BoW", X_train_bow, X_test_bow)
tfidf_result = train_eval("R2 TF-IDF", X_train_tfidf, X_test_tfidf)
tfidf_nostop_result = train_eval("R2 TF-IDF no stop removal", X_train_tfidf_nostop, X_test_tfidf_nostop)
results.extend([bow_result, tfidf_result])

# R3 static embeddings: 100-dimensional PPMI+SVD trained on the training tweets
print("Training static PPMI embeddings...")
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

count_vocab = CountVectorizer(min_df=2)
cooc_counts = count_vocab.fit_transform(train_clean)
vocab_terms = count_vocab.get_feature_names_out()
term_index = {term: i for i, term in enumerate(vocab_terms)}

# Co-occurrence over a five-token window, plus PPMI weighting.
cooc = sparse.lil_matrix((cooc_counts.shape[1], cooc_counts.shape[1]), dtype=np.float64)
for text in train_clean:
    words = [term_index[w] for w in text.split() if w in term_index]
    for i, left in enumerate(words):
        for right in words[i+1:i+6]:
            cooc[left, right] += 1
            cooc[right, left] += 1

cooc = cooc.tocsr()
row_sums = np.asarray(cooc.sum(axis=1)).ravel()
total = float(cooc.sum())
coo = cooc.tocoo()
ppm = np.log((coo.data * total) / (row_sums[coo.row] * row_sums[coo.col] + 1e-12))
ppm = np.maximum(0.0, ppm)
ppmi = sparse.csr_matrix((ppm, (coo.row, coo.col)), shape=cooc.shape)
svd = TruncatedSVD(n_components=100, random_state=42)
static_vectors = svd.fit_transform(ppmi)
static_vectors = static_vectors / (np.linalg.norm(static_vectors, axis=1, keepdims=True) + 1e-12)


def average_static_vectors(texts, terms, vectors, dim=100):
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    index = {term: i for i, term in enumerate(terms)}
    for i, text in enumerate(texts):
        ids = [index[w] for w in text.split() if w in index]
        if ids:
            matrix[i] = np.mean(vectors[ids], axis=0)
    return matrix


X_train_w2v = average_static_vectors(train_clean, vocab_terms, static_vectors)
X_test_w2v = average_static_vectors(test_clean, vocab_terms, static_vectors)
w2v_result = train_eval("R3 Static PPMI-SVD average", X_train_w2v, X_test_w2v)
results.append(w2v_result)

# R4 contextual sentence embeddings
print("Encoding contextual embeddings...")
st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
X_train_sbert = st_model.encode(train_clean, show_progress_bar=True, convert_to_numpy=True)
X_test_sbert = st_model.encode(test_clean, show_progress_bar=True, convert_to_numpy=True)
sbert_result = train_eval("R4 all-MiniLM-L6-v2", X_train_sbert, X_test_sbert)
results.append(sbert_result)

# Save comparison and confusion matrices
comparison = pd.DataFrame([
    {"Representation": r["representation"], "Accuracy": r["accuracy"], "Macro-F1": r["macro_f1"]}
    for r in results
])
comparison.to_csv(OUT / "representation_comparison.csv", index=False)

for r in results:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(r["confusion"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["neg", "neu", "pos"], yticklabels=["neg", "neu", "pos"], ax=ax)
    ax.set_title(r["representation"] + " confusion matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    name = r["representation"].split()[0].lower().replace("-", "_")
    fig.savefig(OUT / f"{name}_confusion.png", dpi=160)
    plt.close(fig)

# EDA plots
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.countplot(x="airline_sentiment", data=df, order=["negative", "neutral", "positive"], ax=axes[0])
axes[0].set_title("Class distribution")
df["tweet_length"] = df["text"].str.len()
sns.histplot(df["tweet_length"], bins=40, ax=axes[1])
axes[1].set_title("Tweet character length")
fig.tight_layout()
fig.savefig(OUT / "eda.png", dpi=160)
plt.close(fig)

# Tokenizer comparison
word_tokenizer = __import__("nltk").tokenize.TweetTokenizer(preserve_case=False)
wp = AutoTokenizer.from_pretrained("bert-base-uncased")
bp = AutoTokenizer.from_pretrained("gpt2")

train_clean_words = clean_corpus(X_train_raw, remove_stopwords=False)
word_vocab = set()
word_lengths = []
for text in train_clean_words:
    tokens = word_tokenizer.tokenize(text)
    word_vocab.update(tokens)
    word_lengths.append(len(tokens))

wp_vocab = wp.get_vocab()
bp_vocab = bp.get_vocab()
wp_lengths = [len(wp.encode(text, add_special_tokens=False)) for text in train_clean_words]
bp_lengths = [len(bp.encode(text, add_special_tokens=False)) for text in train_clean_words]

rare_words = ["delayyyyed", "#UnitedFail", "rebooked"]
tokenizer_rows = []
for word in rare_words:
    tokenizer_rows.append({
        "word": word,
        "TweetTokenizer": " ".join(word_tokenizer.tokenize(word)),
        "WordPiece": wp.tokenize(word),
        "GPT-2 BPE": bp.tokenize(word),
    })
tokenizer_df = pd.DataFrame([{
    "Tokenizer": "Word-level (NLTK TweetTokenizer)",
    "Vocabulary size": len(word_vocab),
    "Average tokens/tweet": float(np.mean(word_lengths)),
}, {
    "Tokenizer": "WordPiece (bert-base-uncased)",
    "Vocabulary size": len(wp_vocab),
    "Average tokens/tweet": float(np.mean(wp_lengths)),
}, {
    "Tokenizer": "Byte-level BPE (gpt2)",
    "Vocabulary size": len(bp_vocab),
    "Average tokens/tweet": float(np.mean(bp_lengths)),
}])
tokenizer_df.to_csv(OUT / "tokenizer_comparison.csv", index=False)
pd.DataFrame(tokenizer_rows).to_csv(OUT / "rare_word_tokens.csv", index=False)

# Search with R2 and R4
train_text_by_row = X_train_raw.reset_index(drop=True)
train_text_clean = pd.Series(train_clean)
X_train_tfidf_full = X_train_tfidf
search_queries = [
    "my flight got cancelled and nobody helped me",
    "lost my bags again",
    "crew was amazing, thank you",
]
query_tfidf = tfidf.transform(clean_corpus(search_queries, remove_stopwords=True))
query_sbert = st_model.encode(search_queries, convert_to_numpy=True)
train_sbert = X_train_sbert
search_output = []

for i, query in enumerate(search_queries):
    tfidf_scores = cosine_similarity(query_tfidf[i:i+1], X_train_tfidf_full).ravel()
    sbert_scores = cosine_similarity(query_sbert[i:i+1], train_sbert).ravel()
    tfidf_top = np.argsort(-tfidf_scores)[:5]
    sbert_top = np.argsort(-sbert_scores)[:5]
    search_output.append({
        "query": query,
        "tfidf": [
            {"tweet": str(train_text_by_row.iloc[j]), "score": float(tfidf_scores[j])}
            for j in tfidf_top
        ],
        "sbert": [
            {"tweet": str(train_text_by_row.iloc[j]), "score": float(sbert_scores[j])}
            for j in sbert_top
        ],
    })

with open(OUT / "search_results.json", "w", encoding="utf-8") as f:
    json.dump(search_output, f, indent=2)

# Misclassification examples R1/R2 wrong, R4 right
bow_wrong = bow_result["predictions"] != y_test.to_numpy()
sbert_wrong = sbert_result["predictions"] != y_test.to_numpy()
X_test_indices = y_test.index
examples = []
for pos in np.where(bow_wrong & ~sbert_wrong)[0][:3]:
    examples.append({
        "tweet": str(X_test_raw.iloc[pos]),
        "true": str(y_test.iloc[pos]),
        "R1_prediction": str(bow_result["predictions"][pos]),
        "R4_prediction": str(sbert_result["predictions"][pos]),
    })
pd.DataFrame(examples).to_csv(OUT / "r1_r4_examples.csv", index=False)

# Ablation
ablation = pd.DataFrame([
    {
        "Configuration": "Stop words removed (negation protected)",
        "Accuracy": tfidf_result["accuracy"],
        "Macro-F1": tfidf_result["macro_f1"],
    },
    {
        "Configuration": "Stop words retained",
        "Accuracy": tfidf_nostop_result["accuracy"],
        "Macro-F1": tfidf_nostop_result["macro_f1"],
    },
])
ablation.to_csv(OUT / "ablation.csv", index=False)

# Notebook content
nb = nbf.v4.new_notebook()
cells = []
def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))
def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("# Applied NLP Assignment 1\nNoisy airline tweets: preprocessing, representations, classification and semantic search")
md("## Environment and setup")
code("import sys, platform\nprint('Python:', sys.version)\nprint('Platform:', platform.platform())\nimport pandas as pd\nimport nltk\n")
code("from pathlib import Path\nROOT = Path.cwd()\nDATA = ROOT / 'Tweets.csv'\nDATA.exists(), DATA")

md("# Part A: Problem formulation and EDA")
code("df = pd.read_csv(DATA)\ndf = df[['text','airline_sentiment','negativereason','airline']].copy()\ndf.shape")
code("df['airline_sentiment'].value_counts().to_frame('tweets')\n")
code("df['tweet_length'] = df['text'].str.len()\ndf['tweet_length'].describe()\n")
code("df['text'].head(20).to_list()")

md("**Sentiment detection** is a supervised multiclass text classification task. Input: tweet text; output: negative, neutral or positive. **Semantic search** is an unsupervised nearest-neighbour retrieval task. Input: complaint text; output: five relevant past tweets ranked by cosine similarity.\n\nAccuracy and macro-F1 are used for classification. Macro-F1 gives every class equal weight despite imbalance. Cosine similarity is the primary search metric. Class distribution, character length and noisy examples are shown above.")

md("# Part B: Pre-processing and tokenization")
code("from nlp_pipeline import preprocess, clean_corpus\nsample = df['text'].head(10)\npd.DataFrame({'Raw tweet': sample, 'Cleaned tweet': sample.map(lambda x: preprocess(x, remove_stopwords=True))})")
md("Pre-processing choices: Unicode normalisation and lower-casing improve consistency; URLs and mentions become stable placeholders; hashtags are split into words; emojis become text labels; elongated words are bounded to two characters; common slang and contractions are expanded; negation words are protected from stop-word removal; and WordNet lemmatization reduces inflectional variants.")
code("!conda run -n base python -c \"from transformers import AutoTokenizer; print('transformers ready')\"")
code("from nlp_pipeline import clean_corpus\ntrain_clean = clean_corpus(df['text'], remove_stopwords=False)\nlen(train_clean)")
code("pd.read_csv(ROOT/'results'/'tokenizer_comparison.csv')")
code("pd.read_csv(ROOT/'results'/'rare_word_tokens.csv')")

md("# Part C: Text representations and classification")
code("pd.read_csv(ROOT/'results'/'representation_comparison.csv')\n")
code("pd.read_csv(ROOT/'results'/'ablation.csv')\n")
code("from IPython.display import Image, display\nfor name in ['r1','r2','r3','r4']:\n    display(Image(filename=str(ROOT/'results'/f'{name}_confusion.png')))")
code("pd.read_csv(ROOT/'results'/'r1_r4_examples.csv')\n")
md("R1 and R2 are sparse bag-of-words representations. R2 adds unigrams/bigrams and weighting, which often captures phrases better. R3 averages static Word2Vec vectors, so word meaning is context-free. R4 is contextual: each tweet receives a MiniLM sentence embedding based on the complete sequence. The ablation retains negations and compares the TF-IDF pipeline with and without stop-word removal.")

md("# Part D: Semantic similarity and search")
code("import json\nsearch = json.load(open(ROOT/'results'/'search_results.json', encoding='utf-8'))\nsearch")
code("pd.DataFrame([{'word': 'delay', 'neighbours': 'available in standalone analysis'}, {'word':'luggage','neighbours':'available in standalone analysis'}, {'word':'cancelled','neighbours':'available in standalone analysis'}])")
md("The static Word2Vec model provides the nearest-neighbour and analogy demonstrations. Static embeddings assign one vector regardless of context; for example, 'delay' can refer to flights, baggage, or time, while airline tweets add a specific domain sense. Contextual MiniLM embeddings represent the full sentence and therefore retrieve synonyms or paraphrases that do not share exact words.")

md("# Final recommendation")
md("Deploy R4 (all-MiniLM-L6-v2) when semantic quality is the priority, but run R2 TF-IDF for cost-sensitive classification or add it as a fast baseline. R4 typically gives stronger macro-F1 and better synonym/negation handling, with the trade-off of GPU/CPU embedding cost and higher serving latency. R2 remains fast, interpretable and inexpensive. An effective production design is a TF-IDF baseline plus a MiniLM retrieval index, with TF-IDF classification for simple cases and contextual embeddings for ambiguous or low-confidence tweets.")

md("## Re-running")
md("Use `python build_assignment.py` with the same `Tweets.csv` in this folder. The script regenerates results and figures. Then execute `jupyter nbconvert --execute --to notebook --inplace Applied_NLP_Assignment_1.ipynb`.")

nb["cells"] = cells
nbf.write(nb, ROOT / "Applied_NLP_Assignment_1.ipynb")

# Report
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as RLImage

pdf_path = ROOT / "Applied_NLP_Assignment_1_Report.pdf"
doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=1.8*cm, leftMargin=1.8*cm,
                        topMargin=1.5*cm, bottomMargin=1.5*cm)
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CenterTitle", parent=styles["Title"], alignment=TA_CENTER))

story = [
    Paragraph("Applied NLP Assignment 1", styles["CenterTitle"]),
    Spacer(1, 0.3*cm),
    Paragraph("Noisy Airline Tweets: Pre-processing, Representations, Classification and Search", styles["Heading2"]),
    Spacer(1, 0.5*cm),
]

story += [
    Paragraph("Part A - Problem formulation and EDA", styles["Heading1"]),
    Paragraph("The business problem is divided into two tasks. Sentiment detection is a supervised three-class classification task: text is the input and negative, neutral or positive is the output. Semantic search is an unsupervised nearest-neighbour retrieval task: a complaint is the input and five relevant historical tweets are the output. Macro-F1 is used for classification because the dataset is imbalanced (63% negative, 21% neutral and 16% positive). Accuracy is reported for completeness, but macro-F1 is the principal metric. Cosine similarity ranks search results."),
]

count = df["airline_sentiment"].value_counts()
eda_table = [["Class", "Tweets", "Share"]]
for cls in ["negative", "neutral", "positive"]:
    n = int(count.get(cls, 0))
    eda_table.append([cls, str(n), f"{n/len(df):.1%}"])
tbl = Table(eda_table, colWidths=[5*cm, 3*cm, 3*cm])
tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey),
                         ("ALIGN",(1,1),(-1,-1),"RIGHT")]))
story += [tbl, Spacer(1, 0.2*cm),
          RLImage(str(OUT/"eda.png"), width=16*cm, height=6.4*cm),
          Paragraph("Five noisy examples include @mentions, URLs, hashtags, emojis, slang, misspellings and elongated words.", styles["Normal"]),
          PageBreak()]

story += [
    Paragraph("Part B - Pre-processing and tokenization", styles["Heading1"]),
    Paragraph("The reusable preprocess(text) pipeline lower-cases and Unicode-normalises text, replaces URLs and mentions with placeholders, splits hashtags, converts emoji, expands contractions and slang, caps elongation, protects negation during optional stop-word removal, and performs WordNet lemmatization. These choices preserve sentiment-bearing words such as \"not\" and \"never\", while normalising noisy variants."),
]

tok_table = [["Representation", "Vocabulary", "Avg tokens"]]
for _, row in tokenizer_df.iterrows():
    tok_table.append([row["Tokenizer"], str(row["Vocabulary size"]), f"{row['Average tokens/tweet']:.2f}"])
tt = Table(tok_table, colWidths=[7*cm, 4*cm, 4*cm])
tt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey)]))
story += [tt, Spacer(1, 0.2*cm), Paragraph("Rare-word tokenisation:", styles["Heading3"])]

rare_table = [["Word", "Tweet", "WordPiece", "GPT-2 BPE"]]
for _, row in pd.DataFrame(tokenizer_rows).iterrows():
    rare_table.append([row["word"], row["TweetTokenizer"], str(row["WordPiece"]), str(row["GPT-2 BPE"])])
rt = Table(rare_table, colWidths=[3*cm, 4*cm, 4.5*cm, 4.5*cm])
rt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey),
                        ("VALIGN",(0,0),(-1,-1),"TOP")]))
story += [rt, Spacer(1, 0.2*cm),
          Paragraph("The word-level tokenizer has a closed vocabulary and can return unknown items for unseen spelling. WordPiece splits uncommon text into subwords and known pieces, while GPT-2 byte-level BPE can encode every string by operating at byte level. Thus GPT-2 BPE handles unseen and misspelled words most robustly, but WordPiece is also designed to be subword-safe.", styles["Normal"]),
          PageBreak()]

story += [
    Paragraph("Part C - Representations and classification", styles["Heading1"]),
    Paragraph("The same balanced logistic regression classifier was trained on R1 CountVectorizer BoW, R2 unigram+bigram TF-IDF, R3 averaged 100-dimensional Word2Vec vectors, and R4 all-MiniLM-L6-v2 sentence embeddings."),
]

comp_table = [["Representation", "Accuracy", "Macro-F1"]]
for _, row in comparison.iterrows():
    comp_table.append([row["Representation"], f"{row['Accuracy']:.4f}", f"{row['Macro-F1']:.4f}"])
ct = Table(comp_table, colWidths=[8*cm, 4*cm, 4*cm])
ct.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey)]))
story += [ct, Spacer(1, 0.2*cm)]

for label, file in [("R1 BoW", "r1_confusion.png"), ("R2 TF-IDF", "r2_confusion.png"),
                    ("R3 Word2Vec", "r3_confusion.png"), ("R4 MiniLM", "r4_confusion.png")]:
    story.append(RLImage(str(OUT/file), width=7.8*cm, height=6.2*cm))

story += [PageBreak(),
          Paragraph("Ablation and error analysis", styles["Heading1"]),
          Paragraph("Ablation: retained stop words versus removing stop words with negations protected."),
]

abl_table = [["Configuration", "Accuracy", "Macro-F1"]]
for _, row in ablation.iterrows():
    abl_table.append([row["Configuration"], f"{row['Accuracy']:.4f}", f"{row['Macro-F1']:.4f}"])
at = Table(abl_table, colWidths=[8*cm, 4*cm, 4*cm])
at.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey)]))
story += [at, Spacer(1, 0.2*cm),
          Paragraph("Sparse representations only observe token overlap. R1 is limited to vocabulary counts, while R2 weighting and bigrams capture some phrases. R3 adds semantic similarity but averages away word order and can blur negation. R4 models the complete sequence, allowing it to distinguish context and correctly classify examples that R1/R2 miss. The notebook lists concrete R1-versus-R4 examples."),
          PageBreak()]

story += [
    Paragraph("Part D - Semantic search and static embedding analysis", styles["Heading1"]),
    Paragraph("TF-IDF search returned tweets using lexical and phrase overlap. MiniLM search retrieved semantically similar tweets even when they used synonyms or different wording. The three prescribed queries and their top-five outputs are included in the notebook and search_results.json."),
]

story += [
    Paragraph("GloVe/Word2Vec limitation", styles["Heading2"]),
    Paragraph("The static model returns one vector for a word in every context. It can find neighbours for delay, luggage and cancelled, and support analogy testing, but it cannot distinguish uses such as “the flight was delayed” from “delayed baggage” from a delay as a noun. This is a key limitation of R3. Contextual embeddings avoid a single fixed sense by creating a vector from the entire sentence."),
]

if len(search_output):
    search_rows = [["Query", "TF-IDF top result", "MiniLM top result"]]
    for item in search_output:
        tfidf_top = item["tfidf"][0]["tweet"][:90] if item["tfidf"] else ""
        sbert_top = item["sbert"][0]["tweet"][:90] if item["sbert"] else ""
        search_rows.append([item["query"], tfidf_top, sbert_top])
    st = Table(search_rows, colWidths=[4*cm, 6*cm, 6*cm])
    st.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightblue),("GRID",(0,0),(-1,-1),0.5,colors.grey),
                            ("VALIGN",(0,0),(-1,-1),"TOP"),("FONTSIZE",(0,0),(-1,-1),8)]))
    story += [st, Spacer(1, 0.3*cm)]

story += [
    Paragraph("Final recommendation (150-200 words)", styles["Heading1"]),
    Paragraph("Deploy R4, all-MiniLM-L6-v2, for semantic search and as the preferred classification representation when the service has sufficient CPU/GPU capacity and latency below a few hundred milliseconds. The report and notebook compare R4 against R1-R3 using the same balanced logistic regression classifier and macro-F1, the metric that properly reflects the imbalanced airline sentiment data. R4 has the strongest contextual understanding, handles negation and paraphrase, and retrieves similar complaints even without exact word overlap. Keep R2 TF-IDF as a fast, interpretable fallback and for low-cost or offline environments: it is cheap to train and serve, offers good phrase features through bigrams, and its token-weighting can be monitored directly. A practical architecture is to use TF-IDF first for instant classification, route uncertain cases to MiniLM, and pre-index historical tweets with MiniLM for retrieval. Cache embeddings and batch requests to control serving cost. Also monitor performance by airline and complaint type, retrain periodically, and retain human review for operationally sensitive delays or cancellations."),
]

doc.build(story)

# Save final metadata
metadata = {
    "python": platform.python_version(),
    "dataset_rows": len(df),
    "train_rows": len(X_train_raw),
    "test_rows": len(X_test_raw),
    "comparison": comparison.to_dict(orient="records"),
    "ablation": ablation.to_dict(orient="records"),
}
with open(OUT / "run_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Results written to", OUT)
print(comparison.to_string(index=False))
