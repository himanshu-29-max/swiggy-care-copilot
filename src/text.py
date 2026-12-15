import math
import os
import re
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


_STEMMER = PorterStemmer()
_STOP_WORDS = set(ENGLISH_STOP_WORDS)
_EMBEDDER = None
_TFIDF_CLF = None


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER


def clean_text(s):
    text = str(s).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\border\s*#?ord\d+\b|#?ord\d+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    return tokens


def preprocess(s):
    tokens = clean_text(s)
    filtered = [t for t in tokens if t not in _STOP_WORDS]
    stemmed = [_STEMMER.stem(t) for t in filtered]
    return stemmed


def tfidf_manual(corpus, doc_index, term):
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc_tokens = docs[doc_index]
    if not doc_tokens:
        return 0.0
    tf = doc_tokens.count(term) / len(doc_tokens)
    docs_with_term = sum(1 for d in docs if term in d)
    if docs_with_term == 0:
        return 0.0
    idf = math.log(len(docs) / docs_with_term)
    return tf * idf


class TicketMLP(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=128, num_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def classify_ticket(text):
    global _TFIDF_CLF
    if _TFIDF_CLF is None:
        _TFIDF_CLF = joblib.load(os.path.join("models", "ticket_tfidf_v1.pkl"))
    cleaned = " ".join(preprocess(text))
    probs = _TFIDF_CLF.predict_proba([cleaned])[0]
    best_idx = int(np.argmax(probs))
    category = str(_TFIDF_CLF.classes_[best_idx])
    confidence = float(probs[best_idx])
    return category, confidence


def run_text_pipeline():
    df = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
    df["clean_str"] = df["ticket_text"].apply(lambda x: " ".join(clean_text(x)))
    df["prep_tokens"] = df["ticket_text"].apply(preprocess)
    df["prep_str"] = df["prep_tokens"].apply(lambda x: " ".join(x))

    print("=== 5 SAMPLE TICKETS (ORIGINAL -> CLEANED) ===")
    for i in range(5):
        print(f"[{i}] ORIG: {df.loc[i, 'ticket_text']}")
        print(f"    CLEAN: {df.loc[i, 'clean_str']}")
        print(f"    PREP:  {df.loc[i, 'prep_str']}")

    # BoW and TF-IDF over all 900 preprocessed tickets
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(df["prep_str"])
    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(df["prep_str"])
    bow_zero_pct = 100.0 * (1.0 - bow_mat.nnz / (bow_mat.shape[0] * bow_mat.shape[1]))
    tfidf_zero_pct = 100.0 * (1.0 - tfidf_mat.nnz / (tfidf_mat.shape[0] * tfidf_mat.shape[1]))
    print("\n=== MATRIX STATS ===")
    print(f"Vocab size: {len(bow_vec.vocabulary_)}")
    print(f"BoW shape: {bow_mat.shape}, zero cells: {bow_zero_pct:.2f}%")
    print(f"TF-IDF shape: {tfidf_mat.shape}, zero cells: {tfidf_zero_pct:.2f}%")

    # Manual TF-IDF demonstration
    corpus = df["prep_tokens"].tolist()
    demo_idx = next(i for i, toks in enumerate(corpus) if "refund" in toks)
    demo_toks = corpus[demo_idx]
    tf_cnt = demo_toks.count("refund")
    doc_len = len(demo_toks)
    df_cnt = sum(1 for d in corpus if "refund" in d)
    manual_val = tfidf_manual(corpus, demo_idx, "refund")
    print(f"\n=== MANUAL TF-IDF DEMO (doc_index={demo_idx}, term='refund') ===")
    print("Tokens:", demo_toks)
    print(f"tf = {tf_cnt}/{doc_len} = {tf_cnt/doc_len:.6f}")
    print(f"idf = log({len(corpus)}/{df_cnt}) = {math.log(len(corpus)/df_cnt):.6f}")
    print(f"tfidf_manual = {manual_val:.6f}")
    term_scores = sorted(
        [(t, round(tfidf_manual(corpus, demo_idx, t), 6)) for t in set(demo_toks)],
        key=lambda x: x[1],
        reverse=True,
    )
    print("Top 5 terms in doc:", term_scores[:5])

    print("\n=== CLASS BALANCE ===")
    print(df["category"].value_counts().sort_index())

    # Train/test split (80/20 stratified, random_state=42)
    idx_all = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx_all, test_size=0.2, stratify=df["category"], random_state=42
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    classes = sorted(df["category"].unique().tolist())

    # Classifier 1: TF-IDF + Logistic Regression
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(train_df["prep_str"], train_df["category"])
    pred1 = pipe.predict(test_df["prep_str"])
    macro1 = f1_score(test_df["category"], pred1, average="macro")
    print("\n=== CLASSIFIER 1: TF-IDF + LOGISTIC REGRESSION ===")
    print(classification_report(test_df["category"], pred1, digits=4))
    print(f"Macro-F1: {macro1:.4f}")
    print("Confusion matrix (rows=true, cols=pred, order=" + str(classes) + "):")
    print(confusion_matrix(test_df["category"], pred1, labels=classes))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, os.path.join("models", "ticket_tfidf_v1.pkl"))

    # Classifier 2: all-MiniLM-L6-v2 + PyTorch MLP
    embedder = get_embedder()
    emb_all = embedder.encode(df["clean_str"].tolist(), show_progress_bar=False)
    assert emb_all.shape[1] == 384, f"Expected 384 dims, got {emb_all.shape[1]}"

    label_to_id = {c: i for i, c in enumerate(classes)}
    y_all = df["category"].map(label_to_id).to_numpy()

    X_tr = torch.tensor(emb_all[train_idx], dtype=torch.float32)
    y_tr = torch.tensor(y_all[train_idx], dtype=torch.long)
    X_te = torch.tensor(emb_all[test_idx], dtype=torch.float32)
    y_te = torch.tensor(y_all[test_idx], dtype=torch.long)

    torch.manual_seed(42)
    mlp = TicketMLP(input_dim=384, hidden_dim=128, num_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    print("\n=== CLASSIFIER 2: MINILM + PYTORCH MLP TRAINING LOSS ===")
    mlp.train()
    for epoch in range(1, 121):
        optimizer.zero_grad()
        logits = mlp(X_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}: loss={loss.item():.4f}")

    mlp.eval()
    with torch.no_grad():
        tr_logits = mlp(X_tr)
        tr_pred_idx = tr_logits.argmax(dim=1).numpy()
        tr_macro = f1_score(y_all[train_idx], tr_pred_idx, average="macro")

        te_logits = mlp(X_te)
        te_pred_idx = te_logits.argmax(dim=1).numpy()

    pred2 = [classes[i] for i in te_pred_idx]
    macro2 = f1_score(test_df["category"], pred2, average="macro")
    print(f"\nMLP Train Macro-F1: {tr_macro:.4f}, Test Macro-F1: {macro2:.4f}")
    print(classification_report(test_df["category"], pred2, digits=4))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(test_df["category"], pred2, labels=classes))

    torch.save({"state_dict": mlp.state_dict(), "classes": classes}, os.path.join("models", "ticket_mlp_v1.pt"))

    # Error analysis
    print("\n=== ERROR ANALYSIS (TEST SET) ===")
    err1 = [i for i in range(len(test_df)) if pred1[i] != test_df.loc[i, "category"]]
    err2 = [i for i in range(len(test_df)) if pred2[i] != test_df.loc[i, "category"]]
    print(f"TF-IDF errors: {len(err1)}, MLP errors: {len(err2)}")
    for i in err1[:5]:
        print(f"[TF-IDF] true={test_df.loc[i, 'category']} pred={pred1[i]} | {test_df.loc[i, 'ticket_text']}")
    for i in err2[:5]:
        print(f"[MLP] true={test_df.loc[i, 'category']} pred={pred2[i]} | {test_df.loc[i, 'ticket_text']}")

    # Quick check of classify_ticket
    global _TFIDF_CLF
    _TFIDF_CLF = pipe
    cat, conf = classify_ticket("my order has not arrived and it is late")
    print(f"\nclassify_ticket('my order has not arrived and it is late') -> ({cat}, {conf:.4f})")


if __name__ == "__main__":
    run_text_pipeline()
