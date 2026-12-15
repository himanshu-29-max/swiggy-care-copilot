import json
import os
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.text import get_embedder


STORE_PATH = os.path.join("data", "processed", "policy_store.json")


def chunk_by_section(path="data/raw/policies.md"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"(?=^## P\d+)", text, flags=re.MULTILINE)
    chunks = []
    for part in parts:
        part = part.strip()
        m = re.match(r"^## (P\d+)", part)
        if m:
            chunks.append({"id": m.group(1), "text": part})
    return chunks


def chunk_fixed_size(path="data/raw/policies.md", chunk_size=200):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = []
    for idx, start in enumerate(range(0, len(text), chunk_size)):
        chunks.append({"id": f"F{idx:03d}", "text": text[start : start + chunk_size]})
    return chunks


def cosine_sim(a, b):
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def build_and_save_store(path="data/raw/policies.md", out_path=STORE_PATH):
    chunks = chunk_by_section(path)
    embedder = get_embedder()
    vecs = embedder.encode([c["text"] for c in chunks], show_progress_bar=False)
    assert vecs.shape[1] == 384, f"Expected 384 dims, got {vecs.shape[1]}"

    store = []
    for c, v in zip(chunks, vecs):
        store.append({"id": c["id"], "text": c["text"], "vector": v.tolist()})

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    return store


def load_store(path=STORE_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve(query, k=3, store=None):
    if store is None:
        store = load_store()
    embedder = get_embedder()
    q_vec = embedder.encode([query], show_progress_bar=False)[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append({"id": entry["id"], "text": entry["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(query, chunks, k=3):
    q_words = {
        w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in ENGLISH_STOP_WORDS
    }
    scored = []
    for c in chunks:
        c_words = set(re.findall(r"[a-z0-9]+", c["text"].lower()))
        overlap = len(q_words & c_words)
        scored.append({"id": c["id"], "text": c["text"], "score": overlap})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]


if __name__ == "__main__":
    sec_chunks = chunk_by_section()
    fix_chunks = chunk_fixed_size()
    print(f"Section chunks: {len(sec_chunks)}")
    print(f"Fixed-size chunks (200 chars): {len(fix_chunks)}")
    print("\nSample fixed-size chunks (showing mid-word/mid-sentence cuts):")
    for idx in [1, 3, 5]:
        print(f"--- {fix_chunks[idx]['id']} ---")
        print(repr(fix_chunks[idx]["text"]))

    embedder = get_embedder()
    sec_vecs = embedder.encode([c["text"] for c in sec_chunks], show_progress_bar=False)
    fix_vecs = embedder.encode([c["text"] for c in fix_chunks], show_progress_bar=False)
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384

    # Verify cosine_sim against sklearn on 24 pairs
    max_diff = 0.0
    for i in range(len(sec_chunks)):
        for j in range(2):
            mine = cosine_sim(sec_vecs[i], sec_vecs[(i + j + 1) % len(sec_chunks)])
            sk = float(
                cosine_similarity(
                    sec_vecs[i].reshape(1, -1),
                    sec_vecs[(i + j + 1) % len(sec_chunks)].reshape(1, -1),
                )[0, 0]
            )
            diff = abs(mine - sk)
            if diff > max_diff:
                max_diff = diff
    assert max_diff < 1e-6, f"cosine_sim diff too high: {max_diff}"
    print(f"\nMax cosine_sim diff vs sklearn (24 pairs): {max_diff:.2e}")

    store = build_and_save_store()
    fix_store = [
        {"id": c["id"], "text": c["text"], "vector": v.tolist()}
        for c, v in zip(fix_chunks, fix_vecs)
    ]
    sec_text_map = {c["id"]: c["text"] for c in sec_chunks}

    def fixed_matches_policy(chunk_text, policy_id):
        # A 200-char chunk overlaps the policy if at least 25 chars of it appear in the policy body
        body = sec_text_map[policy_id]
        snippet = chunk_text.strip()
        if len(snippet) < 20:
            return snippet in body
        return (snippet[:40] in body) or (snippet[-40:] in body)

    def fixed_top_policy(chunk_text):
        best_pid = "NONE"
        best_ov = 0
        for pid, body in sec_text_map.items():
            # simple overlap count of 20-char windows
            ov = sum(1 for s in range(0, len(chunk_text), 20) if chunk_text[s : s + 20] in body)
            if ov > best_ov:
                best_ov = ov
                best_pid = pid
        return best_pid

    sec_h1 = sec_h3 = 0
    fix_h1 = fix_h3 = 0
    kw_h1 = kw_h3 = 0

    print("\n=== RETRIEVAL EVALUATION (12 QUESTIONS) ===")
    for idx, (q, gold) in enumerate(EVAL_QUESTIONS, 1):
        r_sec = retrieve(q, k=3, store=store)
        r_fix = retrieve(q, k=3, store=fix_store)
        r_kw = keyword_retrieve(q, sec_chunks, k=3)

        sec_ids = [r["id"] for r in r_sec]
        if sec_ids[0] == gold:
            sec_h1 += 1
        if gold in sec_ids:
            sec_h3 += 1

        if fixed_matches_policy(r_fix[0]["text"], gold):
            fix_h1 += 1
        if any(fixed_matches_policy(r["text"], gold) for r in r_fix):
            fix_h3 += 1

        kw_ids = [r["id"] for r in r_kw]
        if kw_ids[0] == gold:
            kw_h1 += 1
        if gold in kw_ids:
            kw_h3 += 1

        fix_top_p = fixed_top_policy(r_fix[0]["text"])
        print(
            f"Q{idx:02d} ({gold}): sec={sec_ids[0]} ({r_sec[0]['score']:.3f}) | "
            f"fix={fix_top_p} ({r_fix[0]['score']:.3f}) | kw={kw_ids[0]} (ov={r_kw[0]['score']})"
        )

    print(f"\nSection Chunker: hit@1={sec_h1}/12 ({sec_h1/12*100:.1f}%), hit@3={sec_h3}/12 ({sec_h3/12*100:.1f}%)")
    print(f"Fixed-Size (200c): hit@1={fix_h1}/12 ({fix_h1/12*100:.1f}%), hit@3={fix_h3}/12 ({fix_h3/12*100:.1f}%)")
    print(f"Keyword Baseline: hit@1={kw_h1}/12 ({kw_h1/12*100:.1f}%), hit@3={kw_h3}/12 ({kw_h3/12*100:.1f}%)")

    oos = [
        "What is the capital of Australia?",
        "Recommend a good laptop under 60000 rupees",
        "How do I invest in mutual funds?",
    ]
    print("\n=== OUT-OF-SCOPE TOP-1 SCORES ===")
    for q in oos:
        r = retrieve(q, k=1, store=store)[0]
        print(f"{q} -> {r['id']} (score={r['score']:.4f})")
