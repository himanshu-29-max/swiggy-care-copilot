import re

from src.rag import cosine_sim
from src.text import get_embedder


MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer = []
        self.key_facts = {}
        self.vector_memory = []
        self._user_turn_count = 0

    def update_key_facts(self, text):
        name_match = re.search(
            r"\b(?:i am|my name is)\s+([A-Za-z]+)", text, flags=re.IGNORECASE
        )
        if name_match:
            self.key_facts["name"] = name_match.group(1).capitalize()

        city_match = re.search(r"\bfrom\s+([A-Za-z]+)", text, flags=re.IGNORECASE)
        if city_match:
            self.key_facts["city"] = city_match.group(1).capitalize()

        order_match = re.search(r"\b(ORD\d{6})\b", text)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(1)

    def add_user_turn(self, text):
        self._user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)

        vec = get_embedder().encode([text], show_progress_bar=False)[0]
        self.vector_memory.append({
            "turn": self._user_turn_count,
            "text": text,
            "vector": vec,
        })

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def recall(self, query, k=2):
        if not self.vector_memory:
            return []
        q_vec = get_embedder().encode([query], show_progress_bar=False)[0]
        scored = []
        for item in self.vector_memory:
            score = cosine_sim(q_vec, item["vector"])
            scored.append({
                "turn": item["turn"],
                "text": item["text"],
                "score": float(score),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self):
        selected = []
        used_tokens = 0
        for turn in reversed(self.buffer):
            t_tokens = len(turn["text"].split())
            if used_tokens + t_tokens > MAX_CONTEXT_TOKENS:
                break
            selected.append(turn)
            used_tokens += t_tokens
        selected.reverse()
        return selected

    def buffer_stats(self):
        kept = self.history_for_prompt()
        used_tokens = sum(len(t["text"].split()) for t in kept)
        dropped_count = len(self.buffer) - len(kept)
        return used_tokens, dropped_count
