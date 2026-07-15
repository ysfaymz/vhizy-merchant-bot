import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class KnowledgeBase:
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.documents = self._load_documents()
        self.model = SentenceTransformer("intfloat/multilingual-e5-small")

        passages = [f"passage: {doc['content']}" for doc in self.documents]
        self.doc_embeddings = self.model.encode(passages, normalize_embeddings=True)

    def _load_documents(self):
        with open(self.data_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def search(self, query, top_k=3):
        query_text = f"query: {query}"
        query_embedding = self.model.encode([query_text], normalize_embeddings=True)
        similarities = cosine_similarity(query_embedding, self.doc_embeddings)[0]

        top_indices = similarities.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score > 0.75:
                results.append({
                    "content": self.documents[idx]["content"],
                    "category": self.documents[idx]["category"],
                    "score": round(score, 3),
                })

        if not results or results[0]["score"] < 0.8:
            self._log_gap(query)

        return results

    def _log_gap(self, query):
        with open("gap_log.txt", "a", encoding="utf-8") as f:
            f.write(f"{query}\n")