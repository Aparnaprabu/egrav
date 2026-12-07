from __future__ import annotations

from typing import List, Optional, Tuple

import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from app.llm.client import LLMClient
from app.schemas import Passage


class PassageVectorStore:
    """FAISS-backed vector store supporting API embeddings, SentenceTransformers, or TF-IDF+SVD."""

    def __init__(
        self,
        embedding_mode: str = "tfidf_faiss",
        llm_client: Optional[LLMClient] = None,
        sentence_transformer_model: str = "allenai/scibert_scivocab_uncased",
    ) -> None:
        self.embedding_mode = embedding_mode
        self.llm_client = llm_client
        self.sentence_transformer_model = sentence_transformer_model
        self.passages: List[Passage] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self._st_model = None
        self._active_mode = "tfidf_faiss"

    async def build(self, passages: List[Passage]) -> str:
        self.passages = passages
        if not passages:
            return "empty"

        texts = [f"[{p.section}] {p.text}" for p in passages]
        vectors: Optional[np.ndarray] = None

        if self.embedding_mode in {"gemini", "openai"} and self.llm_client:
            # Batch in groups of 50
            all_vecs: List[List[float]] = []
            ok = True
            for i in range(0, len(texts), 50):
                embs = await self.llm_client.embed_texts(texts[i : i + 50])
                if not embs:
                    ok = False
                    break
                all_vecs.extend(embs)
            if ok and len(all_vecs) == len(texts):
                vectors = np.array(all_vecs, dtype="float32")
                self._active_mode = f"{self.embedding_mode}_faiss"

        if vectors is None and self.embedding_mode == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.sentence_transformer_model)
                vectors = self._st_model.encode(texts, convert_to_numpy=True).astype("float32")
                self._active_mode = f"sentence_transformers({self.sentence_transformer_model})"
            except Exception:
                vectors = None

        if vectors is None:
            vectors = self._fit_tfidf_dense(texts)
            self._active_mode = "tfidf_svd_faiss"

        faiss.normalize_L2(vectors)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        return self._active_mode

    def _fit_tfidf_dense(self, texts: List[str]) -> np.ndarray:
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=6000
        )
        sparse = self.vectorizer.fit_transform(texts)
        n_samples, n_features = sparse.shape
        n_comp = min(192, max(2, min(n_samples - 1, n_features - 1)))
        if n_samples >= 4 and n_features >= 4 and n_comp >= 2:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self.svd.fit_transform(sparse).astype("float32")
        else:
            dense = sparse.toarray().astype("float32")
        # Guard against zero-norm vectors
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        dense = np.where(norms == 0, 1e-6, dense)
        return dense

    async def query(self, query_text: str, top_k: int = 6) -> List[Tuple[Passage, float]]:
        if not self.index or not self.passages:
            return []

        q_vec: Optional[np.ndarray] = None
        if self._active_mode.startswith(("gemini_", "openai_")) and self.llm_client:
            embs = await self.llm_client.embed_texts([query_text])
            if embs:
                q_vec = np.array(embs, dtype="float32")
        elif self._st_model is not None:
            q_vec = self._st_model.encode([query_text], convert_to_numpy=True).astype("float32")
        elif self.vectorizer is not None:
            sparse = self.vectorizer.transform([query_text])
            if self.svd is not None:
                q_vec = self.svd.transform(sparse).astype("float32")
            else:
                q_vec = sparse.toarray().astype("float32")

        if q_vec is None:
            return []

        faiss.normalize_L2(q_vec)
        k = min(top_k, len(self.passages))
        scores, indices = self.index.search(q_vec, k)
        results: List[Tuple[Passage, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.passages[idx], round(float(score), 4)))
        return results
