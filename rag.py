# rag.py - Retrieval-Augmented Generation (RAG) for Sahulat.
# Idea: turn text into vectors (embeddings), then find the pieces whose meaning is closest to the question.
from collections import Counter
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

DATA = Path(__file__).parent / "data"


class FastEmbedEmbeddings(Embeddings):
    """Small local embedding model (no API key, no GPU). Downloads once on first use."""

    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text):
        return next(iter(self.model.embed([text]))).tolist()


def policy_documents():
    """One document per bullet of the policy FAQ, labelled with its section."""
    docs, section = [], ""
    for line in (DATA / "sahulat_policies_faq.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("- "):
            docs.append(Document(page_content=f"{section}: {line[2:].strip()}",
                                 metadata={"type": "policy", "section": section}))
    return docs


def review_documents():
    """One document per provider that summarises what customers say about them."""
    reviews = pd.read_csv(DATA / "reviews.csv")
    bookings = pd.read_csv(DATA / "bookings.csv")[["booking_id", "provider_id"]]
    providers = pd.read_csv(DATA / "providers.csv")
    services = pd.read_csv(DATA / "services.csv")[["service_id", "service_name"]]
    info = providers.merge(services, on="service_id")[["provider_id", "provider_name", "service_name"]]
    data = reviews.merge(bookings, on="booking_id").merge(info, on="provider_id")

    docs = []
    for pid, g in data.groupby("provider_id"):
        common = Counter(g["comment"]).most_common(3)
        said = "; ".join(f"'{text}' ({n}x)" for text, n in common)
        content = (f"Provider {g['provider_name'].iloc[0]} ({pid}), {g['service_name'].iloc[0]}. "
                   f"{len(g)} reviews, average rating {g['rating'].mean():.1f}. Customers say: {said}")
        docs.append(Document(page_content=content, metadata={"type": "review", "provider_id": pid}))
    return docs


_store = None


def get_store(embeddings=None):
    """Build the vector store once (about 200 documents, takes a few seconds)."""
    global _store
    if _store is None:
        _store = InMemoryVectorStore(embeddings or FastEmbedEmbeddings())
        _store.add_documents(policy_documents() + review_documents())
    return _store


def search_policy(query: str, k: int = 3) -> dict:
    hits = get_store().similarity_search(query, k=k, filter=lambda d: d.metadata["type"] == "policy")
    return {"ok": True, "policies": [{"section": d.metadata["section"], "text": d.page_content.split(": ", 1)[1]}
                                     for d in hits]}


def search_reviews(query: str, provider_id: str = "", k: int = 3) -> dict:
    pid = provider_id.strip().upper()
    hits = get_store().similarity_search_with_score(
        query, k=k, filter=lambda d: d.metadata["type"] == "review" and (not pid or d.metadata["provider_id"] == pid))
    if not hits:
        return {"ok": False, "error": "No reviews found."}
    return {"ok": True, "results": [{"provider_id": d.metadata["provider_id"], "summary": d.page_content,
                                     "score": round(float(s), 3)} for d, s in hits]}