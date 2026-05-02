# vector_store.py

import os
import re
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


FAISS_PATH = "faiss_index"


def clean_text(text: str) -> str:
    text = str(text)

    # Remove broken Unicode surrogate characters
    text = "".join(
        ch for ch in text
        if not (0xD800 <= ord(ch) <= 0xDFFF)
    )

    text = text.replace("\x00", " ")

    text = "".join(
        ch if ch.isprintable() or ch in ["\n", "\t"] else " "
        for ch in text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        clean_texts = [clean_text(text) for text in texts]

        embeddings = self.model.encode(
            clean_texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(
            clean_text(str(text)),
            convert_to_numpy=True
        )

        return embedding.tolist()


def get_embedding_model():
    return SentenceTransformerEmbeddings()


def create_vector_store(documents):
    texts = []
    metadatas = []

    for doc in documents:
        content = clean_text(doc.page_content)

        if not content:
            continue

        texts.append(content)
        metadatas.append(doc.metadata)

    print(f"Valid texts for FAISS: {len(texts)}")

    embedding_model = get_embedding_model()

    vectorstore = FAISS.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=metadatas
    )

    return vectorstore


def save_vector_store(vectorstore, path: str = FAISS_PATH):
    vectorstore.save_local(path)
    print(f"FAISS index saved to: {path}")


def load_vector_store(path: str = FAISS_PATH):
    embedding_model = get_embedding_model()

    vectorstore = FAISS.load_local(
        path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True
    )

    print(f"FAISS index loaded from: {path}")
    return vectorstore


def vector_store_exists(path: str = FAISS_PATH):
    return os.path.exists(path)