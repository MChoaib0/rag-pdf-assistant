# main.py

from loader import load_and_split
from vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    vector_store_exists,
)
from retriever import create_retriever, retrieve_documents
from generator import generate_answer


PDF_PATH = "data/Deep_Learning.pdf"


def setup_rag_pipeline():
    """
    Load or create the FAISS vector store, then create a retriever.
    """

    if vector_store_exists():
        print("\nLoading existing FAISS vector store...")
        vectorstore = load_vector_store()

    else:
        print("\nNo FAISS vector store found. Creating one...")

        docs = load_and_split(PDF_PATH)
        print(f"Loaded and split into {len(docs)} chunks")

        vectorstore = create_vector_store(docs)
        save_vector_store(vectorstore)

    retriever = create_retriever(vectorstore, k=5)

    return retriever


def run_cli():
    """
    Run an interactive CLI loop for asking questions.
    """

    retriever = setup_rag_pipeline()

    print("\nRAG assistant is ready.")
    print("Ask questions about the PDF.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        query = input("Your question: ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not query:
            print("Please enter a question.\n")
            continue

        if len(query.split()) < 3:
            query = f"Explain this concept from the document: {query}"

        retrieved_docs = retrieve_documents(retriever, query)

        print("\n--- Retrieved Sources ---")
        for i, doc in enumerate(retrieved_docs, start=1):
            page = doc.metadata.get("page_label", doc.metadata.get("page", "unknown"))
            print(f"Source {i}: page {page}")

        answer = generate_answer(query, retrieved_docs)

        print("\n--- Answer ---")
        print(answer)
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    run_cli()