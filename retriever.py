def create_retriever(vectorstore, k: int = 3):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


def retrieve_documents(retriever, query: str):
    return retriever.invoke(query)