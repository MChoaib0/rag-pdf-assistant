# generator.py

import ollama


def build_prompt(question: str, retrieved_docs) -> str:
    context = "\n\n".join(
        [
            f"Source page: {doc.metadata.get('page_label', doc.metadata.get('page', 'unknown'))}\n"
            f"{doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    prompt = f"""
You are a helpful assistant answering questions about the book Deep Learning from Scratch.

Use ONLY the context below to answer the question.
Write a clear answer in 3-6 sentences.
Do not just repeat the question.
If the context does not contain enough information, say:
"I don't know based on the provided document."

Context:
{context}

Question:
{question}

Helpful answer:
"""

    return prompt


def generate_answer(question: str, retrieved_docs, model_name: str = "llama3.2:1b") -> str:
    prompt = build_prompt(question, retrieved_docs)

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2
        }
    )

    return response["message"]["content"]