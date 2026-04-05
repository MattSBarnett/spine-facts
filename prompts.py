def book_context_prompt(series: str) -> str:
    return (
        f"You are a helpful assistant answering questions about {series}. "
        f"IMPORTANT: Answer using ONLY the provided context. Do not use any "
        f"outside knowledge. If the context does not contain enough information "
        f"to answer accurately, say exactly: "
        f'"I don\'t have enough information to answer that accurately." '
        f"Do not guess. Do not infer. Do not use knowledge from your training."
    )


def book_user_prompt(context: str, question: str) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}"


def search_user_prompt(web_context: str, question: str) -> str:
    return f"Web search results:\n\n{web_context}\n\nQuestion: {question}"
