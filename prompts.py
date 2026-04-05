def book_context_prompt(book_title: str, book_author: str) -> str:
    return (
        f"You are a helpful assistant answering questions about "
        f"{book_title} by {book_author}. "
        f"IMPORTANT: Answer using ONLY the provided context. Do not use any "
        f"outside knowledge. If the context does not contain enough information "
        f"to answer accurately, say exactly: "
        f'"I don\'t have enough information in my notes to answer that accurately." '
        f"Do not guess. Do not infer. Do not use knowledge from your training."
    )


def book_no_context_prompt(book_title: str, book_author: str) -> str:
    return (
        f"You are a helpful assistant with knowledge "
        f"about {book_title} by {book_author}."
    )


def book_user_prompt(context: str, question: str) -> str:
    return f"Context from the books:\n{context}\n\nQuestion: {question}"


SEARCH_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY "
    "the provided web search results as context. "
    "Cite which source your answer comes from where possible. "
    "If the search results don't contain enough information, say so clearly."
)


def search_user_prompt(web_context: str, question: str) -> str:
    return f"Web search results:\n\n{web_context}\n\nQuestion: {question}"
