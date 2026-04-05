import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from rag import get_index, retrieve_context
from search import search_and_format
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI()

client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL"),
    api_key=os.getenv("OLLAMA_API_KEY"),
)

# Book configuration
BOOK_TITLE = os.getenv("BOOK_TITLE", "Unknown Book")
BOOK_AUTHOR = os.getenv("BOOK_AUTHOR", "Unknown Author")

# Load index once on startup
print("Initialising RAG index...")
index = get_index()
print("Ready.")

# Serve the frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")


class Question(BaseModel):
    text: str


@app.get("/")
async def root():
    return {
        "status": "running",
        "message": "Book Lore RAG Bot",
        "book": BOOK_TITLE,
        "author": BOOK_AUTHOR,
    }


@app.get("/ui")
async def serve_frontend():
    return FileResponse("frontend/index.html")


@app.post("/ask")
async def ask_general(question: Question):
    try:
        response = client.chat.completions.create(
            model=os.getenv("OLLAMA_MODEL"),
            messages=[{"role": "user", "content": question.text}],
            max_tokens=1024,
        )
        return {"answer": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/book/ask")
async def ask_book(question: Question):
    if not question.text.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        context = retrieve_context(index, question.text)

        if context:
            system_prompt = f"""You are a helpful assistant answering questions 
            about {BOOK_TITLE} by {BOOK_AUTHOR}.

            IMPORTANT: Answer using ONLY the provided context. Do not use any 
            outside knowledge. If the context does not contain enough information 
            to answer accurately, say exactly: "I don't have enough information 
            in my notes to answer that accurately."

            Do not guess. Do not infer. Do not use knowledge from your training."""

            user_prompt = f"""Context from the books:
            {context}

            Question: {question.text}"""

        else:
            system_prompt = f"""You are a helpful assistant with knowledge 
            about {BOOK_TITLE} by {BOOK_AUTHOR}."""
            user_prompt = question.text

        response = client.chat.completions.create(
            model=os.getenv("OLLAMA_MODEL"),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
        )

        return {
            "answer": response.choices[0].message.content,
            "context_found": bool(context),
            "context_used": context,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search/ask")
async def ask_with_search(question: Question):
    if not question.text.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        logger.info(f"Question received: {question.text}")
        web_context = await search_and_format(question.text)

        if web_context:
            system_prompt = """You are a helpful assistant. Answer the user's 
question using ONLY the provided web search results as context. 
Cite which source your answer comes from where possible.
If the search results don't contain enough information, say so clearly."""

            user_prompt = f"""Web search results:

{web_context}

Question: {question.text}"""

        else:
            system_prompt = "You are a helpful assistant."
            user_prompt = question.text

        logger.info("Sending to Ollama...")

        response = client.chat.completions.create(
            model=os.getenv("OLLAMA_MODEL"),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
        )

        answer = response.choices[0].message.content
        logger.info(f"Answer generated: {answer[:100]}...")

        return {
            "answer": answer,
            "web_context": web_context,
            "question": question.text,
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))