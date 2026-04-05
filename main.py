import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from rag import get_index, retrieve_context
from search import search_and_format
from prompts import (
    book_context_prompt,
    book_no_context_prompt,
    book_user_prompt,
    SEARCH_SYSTEM_PROMPT,
    search_user_prompt,
)
from llm import LLMClient
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()
llm = LLMClient()

BOOK_TITLE = os.getenv("BOOK_TITLE", "Unknown Book")
BOOK_AUTHOR = os.getenv("BOOK_AUTHOR", "Unknown Author")

print("Initialising RAG index...")
index = get_index()
print("Ready.")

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
        answer = llm.chat(user_prompt=question.text)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/book/ask")
async def ask_book(question: Question):
    if not question.text.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        context = retrieve_context(index, question.text)

        if context:
            system_prompt = book_context_prompt(BOOK_TITLE, BOOK_AUTHOR)
            user_prompt = book_user_prompt(context, question.text)
        else:
            system_prompt = book_no_context_prompt(BOOK_TITLE, BOOK_AUTHOR)
            user_prompt = question.text

        answer = llm.chat(user_prompt=user_prompt, system_prompt=system_prompt)

        return {
            "answer": answer,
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
            system_prompt = SEARCH_SYSTEM_PROMPT
            user_prompt = search_user_prompt(web_context, question.text)
        else:
            system_prompt = None
            user_prompt = question.text

        answer = llm.chat(user_prompt=user_prompt, system_prompt=system_prompt)

        return {
            "answer": answer,
            "web_context": web_context,
            "question": question.text,
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))