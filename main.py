import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import get_index, retrieve_context, add_to_index
from search import search_and_format
from prompts import book_context_prompt, book_user_prompt, search_user_prompt
from llm import LLMClient
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from config import TRUSTED_DOMAINS

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()
llm = LLMClient()

app.mount("/static", StaticFiles(directory="frontend"), name="static")


class Question(BaseModel):
    text: str
    series: str


@app.get("/")
async def root():
    return {
        "status": "running",
        "message": "Book Lore RAG Bot",
    }


@app.get("/ui")
async def serve_frontend():
    return FileResponse("frontend/index.html")


@app.post("/ask")
async def ask(question: Question):
    if not question.text.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if not question.series.strip():
        raise HTTPException(status_code=400, detail="Series cannot be empty")

    try:
        logger.info(
            f"Question received: '{question.text}' for series: '{question.series}'"
        )

        # Step 1 - load the index for this series
        index = get_index(question.series)

        # Step 2 - query the index
        context, score = retrieve_context(index, question.text)

        if context:
            logger.info("Good RAG result found - answering from index")
            system_prompt = book_context_prompt(question.series)
            user_prompt = book_user_prompt(context, question.text)
            source = "rag"

        else:
            # Step 3 - fall back to web search
            logger.info("Weak RAG result - falling back to web search")
            enhanced_query = enhance_query(question.text, question.series)
            web_context, raw_results = await search_and_format(
                enhanced_query,
                include_domains=TRUSTED_DOMAINS,
            )

            if web_context:
                # Step 4 - save web results to index for future queries
                for result in raw_results[:3]:
                    content = result.get("content", "")
                    url = result.get("url", "")
                    if content and url:
                        add_to_index(index, question.series, content, url)

                system_prompt = book_context_prompt(question.series)
                user_prompt = search_user_prompt(web_context, question.text)
                source = "web"

            else:
                logger.info("No results from web search either")
                system_prompt = book_context_prompt(question.series)
                user_prompt = question.text
                source = "none"

        # Step 5 - generate answer
        answer = llm.chat(user_prompt=user_prompt, system_prompt=system_prompt)

        return {
            "answer": answer,
            "series": question.series,
            "source": source,
            "similarity_score": round(score, 3) if score else None,
        }

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


def enhance_query(question: str, series: str) -> str:
    """
    Enhance the query to target factual wiki content
    rather than discussion pages.
    """
    return f"{series} {question} wiki"
