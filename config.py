import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
BOOK_TITLE = os.getenv("BOOK_TITLE", "Unknown Book")
BOOK_AUTHOR = os.getenv("BOOK_AUTHOR", "Unknown Author")
SEARXNG_URL = os.getenv("SEARXNG_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CHROMA_BASE_FOLDER = os.getenv("CHROMA_BASE_FOLDER", "./storage")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))
TRUSTED_SOURCES = os.getenv(
    "TRUSTED_SOURCES",
    "fandom.com,wikipedia.org,goodreads.com"
).split(",")