import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
BOOK_TITLE = os.getenv("BOOK_TITLE", "Unknown Book")
BOOK_AUTHOR = os.getenv("BOOK_AUTHOR", "Unknown Author")
SEARXNG_URL = os.getenv("SEARXNG_URL")
DOCS_FOLDER = os.getenv("DOCS_FOLDER", "./docs")
CHROMA_FOLDER = os.getenv("CHROMA_FOLDER", "./storage")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "book_lore")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")