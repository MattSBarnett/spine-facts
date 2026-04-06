import os
import logging
import chromadb
import json
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Document,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from config import CHROMA_BASE_FOLDER, EMBEDDING_MODEL, SIMILARITY_THRESHOLD, HF_TOKEN

# Set HuggingFace token before model is loaded
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

logging.getLogger("llama_index").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
Settings.llm = None

# Cache of loaded indexes — avoids reloading on every request
_index_cache: dict = {}
_indexed_urls: dict[str, set] = {}


def _get_series_storage_path(series: str) -> str:
    """Return the storage path for a given series."""
    return os.path.join(CHROMA_BASE_FOLDER, series)


def _get_chroma_collection_name(series: str) -> str:
    """Return a safe ChromaDB collection name for a series."""
    return series.lower().replace(" ", "_").replace("-", "_")


def get_index(series: str) -> VectorStoreIndex:
    """
    Load index for a series from cache or storage.
    Creates a new empty index if none exists yet.
    """
    if series in _index_cache:
        logger.info(f"Returning cached index for series: {series}")
        return _index_cache[series]

    storage_path = _get_series_storage_path(series)
    collection_name = _get_chroma_collection_name(series)

    os.makedirs(storage_path, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=storage_path)
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    docstore_path = os.path.join(storage_path, "docstore.json")

    if os.path.exists(docstore_path):
        logger.info(f"Loading existing index for series: {series}")
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=storage_path,
        )
        index = load_index_from_storage(storage_context)
        logger.info(f"Index loaded for series: {series}")

        _indexed_urls[series] = _load_indexed_urls(series)
        logger.info(
            f"Restored {len(_indexed_urls[series])} indexed URLs for series: {series}"
        )

    else:
        logger.info(f"Creating new empty index for series: {series}")
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(
            [],
            storage_context=storage_context,
        )
        index.storage_context.persist(persist_dir=storage_path)
        logger.info(f"Empty index created for series: {series}")
        _indexed_urls[series] = set()

    _index_cache[series] = index
    return index


def retrieve_context(
    index: VectorStoreIndex, question: str, top_k: int = 3
) -> tuple[str, float]:
    """
    Retrieve the most relevant chunks for a given question.
    Returns a tuple of (context string, best similarity score).
    Score of 0.0 means nothing was found.
    """
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(question)

    if not nodes:
        return "", 0.0

    best_score = max(node.score for node in nodes if node.score is not None)
    logger.info(
        f"Best similarity score: {best_score:.3f} (threshold: {SIMILARITY_THRESHOLD})"
    )

    if best_score < SIMILARITY_THRESHOLD:
        logger.info("Score below threshold - result not reliable enough")
        return "", best_score

    context_parts = [node.get_content() for node in nodes]
    return "\n\n---\n\n".join(context_parts), best_score


def is_already_indexed(series: str, url: str) -> bool:
    """
    Check if a URL has already been indexed using in-memory tracking.
    """
    if url in _indexed_urls.get(series, set()):
        logger.info(f"URL already indexed, skipping: {url}")
        return True
    return False


def add_to_index(
    index: VectorStoreIndex, series: str, content: str, source_url: str
) -> None:
    """
    Add new content to an existing series index.
    Skips if the URL has already been indexed.
    """
    if is_already_indexed(series, source_url):
        return

    storage_path = _get_series_storage_path(series)

    document = Document(
        text=content,
        metadata={
            "series": series,
            "source": source_url,
            "source_type": "web_cache",
        },
    )

    logger.info(f"Adding document to index for series: {series} from {source_url}")
    index.insert(document)
    index.storage_context.persist(persist_dir=storage_path)

    # Track the URL in memory and persist to disk
    if series not in _indexed_urls:
        _indexed_urls[series] = set()
    _indexed_urls[series].add(source_url)
    _save_indexed_urls(series)

    logger.info("Document added and index persisted.")


def _get_urls_file_path(series: str) -> str:
    """Return path to the URLs tracking file for a series."""
    return os.path.join(_get_series_storage_path(series), "indexed_urls.json")


def _load_indexed_urls(series: str) -> set:
    """Load indexed URLs from disk."""
    path = _get_urls_file_path(series)
    if os.path.exists(path):
        with open(path, "r") as f:
            return set(json.load(f))
    return set()


def _save_indexed_urls(series: str) -> None:
    """Save indexed URLs to disk."""
    path = _get_urls_file_path(series)
    with open(path, "w") as f:
        json.dump(list(_indexed_urls.get(series, set())), f)
