import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
import chromadb

# --- Configuration ---
DOCS_FOLDER = "./docs"
CHROMA_FOLDER = "./storage"
CHROMA_COLLECTION = "book_lore"

# --- Use local embeddings, no API key needed ---
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Disable the default LLM in LlamaIndex
# We'll use our own Ollama client in the API
Settings.llm = None


def get_index():
    """
    Load index from storage if it exists,
    otherwise build it from the docs folder.
    """
    chroma_client = chromadb.PersistentClient(path=CHROMA_FOLDER)
    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    if os.path.exists(os.path.join(CHROMA_FOLDER, "docstore.json")):
        print("Loading existing index...")
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=CHROMA_FOLDER,
        )
        index = load_index_from_storage(storage_context)
        print("Index loaded.")
    else:
        print("Building index from documents...")
        documents = SimpleDirectoryReader(
            DOCS_FOLDER,
            recursive=True,
            required_exts=[".md"],
        ).load_data()

        print(f"Found {len(documents)} document(s).")

        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
        )
        index.storage_context.persist(persist_dir=CHROMA_FOLDER)
        print("Index built and saved.")

    return index


def retrieve_context(index, question: str, top_k: int = 3) -> str:
    """
    Retrieve the most relevant chunks for a given question.
    Returns them as a single string to inject into the prompt.
    """
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(question)

    if not nodes:
        return ""

    context_parts = []
    for node in nodes:
        context_parts.append(node.get_content())

    return "\n\n---\n\n".join(context_parts)