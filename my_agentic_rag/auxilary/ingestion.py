import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_azure_ai.vectorstores import AzureSearch
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv(override=True)

COLLECTION_NAME = "agentic_rag"
# Next to this file, so ingestion and retrieval use the same database whatever folder they are run from.
PERSIST_DIRECTORY = str(Path(__file__).parent / ".local_chroma_vector_db")

open_ai_embeddings = OpenAIEmbeddings(

    # Note - If we copy the URL from Foundry IQ (Azure AI Search),
    # we will get only https://crs-poc-deployed-models.services.ai.azure.com
    # We need to append '/openai/v1/' to it, and make https://crs-poc-deployed-models.services.ai.azure.com/openai/v1/

    base_url="https://crs-poc-deployed-models.services.ai.azure.com/openai/v1/",
    api_key=os.getenv("AZURE_FOUNDRY_EMBEDDING_3_SMALL_KEY"),
    model="text-embedding-3-small"
)

azure_search = AzureSearch(
    embedding_function=open_ai_embeddings.embed_query,
    azure_search_endpoint="https://crs-poc-knowledge-base.search.windows.net",
    azure_search_key=os.environ["AZURE_SEARCH_KEY"],
    index_name="llm_knowledge_base"
)


def filter_complex_metadata(documents: list[Document]) -> list[Document]:
    """Keeps only metadata values Chroma can store: str, int, float, bool."""
    for document in documents:
        document.metadata = {
            key: value for key, value in document.metadata.items() if isinstance(value, (str, int, float, bool))
        }
    return documents


def ingest_my_data() -> int:
    urls = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
    ]

    docs = [
        UnstructuredLoader(web_url=url, chunking_strategy="basic", max_characters=1000000).load() for url in urls
    ]

    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )

    doc_splits = text_splitter.split_documents(docs_list)

    # Unstructured adds list values (e.g. "languages": ["eng"]) that Chroma metadata cannot store.
    doc_splits = filter_complex_metadata(doc_splits)

    # Empty the index, so running this again does not store every chunk twice.
    # AzureSearch has no get() (that is Chroma's API), so list the ids with its Azure SearchClient.
    # search_text=None matches every document; select=["id"] returns only the id field.
    existing_ids = [doc["id"] for doc in azure_search.client.search(search_text=None, select=["id"])]
    if existing_ids:
        azure_search.delete(ids=existing_ids)

    azure_search.add_documents(doc_splits)

    print(f"Data ingestion complete: {len(docs_list)} documents, {len(doc_splits)} chunks.")

    return len(docs_list)

if __name__ == '__main__':

    print("\n\nData ingestion to Azure AI Search started.")

    ingest_my_data()

    print("\n\nData ingestion to Azure AI Search complete.")


