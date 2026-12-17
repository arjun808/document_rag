from functools import lru_cache

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings


@lru_cache
def get_vector_store() -> PineconeVectorStore:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.gemini_api_key,
    )
    pc = Pinecone(api_key=settings.pinecone_api_key)

    if not pc.has_index(settings.pinecone_index):
        dimension = len(embeddings.embed_query("dimension probe"))
        pc.create_index(    
            name=settings.pinecone_index,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )

    index = pc.Index(settings.pinecone_index)
    return PineconeVectorStore(index=index, embedding=embeddings)


def rerank_documents(query: str, docs: list[Document], top_n: int) -> list[Document]:
    if not docs:
        return []

    pc = Pinecone(api_key=settings.pinecone_api_key)
    result = pc.inference.rerank(
        model=settings.rerank_model,
        query=query,
        documents=[d.page_content for d in docs],
        top_n=min(top_n, len(docs)),
        return_documents=False,
    )
    return [docs[item.index] for item in result.data]