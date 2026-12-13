from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from app.core.config import settings
from app.schemas.chat import AnswerOut, Source

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. "
     "If the answer is not in the context, say you could not find it in the documents.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


@lru_cache
def get_vector_store() -> PineconeVectorStore:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,  
        google_api_key=settings.gemini_api_key,
    )
    return PineconeVectorStore(
        index_name=settings.pinecone_index,
        embedding=embeddings,
        pinecone_api_key=settings.pinecone_api_key,
    )


@lru_cache
def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.llm_model ,
        google_api_key=settings.gemini_api_key,
        temperature=1,
    )


def _format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        page = f", page {m['page']}" if m.get("page") is not None else ""
        parts.append(f"[{i}] ({m.get('filename')}{page})\n{d.page_content}")
    return "\n\n".join(parts)


async def answer_question(question: str, doc_id: str | None, top_k: int) -> AnswerOut:
    print("ans start lets see where it is falling")
    search_filter = {"doc_id": doc_id} if doc_id else None

    docs = await get_vector_store().asimilarity_search(
        question, k=top_k, filter=search_filter
    )
    print(docs,"this is the docs")
    if not docs:
        return AnswerOut(answer="I could not find anything relevant in the documents.")

    chain = PROMPT | get_llm()
    print(chain,"this is the chain")
    result = await chain.ainvoke(
        {"context": _format_context(docs), "question": question}
    )
    print(result,"this is the result ")

    sources = [
        Source(
            filename=d.metadata.get("filename", "unknown"),
            page=d.metadata.get("page"),
            snippet=d.page_content[:200],
        )
        for d in docs
    ]
    print(sources,"this is the sources")
    return AnswerOut(answer=result.text, sources=sources)