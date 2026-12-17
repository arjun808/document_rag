from functools import lru_cache
import uuid
from app.services.vector_store import get_vector_store
from langchain_core.messages import HumanMessage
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
def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=settings.llm_temperature,
    )


def _format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        page = f", page {m['page']}" if m.get("page") is not None else ""
        parts.append(f"[{i}] ({m.get('filename')}{page})\n{d.page_content}")
    return "\n\n".join(parts)


async def answer_question(
    question: str,
    doc_id: str | None,
    top_k: int,
    thread_id: str | None = None,
) -> AnswerOut:
    from app.services.rag_graph import rag_graph

    final_state = await rag_graph.ainvoke(
        {
            "question": question,
            "doc_id": doc_id,
            "top_k": top_k,
            "messages": [HumanMessage(content=question)],
        },
        config={"configurable": {"thread_id": thread_id or str(uuid.uuid4())}},
    )
    docs = final_state.get("docs", [])
    sources = [
        Source(
            filename=d.metadata.get("filename", "unknown"),
            page=d.metadata.get("page"),
            snippet=d.page_content[:200],
        )
        for d in docs
    ]
    return AnswerOut(answer=final_state["answer"], sources=sources)