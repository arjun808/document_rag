from typing import Annotated, Literal, TypedDict

from fastapi.concurrency import run_in_threadpool
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.core.config import settings
from app.services.rag import _format_context, get_llm
from app.services.vector_store import get_vector_store, rerank_documents


class RouteDecision(BaseModel):
    intent: Literal["chitchat", "document_qa", "unclear"] = Field(
        description=(
            "chitchat: greetings, thanks, or casual conversation not needing documents; "
            "document_qa: questions about uploaded documents or facts in them; "
            "unclear: too vague or ambiguous to answer without clarification."
        )
    )


class RAGState(TypedDict):
    question: str
    search_query: str
    doc_id: str | None
    top_k: int
    intent: Literal["chitchat", "document_qa", "unclear"]
    docs: list[Document]
    answer: str
    messages: Annotated[list[AnyMessage], add_messages]


ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Classify the user's message into chitchat, document_qa, or unclear."),
    ("human", "{question}"),
])


async def route_query(state: RAGState) -> dict:
    router_llm = get_llm().with_structured_output(RouteDecision)
    decision: RouteDecision = await (ROUTER_PROMPT | router_llm).ainvoke(
        {"question": state["question"]}
    )
    return {"intent": decision.intent}


async def chitchat_node(state: RAGState) -> dict:
    result = await get_llm().ainvoke(
        f"Reply briefly and politely to this greeting or casual message: {state['question']}"
    )
    return {"answer": result.text, "docs": [], "messages": [AIMessage(content=result.text)]}


async def clarify_node(state: RAGState) -> dict:
    msg = "Could you please clarify what you'd like to know from the uploaded documents?"
    return {
        "answer": msg,
        "docs": [],
        "messages": [AIMessage(content=msg)],
    }


CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the conversation history and the latest user question, "
        "rewrite the question into a standalone search query for document retrieval. "
        "Do NOT answer the question; return only the rewritten query.",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])


async def condense_question_node(state: RAGState) -> dict:
    history = _recent_history(state.get("messages", []))
    if not history:
        return {"search_query": state["question"]}

    result = await (CONDENSE_PROMPT | get_llm()).ainvoke(
        {"chat_history": history, "question": state["question"]}
    )
    return {"search_query": result.text.strip() or state["question"]}


async def retrieve_node(state: RAGState) -> dict:
    query = state.get("search_query") or state["question"]
    search_filter = {"doc_id": state["doc_id"]} if state["doc_id"] else None
    candidate_k = state["top_k"] * settings.rerank_fetch_multiplier
    docs = await get_vector_store().asimilarity_search(
        query, k=candidate_k, filter=search_filter
    )
    return {"docs": docs}


async def rerank_node(state: RAGState) -> dict:
    query = state.get("search_query") or state["question"]
    reranked = await run_in_threadpool(
        rerank_documents, query, state["docs"], state["top_k"]
    )
    return {"docs": reranked}


RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question using ONLY the context below and the conversation history. "
        "If the answer is not in the context, say you could not find it in the documents.\n\n"
        "Context:\n{context}",
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])


def _recent_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    prior = messages[:-1]
    if not prior:
        return []
    return trim_messages(
        prior,
        max_tokens=settings.max_history_tokens,
        strategy="last",
        token_counter=get_llm(),
        start_on="human",
        allow_partial=False,
    )


async def generate_node(state: RAGState) -> dict:
    docs = state["docs"]
    if not docs:
        msg = "I could not find anything relevant in the documents."
        return {"answer": msg, "messages": [AIMessage(content=msg)]}

    result = await (RAG_PROMPT | get_llm()).ainvoke(
        {
            "context": _format_context(docs),
            "chat_history": _recent_history(state.get("messages", [])),
            "question": state["question"],
        }
    )
    return {"answer": result.text, "messages": [AIMessage(content=result.text)]}


builder = StateGraph(RAGState)
builder.add_node("route_query", route_query)
builder.add_node("chitchat", chitchat_node)
builder.add_node("clarify", clarify_node)
builder.add_node("condense_question", condense_question_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("rerank", rerank_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "route_query")
builder.add_conditional_edges(
    "route_query",
    lambda state: state["intent"],
    {
        "chitchat": "chitchat",
        "unclear": "clarify",
        "document_qa": "condense_question",
    },
)
builder.add_edge("chitchat", END)
builder.add_edge("clarify", END)
builder.add_edge("condense_question", "retrieve")
builder.add_edge("retrieve", "rerank")
builder.add_edge("rerank", "generate")
builder.add_edge("generate", END)

checkpointer = InMemorySaver()
rag_graph = builder.compile(checkpointer=checkpointer)
