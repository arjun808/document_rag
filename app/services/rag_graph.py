from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.services.rag import PROMPT, _format_context, get_llm
from app.services.vector_store import get_vector_store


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
    doc_id: str | None
    top_k: int
    intent: Literal["chitchat", "document_qa", "unclear"]
    docs: list[Document]
    answer: str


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
    return {"answer": result.text, "docs": []} 


async def clarify_node(state: RAGState) -> dict:
    return {
        "answer": "Could you please clarify what you'd like to know from the uploaded documents?",
        "docs": [],
    }


async def retrieve_node(state: RAGState) -> dict:
    search_filter = {"doc_id": state["doc_id"]} if state["doc_id"] else None
    docs = await get_vector_store().asimilarity_search(
        state["question"], k=state["top_k"], filter=search_filter
    )
    return {"docs": docs}


async def generate_node(state: RAGState) -> dict:
    docs = state["docs"]
    if not docs:
        return {"answer": "I could not find anything relevant in the documents."}

    result = await (PROMPT | get_llm()).ainvoke(
        {"context": _format_context(docs), "question": state["question"]}
    )
    return {"answer": result.text}


builder = StateGraph(RAGState)
builder.add_node("route_query", route_query)
builder.add_node("chitchat", chitchat_node)
builder.add_node("clarify", clarify_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)

builder.add_edge(START, "route_query")
builder.add_conditional_edges(
    "route_query",
    lambda state: state["intent"],
    {
        "chitchat": "chitchat",
        "unclear": "clarify",
        "document_qa": "retrieve",
    },
)
builder.add_edge("chitchat", END)
builder.add_edge("clarify", END)
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

rag_graph = builder.compile()
