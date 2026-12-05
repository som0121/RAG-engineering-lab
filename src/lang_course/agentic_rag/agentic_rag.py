
"""
Lesson 6.4: Agentic RAG with LangGraph

Traditional RAG: Query → Retrieve → Generate (one-shot)
Agentic RAG: Query → Retrieve → Evaluate → [Retry if needed] → Generate

This is THE pattern for 2026 - RAG systems that can:
- Evaluate if retrieved documents are relevant
- Reformulate queries and retry
- Use multiple retrieval strategies
- Self-correct and iterate

LangGraph 1.x is the production standard for building these workflows.
"""

import os
from typing import TypedDict, Annotated, Literal
from operator import add
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from langgraph.graph import StateGraph, END

load_dotenv()

# ============================================================
# STATE DEFINITION
# ============================================================


class RAGState(TypedDict):
    """
    State schema for our agentic RAG workflow.

    LangGraph uses TypedDict for state (not Pydantic in 1.x).
    The Annotated[list, add] tells LangGraph to merge lists.
    """

    query: str
    rewritten_query: str
    documents: list[Document]
    generation: str
    relevance_score: float
    retry_count: int
    max_retries: int


# ============================================================
# SETUP: Vector Store with Sample Data
# ============================================================


def create_sample_vectorstore():
    """Create a vector store with sample documents for the demo."""

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    documents = [
        Document(
            page_content="""
            LangGraph is a library for building stateful, multi-actor applications
            with LLMs. It extends LangChain with the ability to create cyclic graphs,
            enabling more complex agent workflows. LangGraph provides built-in support
            for persistence, streaming, and human-in-the-loop workflows.
            """,
            metadata={"source": "langgraph_docs.md", "topic": "langgraph"},
        ),
        Document(
            page_content="""
            To install LangGraph, use pip: pip install langgraph>=1.1.0
            LangGraph requires Python 3.10 or higher. It works seamlessly with
            LangChain 1.x and supports both sync and async execution.
            """,
            metadata={"source": "langgraph_install.md", "topic": "installation"},
        ),
        Document(
            page_content="""
            StateGraph is the core abstraction in LangGraph. You define nodes
            (functions that process state) and edges (transitions between nodes).
            Conditional edges allow branching based on state values. The graph
            is compiled into an executable workflow.
            """,
            metadata={"source": "langgraph_concepts.md", "topic": "stategraph"},
        ),
        Document(
            page_content="""
            The weather in Seattle is typically rainy in winter and mild in summer.
            Average temperatures range from 40°F in January to 75°F in July.
            The city receives about 37 inches of rain annually.
            """,
            metadata={"source": "weather.md", "topic": "weather"},
        ),
        Document(
            page_content="""
            Python was created by Guido van Rossum and first released in 1991.
            It emphasizes code readability and simplicity. Python is widely used
            in web development, data science, AI, and automation.
            """,
            metadata={"source": "python_history.md", "topic": "python"},
        ),
    ]

    vectorstore = Chroma.from_documents(
        documents=documents, embedding=embeddings, collection_name="agentic_rag_demo"
    )

    return vectorstore
