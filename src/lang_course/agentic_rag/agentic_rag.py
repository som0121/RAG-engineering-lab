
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


# ============================================================
# NODE FUNCTIONS
# ============================================================


def retrieve_documents(state: RAGState) -> dict:
    """
    Retrieve documents based on the query.
    Uses rewritten_query if available, otherwise original query.
    """
    query = state.get("rewritten_query") or state["query"]

    print(f"\n[RETRIEVE] Searching for: '{query}'")

    vectorstore = state.get("_vectorstore")  # Injected at runtime
    if not vectorstore:
        # Fallback - create new (in production, pass via config)
        vectorstore = create_sample_vectorstore()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    documents = retriever.invoke(query)

    print(f"[RETRIEVE] Found {len(documents)} documents")
    for i, doc in enumerate(documents, 1):
        print(
            f"  {i}. {doc.metadata.get('source', 'unknown')}: {doc.page_content[:50]}..."
        )

    return {"documents": documents}


def grade_documents(state: RAGState) -> dict:
    """
    Grade retrieved documents for relevance to the query.
    This is the KEY difference from traditional RAG - we evaluate before generating.
    """
    query = state["query"]
    documents = state["documents"]

    print(f"\n[GRADE] Evaluating {len(documents)} documents for relevance...")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    grading_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
    """You are a relevance grader. Given a user query and a document,
        determine if the document contains information relevant to answering the query.

        Output ONLY a number between 0 and 1:
        - 1.0 = Highly relevant, directly answers the query
        - 0.7 = Somewhat relevant, contains related information
        - 0.3 = Marginally relevant, tangentially related
        - 0.0 = Not relevant at all

        Output ONLY the number, nothing else.""",

            ),
            (
                "human",
                """Query: {query}

        Document: {document}

        Relevance score (0-1):""",
            ),
        ]
    )

    # Grade each document and calculate average
    scores = []
    relevant_docs = []

    for doc in documents:
        chain = grading_prompt | llm
        result = chain.invoke({"query": query, "document": doc.page_content})

        try:
            score = float(result.content.strip())
        except ValueError:
            score = 0.5  # Default if parsing fails

        scores.append(score)
        print(f"  - {doc.metadata.get('source', 'unknown')}: {score:.2f}")

        if score >= 0.5:  # Keep documents with score >= 0.5
            relevant_docs.append(doc)

    avg_score = sum(scores) / len(scores) if scores else 0
    print(f"[GRADE] Average relevance: {avg_score:.2f}")
    print(f"[GRADE] Keeping {len(relevant_docs)}/{len(documents)} documents")

    return {"documents": relevant_docs, "relevance_score": avg_score}


def rewrite_query(state: RAGState) -> dict:
    """
    Rewrite the query to improve retrieval.
    Called when initial retrieval doesn't find relevant documents.
    """
    query = state["query"]
    retry_count = state.get("retry_count", 0)

    print(f"\n[REWRITE] Attempt {retry_count + 1}: Improving query...")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",

        """You are a query rewriter for a RAG system.
        The original query didn't retrieve relevant documents.

        Rewrite the query to be more specific and likely to match relevant documents.
        Consider:
        - Adding synonyms or related terms
        - Being more specific about what information is needed
        - Rephrasing to match how documentation is typically written

        Output ONLY the rewritten query, nothing else.""",

            ),

            (
                "human",
                """Original query: {query}

        Rewritten query:""",
            ),
        ]
    )

    chain = rewrite_prompt | llm
    result = chain.invoke({"query": query})
    rewritten = result.content.strip()

    print(f"[REWRITE] Original: '{query}'")
    print(f"[REWRITE] Rewritten: '{rewritten}'")

    return {"rewritten_query": rewritten, "retry_count": retry_count + 1}