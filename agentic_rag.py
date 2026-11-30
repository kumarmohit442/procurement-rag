
"""
Agentic RAG for Procurement Documents

Workflow:
1. Rewrite the user's query.
2. Retrieve documents using Dense Search + BM25.
3. Combine rankings using Reciprocal Rank Fusion (RRF).
4. Grade the relevance of retrieved chunks.
5. Retry retrieval once if the chunks are not relevant.
6. Generate an answer using the retrieved context.
"""

import os
import hashlib
from typing import Any, TypedDict

import numpy as np
from dotenv import load_dotenv
from pydantic import SecretStr

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rank_bm25 import BM25Okapi
from langgraph.graph import END, StateGraph

from documents import DOCUMENTS


# ============================================================
# 1. ENVIRONMENT AND LLM SETUP
# ============================================================

load_dotenv()

_groq_api_key = os.getenv("GROQ_API_KEY")

if not _groq_api_key:
    raise ValueError("GROQ_API_KEY is missing from the .env file.")

GROQ_API_KEY = SecretStr(_groq_api_key)

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="openai/gpt-oss-20b",
    temperature=0
)

MAX_RETRIES = 1
RETRIEVAL_K = 4
FINAL_K = 3


# ============================================================
# 2. HELPER FUNCTION
# ============================================================

def extract_text(response: Any) -> str:
    """Extract plain text from a LangChain AIMessage."""

    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")

                if isinstance(text, str):
                    text_parts.append(text)

        return "\n".join(text_parts).strip()

    return ""


# ============================================================
# 3. AGENT STATE
# ============================================================

class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    query: str
    refined_query: str
    retrieved_chunks: list[Document]
    answer: str
    is_relevant: bool
    retry_count: int
    final_answer: str


# ============================================================
# 4. BUILD RETRIEVERS
# ============================================================

def setup_retrievers():
    """Load procurement documents and initialize retrievers."""

    print("\nLoading procurement documents...")

    docs = [
        Document(
            page_content=text.strip(),
            metadata={"source": f"doc_{i + 1}"}
        )
        for i, text in enumerate(DOCUMENTS)
        if text.strip()
    ]

    if not docs:
        raise ValueError("No documents found in DOCUMENTS.")

    # Split documents into smaller chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(docs)

    # Add a stable chunk ID to each chunk.
    # This helps prevent duplicate records when the script runs again.
    ids = []

    for i, chunk in enumerate(chunks):
        source = chunk.metadata["source"]

        unique_text = (
            f"{source}_{i}_{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    print(f"Loaded {len(docs)} documents.")
    print(f"Split into {len(chunks)} chunks.")

    # Initialize embedding model.
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Initialize Chroma vector database.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=ids,
        collection_name="procurement_agent",
        persist_directory="./chroma_db_agent"
    )

    # Initialize BM25 sparse retriever.
    tokenized_documents = [
        chunk.page_content.lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_documents)

    print("Dense and sparse retrievers initialized.")

    return vector_store, bm25, chunks


# ============================================================
# NODE 1: REWRITE QUERY
# ============================================================

def rewrite_query(state: AgentState) -> dict:
    """Rewrite the user's query to improve document retrieval."""

    print("\n[NODE 1] Rewriting query...")

    prompt = ChatPromptTemplate.from_template(
        """
You are helping improve a search query for a procurement
document system.

Rewrite the user's query to make it more specific and
searchable.

Preserve important details such as:
- Purchase order numbers
- Vendor names
- Department names
- Approval limits
- Dates and amounts

Do not invent information.

Return only the rewritten query.

Original query: {query}

Rewritten query:
"""
    )

    chain = prompt | llm

    response = chain.invoke({
        "query": state["query"]
    })

    refined_query = extract_text(response)

    # Use the original query if rewriting returns nothing.
    if not refined_query:
        refined_query = state["query"]

    print(f"Original query: {state['query']}")
    print(f"Rewritten query: {refined_query}")

    return {
        **state,
        "refined_query": refined_query
    }


# ============================================================
# NODE 2: HYBRID RETRIEVAL
# ============================================================

def retrieve(
    state: AgentState,
    vector_store: Chroma,
    bm25: BM25Okapi,
    chunks: list[Document]
) -> dict:
    """
    Retrieve documents using:
    1. Dense vector search.
    2. Sparse BM25 search.
    3. Reciprocal Rank Fusion (RRF).
    """

    print("\n[NODE 2] Retrieving chunks...")

    query = state["refined_query"]

    # --------------------------------------------------------
    # Dense retrieval using Chroma
    # --------------------------------------------------------

    dense_results = vector_store.similarity_search(
        query,
        k=RETRIEVAL_K
    )

    # --------------------------------------------------------
    # Sparse retrieval using BM25
    # --------------------------------------------------------

    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    top_indices = np.argsort(bm25_scores)[::-1][:RETRIEVAL_K]

    sparse_results = [
        chunks[int(index)]
        for index in top_indices
        if bm25_scores[int(index)] > 0
    ]

    # --------------------------------------------------------
    # Reciprocal Rank Fusion
    # --------------------------------------------------------

    # RRF score = 1 / (constant + rank)
    # A chunk appearing high in both rankings receives
    # a stronger combined score.

    rrf_constant = 60

    combined_scores = {}
    chunk_lookup = {}

    def get_chunk_key(chunk: Document):
        """Create a unique key for each document chunk."""

        return (
            chunk.metadata.get("source", ""),
            chunk.page_content
        )

    # Add dense retrieval rankings.
    for rank, chunk in enumerate(dense_results, start=1):

        key = get_chunk_key(chunk)

        chunk_lookup[key] = chunk

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + 1 / (rrf_constant + rank)
        )

    # Add BM25 retrieval rankings.
    for rank, chunk in enumerate(sparse_results, start=1):

        key = get_chunk_key(chunk)

        chunk_lookup[key] = chunk

        combined_scores[key] = (
            combined_scores.get(key, 0)
            + 1 / (rrf_constant + rank)
        )

    # Sort by combined RRF score.
    ranked_chunks = sorted(
        combined_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    retrieved_chunks = [
        chunk_lookup[key]
        for key, score in ranked_chunks[:FINAL_K]
    ]

    print(f"Retrieved {len(retrieved_chunks)} chunks.")

    for i, chunk in enumerate(retrieved_chunks, start=1):
        print(
            f"Chunk {i}: "
            f"Source={chunk.metadata.get('source', 'Unknown')}"
        )
        print(f"{chunk.page_content[:100]}...\n")

    return {
        **state,
        "retrieved_chunks": retrieved_chunks
    }


# ============================================================
# NODE 3: GRADE RELEVANCE
# ============================================================

def grade_relevance(state: AgentState) -> dict:
    """Check whether retrieved chunks can answer the query."""

    print("\n[NODE 3] Grading relevance...")

    retrieved_chunks = state["retrieved_chunks"]

    # If nothing was retrieved, mark it as irrelevant.
    if not retrieved_chunks:
        print("No chunks retrieved.")
        return {
            **state,
            "is_relevant": False
        }

    chunks_text = "\n\n---\n\n".join(
        [
            f"Source: {chunk.metadata.get('source', 'Unknown')}\n"
            f"Content: {chunk.page_content}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are evaluating retrieved procurement documents.

Determine whether the retrieved chunks contain information
that can help answer the user's question.

Answer with ONLY one word:
yes
or
no

Question:
{query}

Retrieved chunks:
{chunks}

Are these chunks relevant enough to answer the question?
"""
    )

    chain = prompt | llm

    response = chain.invoke({
        "query": state["query"],
        "chunks": chunks_text
    })

    grade = extract_text(response).strip().lower()

    is_relevant = grade.startswith("yes")

    print(f"Relevance result: {is_relevant}")

    return {
        **state,
        "is_relevant": is_relevant
    }


# ============================================================
# NODE 4: GENERATE ANSWER
# ============================================================

def generate(state: AgentState) -> dict:
    """Generate an answer using only the retrieved context."""

    print("\n[NODE 4] Generating answer...")

    retrieved_chunks = state["retrieved_chunks"]

    # Avoid calling the LLM with empty context.
    if not retrieved_chunks:
        answer = "I don't have enough information to answer this question."

        return {
            **state,
            "answer": answer,
            "final_answer": answer
        }

    # Include source metadata in the context so the LLM
    # can cite the correct source documents.
    context = "\n\n---\n\n".join(
        [
            f"Source: {chunk.metadata.get('source', 'Unknown')}\n"
            f"Content: {chunk.page_content}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a procurement assistant for an enterprise company.

Answer the user's question using ONLY the context provided.

Instructions:
1. Do not use outside knowledge.
2. Do not invent facts, amounts, dates, or vendor details.
3. If the answer is not available in the context, say:
   "I don't have enough information to answer this question."
4. Cite the source document using its source name.
5. If multiple documents support the answer, cite all relevant sources.
6. Give a clear and concise answer.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": state["query"]
    })

    answer = extract_text(response)

    if not answer:
        answer = "I don't have enough information to answer this question."

    print(f"Answer: {answer[:200]}...")

    return {
        **state,
        "answer": answer,
        "final_answer": answer
    }


# ============================================================
# NODE 5: FALLBACK
# ============================================================

def fallback(state: AgentState) -> dict:
    """
    Retry retrieval using the original query if the first
    retrieval attempt does not return relevant chunks.
    """

    print(
        "\n[NODE 5] Fallback: "
        "Retrying retrieval with the original query..."
    )

    return {
        **state,
        "refined_query": state["query"],
        "retry_count": state["retry_count"] + 1,
        "retrieved_chunks": []
    }


# ============================================================
# CONDITIONAL EDGE: RETRY OR GENERATE?
# ============================================================

def should_retry(state: AgentState) -> str:
    """Decide whether to generate an answer or retry retrieval."""

    if state["is_relevant"]:
        print("Relevant chunks found. Moving to answer generation.")
        return "generate"

    if state["retry_count"] < MAX_RETRIES:
        print("Chunks are not relevant. Retrying retrieval.")
        return "fallback"

    print("Retry limit reached. Moving to answer generation.")
    return "generate"


# ============================================================
# BUILD LANGGRAPH WORKFLOW
# ============================================================


def build_graph(
    vector_store: Chroma,
    bm25: BM25Okapi,
    chunks: list[Document]
):
    """Build and compile the Agentic RAG LangGraph workflow."""

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("rewrite_query", rewrite_query)

    # Retrieve node
    def retrieve_node(state: AgentState) -> dict:
        return retrieve(state, vector_store, bm25, chunks)

    graph.add_node("retrieve", retrieve_node)

    graph.add_node("grade_relevance", grade_relevance)
    graph.add_node("generate", generate)
    graph.add_node("fallback", fallback)

    # Define entry point
    graph.set_entry_point("rewrite_query")

    # Normal workflow
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "grade_relevance")

    # Conditional routing
    graph.add_conditional_edges(
        "grade_relevance",
        should_retry,
        {
            "generate": "generate",
            "fallback": "fallback"
        }
    )

    # Retry workflow
    graph.add_edge("fallback", "retrieve")

    # End workflow
    graph.add_edge("generate", END)

    return graph.compile()


# ============================================================
# RUN AGENT
# ============================================================

def run_agent(query: str, agent):
    """Execute the agent for a user query."""

    print("\n" + "=" * 60)
    print(f"USER QUERY: {query}")
    print("=" * 60)

    initial_state: AgentState = {
        "query": query,
        "refined_query": "",
        "retrieved_chunks": [],
        "answer": "",
        "is_relevant": False,
        "retry_count": 0,
        "final_answer": ""
    }

    result = agent.invoke(initial_state)

    print("\n" + "-" * 60)
    print("FINAL ANSWER:")
    print(result["final_answer"])
    print("-" * 60)

    return result


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("Setting up retrievers...")

    vector_store, bm25, chunks = setup_retrievers()

    print("\nBuilding LangGraph agent...")

    agent = build_graph(
        vector_store,
        bm25,
        chunks
    )

    queries = [
        "approval limit department head",
        "which vendor is underperforming?",
        "tell me about PO 1847"
    ]

    for query in queries:
        run_agent(query, agent)
        print()
