import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from rank_bm25 import BM25Okapi
import numpy as np

from documents import DOCUMENTS

load_dotenv()

_groq_api_key = os.getenv("GROQ_API_KEY")

if _groq_api_key is None:
    raise ValueError("GROQ_API_KEY is missing from .env")

GROQ_API_KEY = SecretStr(_groq_api_key)


def extract_text(response):
    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts).strip()

    return ""

# _________ Step 1: Load + Chunk (same as v1) _________________________


def load_and_chunk():
    docs = [Document(page_content=t.strip(), metadata={"source": f"doc_{i+1}"})
            for i, t in enumerate(DOCUMENTS)]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)
    print(f"Total chunks: {len(chunks)}")
    return chunks

# __________ Step 2: Build BOTH retrievers______________________________


def build_retrievers(chunks):
    # --- Dense retriever (same as v1 semantic search/vector search)----
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db_v2"
    )

    # --- Spare retriever (BM25 - keyboard search) ---
    # --- BM25 works on tokenized text (split into words)
    tokenized_chunks = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)

    print("Both retrievers built")
    return vector_store, bm25, chunks

# ___________ Step 3: Dense retrieval (vector search)


def dense_search(vector_store, query, k=5):
    results = vector_store.similarity_search_with_score(query, k=k)
    # results = list of (Document, score) tuples
    # lower score = more similar in ChromaDB (distance)
    return results

# __________ Step 4: Sparse retrieval (BM25 keyboard search)____________


def sparse_search(bm25, chunks, query, k=5):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Get top-k indicies by score
    top_indices = np.argsort(scores)[::-1][:k]
    results = [(chunks[i], scores[i]) for i in top_indices]
    return results

# __________ Step 5: Hybrid search - combine both scores ________________


def hybrid_search(vector_store, bm25, chunks, query, k=3):
    print(f"\nQuery: '{query}'")
    print("-" * 50)

    # Get results from both
    dense_results = dense_search(vector_store, query, k=5)
    sparse_results = sparse_search(bm25, chunks, query, k=5)

    # Normalize dense scores to 0-1
    # ChromaDB returns distance (lower=better), convert to similarity (higher=better)
    dense_scores = {}

    raw_dense_scores = [score for _, score in dense_results]
    dense_max_score = max(raw_dense_scores, default=1.0)

    if dense_max_score <= 0:
        dense_max_score = 1.0

    for doc, score in dense_results:
        normalized = 1 - (score / dense_max_score)
        dense_scores[doc.page_content] = normalized

    # Normalize sparse scores to 0-1
    sparse_scores = {}
    if sparse_results:
        raw_scores = [score for _, score in sparse_results]
        max_score = max(raw_scores, default=1.0)

    if max_score <= 0:
        max_score = 1.0

    for doc, score in sparse_results:
        normalized = score / max_score if max_score > 0 else 0
        sparse_scores[doc.page_content] = normalized

    # Combine: weighted average (60% dense + 40% sparse)
    # Dense weighted higher because semantic search is generally better
    alpha = 0.6  # weight for dense
    all_chunks = {doc.page_content: doc
                  for doc, _ in dense_results + sparse_results}

    combined_scores = {}
    for content, doc in all_chunks.items():
        d_score = dense_scores.get(content, 0)
        s_score = sparse_scores.get(content, 0)
        combined_scores[content] = (alpha * d_score) + ((1 - alpha) * s_score)

    # Sort by combined score and take top-k
    top_chunks = sorted(combined_scores.items(),
                        key=lambda x: x[1], reverse=True)[:k]

    print(f"{'Method':<12} {'Score':<8} {'Chunk preview'}")
    print("-" * 70)
    final_chunks = []
    for content, score in top_chunks:
        doc = all_chunks[content]
        d = round(dense_scores.get(content, 0), 3)
        s = round(sparse_scores.get(content, 0), 3)
        h = round(score, 3)
        print(f"Dense:{d:<6} Sparse:{s:<6} Hybrid:{h:<6} | {content[:60]}...")
        final_chunks.append(doc)

    return final_chunks

# _____ Step 6: Reranking ___________________________________________


def rerank(chunks, query):
    """
    Simple reranker using the LLM to score each chunks's relevance.
    In production you'd use Cohere Rerank API or a cross-encoder model.
    This teaches the CONCEPT without needing another API key.
    """
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model="openai/gpt-oss-20b",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
Rate how relevant this text chunk is to the question on a scale of 1-10.
Reply with ONLY a single number, nothing else.

Question: {question}
Chunk: {chunk}

Relevance Score (1-10):""")

    scored = []
    for chunk in chunks:
        chain = prompt | llm
        response = chain.invoke({
            "question": query,
            "chunk": chunk.page_content
        })
        try:
            score_text = extract_text(response)
            score = float(score_text)
            score = max(1.0, min(score, 10.0))
        except (ValueError, TypeError):
            score = 5.0
        scored.append((chunk, score))

    # Sort by reranker score descending
    scored.sort(key=lambda x: x[1], reverse=True)

    print(f"\nAfter Reranking:")
    for chunk, score in scored:
        print(f" Score {score}/10 -> {chunk.page_content[:80]}...")

    return [chunk for chunk, _ in scored]

# ___ Step 7: Generate answer (same as V1) ___________________________


def generate_answer(question, retrieved_chunks):
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model="openai/gpt-oss-20b",
        temperature=0
    )

    # Build context from retrieved chunks
    context = "\n\n---\n\n".join([
        f"Source: {chunk.metadata['source']}\n"
        f"Content: {chunk.page_content}"
        for chunk in retrieved_chunks])
    sources = list(dict.fromkeys(
        chunk.metadata["source"] for chunk in retrieved_chunks))

    prompt = ChatPromptTemplate.from_template("""
You are a procurement assistant helping enterprise employees
understand vendor contracts, purchase orders, and procurement policies.

Instructions:
1. Answer using only the provided context.
2. Do not make assumptions or invent information.
3. If the answer is unavailable, say:
   "I don't have enough information to answer this."
4. Cite the source document for every factual answer.
5. If multiple documents support the answer, cite all relevant sources.

Context:
{context}

Question:
{question}

Answer:
""")

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    return {
        "answer": extract_text(response),
        "sources": sources
    }
# ___ Full Hybrid RAG Pipeline ___________________________________


def hybrid_rag_query(query, vector_store, bm25, chunks):
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print('='*60)

    # Step 1: Hybrid retrieval (dense + sparse)
    retrieved = hybrid_search(vector_store, bm25, chunks, query, k=4)

    # Step 2: Rerank retrieved chunks
    reranked = rerank(retrieved, query)

    # Step 3: Use top-2 after reranking
    final_chunks = reranked[:2]

    # Step 4: Generate answer
    result = generate_answer(query, final_chunks)

    print(f"\nAnswer:\n{result['answer']}")
    print(f"Sources:\n{result['sources']}")
    return result


# __________ Entry Point ____________
if __name__ == "__main__":
    chunks = load_and_chunk()
    vector_store, bm25, chunks = build_retrievers(chunks)

    test_queries = [
        "What is the approval limit for a department head?",
        "Which vendor had poor delivery performance?",
        "What are the payment terms for ACME Suppliers?",
    ]

    for query in test_queries:
        hybrid_rag_query(query, vector_store, bm25, chunks)
        print()
