import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


from documents import DOCUMENTS

load_dotenv()

_groq_api_key = os.getenv("GROQ_API_KEY")

if _groq_api_key is None:
    raise ValueError("GROQ_API_KEY is missing from .env")

GROQ_API_KEY = SecretStr(_groq_api_key)

# __________ Step 1: Create raw text into Langchain Documents ____________


def load_documents():
    docs = []
    for i, text in enumerate(DOCUMENTS):
        docs.append(Document(
            page_content=text.strip(),
            metadata={"source": f"doc_{i+1}", "index": i}
        ))
    print(f"Loaded {len(docs)} documents")
    return docs

# __________ Step 2: Split Documents into Chunks ____________


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # ~500 characters per chunk
        chunk_overlap=50,  # ~50 characters overlap so context is not lost between chunks
        separators=["\n\n", "\n", ".", " "]
    )
    split_chunks = splitter.split_documents(docs)
    print(f"split into {len(split_chunks)} chunks")
    return split_chunks

# __________ Step 3: Embed chunks and store in ChromaDB ____________


def build_vector_store(chunks_to_embed):
    # HuggingFaceEmbeddings is used to generate embeddings for the chunks, no API key is required
    # This is the "dense retrieval" your contact mentioned
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"  # Small , fast and good quality embedding model
    )
    vector_database = Chroma.from_documents(
        documents=chunks_to_embed,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print("Vector store built and persisted to ./chroma_db")
    return vector_database

# __________ Step 4: Retrieve relevant chunks for a query ___________


def retrieve(vector_database, question, k=3):
    results = vector_database.similarity_search(question, k=k)
    print(f"\nRetrieved {len(results)} chunks for query: '{question}'")
    for i, r in enumerate(results):
        print(
            f" Chunk {i+1} (source: {r.metadata['source']}): {r.page_content[:100]}...")
    return results

# __________ Step 5: Generate answer using LLM + retrieved context ___________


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
        "answer": response.content,
        "sources": sources
    }


# __________ Main RAG Pipeline ____________
def rag_query(question: str, vector_database):
    print(f"\n{'='*60}")
    print(f"QUERY: {question}")
    print('='*60)

    # Retrieve
    retrieved_chunks = retrieve(vector_database, question, k=3)

    # Generate
    result = generate_answer(question, retrieved_chunks)

    print(f"\nAnswer:\n{result['answer']}")
    print(f"Sources:\n{result['sources']}")
    return result


# __________ Entry Point ____________
if __name__ == "__main__":
    # Build the RAG pipeline once
    loaded_documents = load_documents()
    split_document_chunks = chunk_documents(loaded_documents)
    persistent_vector_store = build_vector_store(split_document_chunks)

    # Test Queries
    test_queries = [
        "What is the approval limit for a department head?",
        "What vendor had poor delivery performance in Q3?",
        "What are the payment terms for vendor ACME Supplies?",
        "How much did we spend in laptops in PO-2024-1847?",
    ]

    for single_test_query in test_queries:
        rag_query(single_test_query, persistent_vector_store)
        print()
