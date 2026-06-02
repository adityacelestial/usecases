import os
import pickle
import streamlit as st
import cohere

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# =========================
# Load Environment Variables
# =========================
load_dotenv()

# =========================
# Streamlit Page Config
# =========================
st.set_page_config(
    page_title="FastAPI RAG Assistant",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 FastAPI RAG Assistant")
st.markdown("Ask questions about FastAPI documentation using Hybrid RAG + Cohere Rerank")

# =========================
# API Key Validation
# =========================
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not COHERE_API_KEY:
    st.error("❌ COHERE_API_KEY not found in .env file")
    st.stop()

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

# =========================
# Load Embedding Model
# =========================
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# =========================
# Load Vector Database
# =========================
@st.cache_resource
def load_vector_db():
    return Chroma(
        collection_name="fastapi_docs",
        persist_directory="./database/fastapi_docs_embeddings",
        embedding_function=embedding_model
    )

vectordatabase = load_vector_db()

# =========================
# Load Chunks
# =========================
@st.cache_resource
def load_chunks():
    with open("./database/chunks.pkl", "rb") as f:
        return pickle.load(f)

chunks = load_chunks()

# =========================
# BM25 Retriever
# =========================
@st.cache_resource
def load_bm25():
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = 15
    return retriever

bm25retriever = load_bm25()

# =========================
# Ensemble Retriever
# =========================
ensemble = EnsembleRetriever(
    retrievers=[
        vectordatabase.as_retriever(search_kwargs={"k": 15}),
        bm25retriever
    ],
    weights=[0.5, 0.5]
)

# =========================
# Cohere Client
# =========================
co = cohere.ClientV2(api_key=COHERE_API_KEY)

# =========================
# LLM
# =========================
llm = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct"
)

# =========================
# User Input
# =========================
query = st.text_input(
    "Enter your FastAPI question:",
    placeholder="How to create a FastAPI app?"
)

# =========================
# Ask Button
# =========================
if st.button("Ask Question"):

    if not query.strip():
        st.warning("Please enter a question")
        st.stop()

    with st.spinner("Retrieving documents..."):

        # Ensemble Retrieval
        ensemble_docs = ensemble.invoke(query)

        st.success(f"Retrieved {len(ensemble_docs)} documents")

        # Convert docs for Cohere rerank
        cohere_docs = [
            doc.page_content for doc in ensemble_docs
        ]

        # Cohere Rerank
        response = co.rerank(
            model="rerank-v4.0-pro",
            query=query,
            documents=cohere_docs,
            top_n=5,
        )

        # Get top document indexes
        indexes = [r.index for r in response.results]

        # Build context
        context = ""

        for i in indexes:
            context += f"\nDocument {i}:\n{cohere_docs[i]}\n"

        # Prompt
        prompt = f"""
You are a FastAPI expert assistant.

Give precise and concise answers based on the provided context.

If the question is not related to FastAPI,
reply only:
"its out of context question"

Question:
{query}

Context:
{context}
"""

        # Generate Answer
        result = llm.invoke(prompt)

        # =========================
        # Display Results
        # =========================
        st.subheader("✅ Answer")
        st.write(result.content)

        # =========================
        # Show Retrieved Context
        # =========================
        with st.expander("📚 Retrieved Context"):
            st.text(context)