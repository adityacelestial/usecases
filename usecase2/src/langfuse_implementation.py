from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

import cohere
import os
from dotenv import load_dotenv
import pickle
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

langfuse = get_client()
langfuse_handler = CallbackHandler()

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectordatabase = Chroma(
    collection_name="fastapi_docs",
    persist_directory="../database/fastapi_docs_embeddings",
    embedding_function=embedding_model
)
print("vector database was loaded")

query = "How to create a FastAPI app?"

with open("../database/chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

with langfuse.start_as_current_observation(name="rag-pipeline", as_type="span") as root_span:

    # ── Retrieval ──────────────────────────────────────────────────────────────
    with langfuse.start_as_current_observation(name="ensemble-retrieval", as_type="span") as ret_span:
        results = vectordatabase.similarity_search(query, k=15)

        bm25retrive = BM25Retriever.from_documents(chunks)
        bm25retrive.k = 15
        bm25results = bm25retrive.invoke(query)

        ensemble = EnsembleRetriever(
            retrievers=[
                vectordatabase.as_retriever(search_kwargs={"k": 15}),
                bm25retrive
            ],
            weights=[0.5, 0.5]
        )

        ensemble_docs = ensemble.invoke(query)
        ret_span.update(input={"query": query}, output={"num_docs": len(ensemble_docs)})

    print(results)
    print("\n\n--------BM25 Results --------\n\n")
    print(bm25results)
    print(f"The ensemble retrived are {len(ensemble_docs)} documents")

    # ── Reranking ──────────────────────────────────────────────────────────────
    with langfuse.start_as_current_observation(name="cohere-rerank", as_type="span") as rerank_span:
        co = cohere.ClientV2()
        cohere_docs = [ensemble_doc.page_content for ensemble_doc in ensemble_docs]

        response = co.rerank(
            model="rerank-v4.0-pro",
            query=query,
            documents=cohere_docs,
            top_n=5,
        )

        indexes = [r.index for r in response.results]
        rerank_span.update(input={"query": query, "input_docs": len(cohere_docs)}, output={"top_indexes": indexes})

    print(response)
    print(indexes)

    context = ""
    for i in range(len(cohere_docs)):
        if i in indexes:
            context += "\n" + str(i) + ":" + cohere_docs[i] + "\n"
    print(context)

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm = ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")

    prompt = f"""You are a FastAPI expert assistant.
            give the precise and concise answer to the question based on the provided context.
            if the question was not nregarding the fast api do not answer
            please answer that "its out of context question"
            Question:
            {query}
            
            context={context}"""

    answer = llm.invoke(prompt, config={"callbacks": [langfuse_handler]}).content
    print(answer)

    root_span.update(input={"query": query}, output={"answer": answer})

langfuse.flush()