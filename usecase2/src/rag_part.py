from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


import cohere
import os
from dotenv import load_dotenv
import pickle

load_dotenv()


embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#Local embedding model to generate the embeddings for the documents

vectordatabase=Chroma(
    collection_name="fastapi_docs",
    persist_directory="../database/fastapi_docs_embeddings",
    embedding_function=embedding_model
)
# Chroma Vector Database to store the embeddings and perform similarity search

print("vector database was loaded")

query="How to create a FastAPI app?"

with open("../database/chunks.pkl","rb") as f:
    chunks=pickle.load(f)

# load the chunks to saved previously

results=vectordatabase.similarity_search(query,k=15) #Performing similarity search

bm25retrive=BM25Retriever.from_documents(chunks)
bm25retrive.k=15
bm25results=bm25retrive.invoke(query) # Performing BM25 retrival

ensemble=EnsembleRetriever(
    retrievers=[
        vectordatabase.as_retriever(search_kwargs={"k": 15}), 
        bm25retrive
        ],
    weights=[0.5, 0.5]
)



print(results)

print("\n\n--------BM25 Results --------\n\n")
print(bm25results)


ensemble_docs=ensemble.invoke(query) # ensemble retrival

print(f"The ensemble retrived are {len(ensemble_docs)} documents")

co=cohere.ClientV2()

cohere_docs=[ensemble_doc.page_content for ensemble_doc in ensemble_docs]

response = co.rerank(
    model="rerank-v4.0-pro",
    query=query,
    documents=cohere_docs,
    top_n=5,
)# cohere reranking chunks

print(response)

indexes=[]
for r in response.results:
    indexes.append(r.index)  # extract the top 5 chunks based on output by cohere reran

print(indexes)
context=""
for i in range(len(cohere_docs)):
    if i in indexes:
        context += "\n"+str(i)+":"+cohere_docs[i]+"\n"
print(context)


llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct") # llm definition


prompt=f"""You are a FastAPI expert assistant.
            give the precise and concise answer to the question based on the provided context.
            if the question was not nregarding the fast api do not answer
            please answer that "its out of context question"
            Question:
            {query}
            
            context={context}"""
            
print(llm.invoke(prompt).content)

# call llm for the output