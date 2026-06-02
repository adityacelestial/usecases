import pickle
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings



import os
from dotenv import load_dotenv


load_dotenv()
with open("chunks.pkl","rb") as f:
    chunks=pickle.load(f)


print(len(chunks))
# embeding_model=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("embeddings started")
chunks_embeddings=Chroma.from_texts(
    texts=chunks,
    collection_name="fastapi_docs",
    embedding=embedding_model,
    persist_directory="./fastapi_docs_embeddings"
)

print(chunks_embeddings)


