from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

import os
from dotenv import load_dotenv
load_dotenv()

# embeding_model=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore=Chroma(collection_name="fastapi_docs",persist_directory="./fastapi_docs_embeddings",embedding_function=embedding_model)

query="how to add routes?"

# results=vectorstore.similarity_search(query,k=50)

llm=ChatGroq(model="meta-llama/llama-4-scout-17b-16e-instruct")
# context="\n".join([result.page_content for result in results])
# prompt=f"Query:{query} \n\n Context:{context} answer to your fullest capability"

# response=llm.invoke(prompt)

# print(response.content)

def retriver(query:str):
    docs=vectorstore.similarity_search(query,k=30)
    
    context="\n".join([doc.page_content for doc in docs])
    print(docs[0])
    return {"context":context,"question":query}

prompt=ChatPromptTemplate.from_template("""
                                        
You are a FastAPI expert assistant.

give the precise and concise answer to the question based on the provided context.
if the question was not nregarding the fast api do not answer

Question:
{question}

Context:
{context}

Answer:
""")

print("invoking chain")
chain=retriver |prompt|llm|StrOutputParser()

print(chain.invoke("explain oauth in FastAPI?"))