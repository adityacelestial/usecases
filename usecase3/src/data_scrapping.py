## first we will load the data from the PDF and make a vector database and keep it available


from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings



loader=PyMuPDF4LLMLoader("C:\\Users\\adithyasai.vc\\Documents\\agents_usecase\\usecase3\\database\\Mastering_FastAPI_with_Python.pdf")

pdf_docs=loader.load()
print("PDF documents loaded")

print(pdf_docs[10])

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore=Chroma.from_documents(
    collection_name="fastapi_docs",
    persist_directory="../database/fastapi_docs_embeddings",
    documents=pdf_docs,
    embedding=embedding_model
)

