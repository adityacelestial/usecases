from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


pdf_path="C:\\Users\\adithyasai.vc\\Documents\\agents_usecase\\usecase5\\c01516072.pdf"

loader=PyMuPDF4LLMLoader(pdf_path)
documents=loader.load()
print(len(documents))
splitter=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=200)

chunks=splitter.split_documents(documents)

print(len(chunks))
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordatabase=Chroma.from_documents(
    documents=chunks,
    persist_directory="./vectordatabase",
    embedding=embedding_model
)
