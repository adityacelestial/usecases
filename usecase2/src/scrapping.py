from langchain_community.document_loaders import SitemapLoader
from langchain_community.document_transformers import Html2TextTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pymupdf4llm import PyMuPDF4LLMLoader, PyMuPDF4LLMParser
import pickle

loader=SitemapLoader("https://fastapi.tiangolo.com/sitemap.xml") #sitemap loader to get data from website

docs=loader.load()
print(docs[0])

cleaned_docs=Html2TextTransformer().transform_documents(docs) #convert the HTML to Text using HTML2TEXTtransformer
print(cleaned_docs[0])

pdf_loader=PyMuPDF4LLMLoader("C:\\Users\\adithyasai.vc\\Documents\\agents_usecase\\usecase2\\database\\Mastering_FastAPI_with_Python.pdf")
print("pdf loaded")
pdf_docs=pdf_loader.load()

cleaned_docs+=pdf_docs # append the pdf_docs and the web scraped docs


splitter=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=100)

chunks=splitter.split_documents(cleaned_docs) #splitting the documents into chunks



with open("./database/chunks.pkl","wb") as f:
    pickle.dump(chunks,f)
# save the chunks to reuse them in the retrival file
    
    
print(f"Number of chunks created : {len(chunks)}")

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore=Chroma.from_documents(
    collection_name="fastapi_docs",
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./database/fastapi_docs_embeddings"
) # generate the embedings using the huggingface embedding model and save it in chroma vector database


