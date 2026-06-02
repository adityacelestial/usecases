import langchain
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import SitemapLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_transformers import Html2TextTransformer
import pickle

loader=SitemapLoader("https://fastapi.tiangolo.com/sitemap.xml")

docs=loader.load()

transformer=Html2TextTransformer()

clean_docs=transformer.transform_documents(docs)
rawdata=[text.page_content+"\n" for text in clean_docs]
print("completed scrapping")
splitter=RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=100)

chunks=splitter.split_text("\n".join(rawdata))

print(f"Number of chunks created: {len(chunks)}")

print(chunks[0])
with open("chunks.pkl","wb") as f:
    pickle.dump(chunks,f)