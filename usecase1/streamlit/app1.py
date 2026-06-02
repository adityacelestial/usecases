import streamlit as st

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(
    page_title="FastAPI RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 FastAPI Documentation Chatbot")

st.markdown(
    "Ask questions about FastAPI documentation."
)

# ----------------------------
# Embedding Model
# ----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load ChromaDB
# ----------------------------
vectorstore = Chroma(
    collection_name="fastapi_docs",
    persist_directory="./fastapi_docs_embeddings",
    embedding_function=embedding_model
)

# ----------------------------
# LLM
# ----------------------------
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

# ----------------------------
# Prompt
# ----------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are a FastAPI expert assistant.

Answer the question ONLY from the provided context.

Give concise and precise answers.

if the question is not related to FastAPI,
say:
"I can only answer FastAPI-related questions."

Question:
{question}

Context:
{context}

Answer:
"""
)

# ----------------------------
# Retriever Function
# ----------------------------
def retriever(question: str):

    docs = vectorstore.similarity_search(
        question,
        k=5
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    print(docs[0])

    return {
        "context": context,
        "question": question
    }

# ----------------------------
# LCEL Chain
# ----------------------------
chain = (
    retriever
    | prompt
    | llm
    | StrOutputParser()
)

# ----------------------------
# Chat History
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------
# Display Previous Messages
# ----------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ----------------------------
# User Input
# ----------------------------
user_input = st.chat_input(
    "Ask something about FastAPI..."
)

# ----------------------------
# Chat Logic
# ----------------------------
if user_input:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = chain.invoke(user_input)

            st.markdown(response)

    # Store assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )