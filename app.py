import streamlit as st
import tempfile
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------- PAGE ----------------
st.set_page_config(
    page_title="RAG Chat",
    page_icon="💬",
    layout="centered"
)

# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# ---------------- CLEAN MINIMAL STYLING ----------------
st.markdown("""
<style>
.block-container {
    max-width: 750px;
    margin: auto;
    padding-top: 2rem;
}

/* subtle polish only */
[data-testid="stChatInput"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("💬 RAG Chat")
st.caption("Ask questions from your PDF or just chat naturally")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.subheader("📄 Upload PDF")

    uploaded_file = st.file_uploader("Upload your document", type="pdf")

    if uploaded_file and st.session_state.retriever is None:
        with st.spinner("Processing document..."):

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                path = tmp.name

            loader = PyPDFLoader(path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(docs)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = FAISS.from_documents(chunks, embeddings)
            st.session_state.retriever = vectorstore.as_retriever()

            os.unlink(path)
            st.success("✅ Ready to chat")

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- LLM ----------------
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)

# ---------------- PROMPT ----------------
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant.

Use:
- Chat history for conversation
- Document context for PDF answers
- General knowledge if needed

Chat History:
{chat_history}

Context:
{context}

Question:
{question}
""")

# ---------------- HELPERS ----------------
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])

def format_history(messages):
    history = ""
    for m in messages[-6:]:
        role = "User" if m["role"] == "user" else "Assistant"
        history += f"{role}: {m['content']}\n"
    return history

def is_general(q):
    keywords = ["my name", "who am i", "hello", "hi", "hey", "thanks"]
    return any(k in q.lower() for k in keywords)

# ---------------- CHAT DISPLAY ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- INPUT ----------------
user_input = st.chat_input("Type your message...")

if user_input:
    # show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # context logic
    if is_general(user_input) or st.session_state.retriever is None:
        context = ""
    else:
        docs = st.session_state.retriever.invoke(user_input)
        context = format_docs(docs)

    final_prompt = prompt.format(
        chat_history=format_history(st.session_state.messages),
        context=context,
        question=user_input
    )

    # response
    response = llm.invoke(final_prompt).content

    # typing effect (clean)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        text = ""
        for char in response:
            text += char
            placeholder.markdown(text)
            time.sleep(0.005)

    st.session_state.messages.append({"role": "assistant", "content": response})