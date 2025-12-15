import streamlit as st
import os
from dotenv import load_dotenv

# --- RAG PIPELINE IMPORTS ---
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredFileLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langchain_classic.chains import ConversationalRetrievalChain

# Load env variables
load_dotenv()

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="DocuChat RAG", page_icon="🤖")

st.title("📄 DocumentChat: Chat with your PDF")

# --- CACHED RESOURCES (Crucial for Streamlit Performance) ---
# We use @st.cache_resource so the model loads ONLY ONCE across users/reruns
@st.cache_resource
def load_llm():
    """Load the LLM model once and cache it."""
    print("Loading LLM model to cache...")
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=256,
        model_kwargs={"temperature": 0}
    )
    return HuggingFacePipeline(pipeline=pipe)

@st.cache_resource
def load_embeddings():
    """Load embeddings once and cache it."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- HELPER FUNCTIONS ---
def save_uploaded_file(uploaded_file):
    """Save uploaded file to temp directory so LangChain loaders can access it."""
    try:
        with open(os.path.join("temp_doc", uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
        return os.path.join("temp_doc", uploaded_file.name)
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

def load_document(file_path):
    ext = file_path.split(".")[-1].lower()
    if ext == "pdf": loader = PyPDFLoader(file_path)
    elif ext == "txt": loader = TextLoader(file_path)
    elif ext in ["docx", "doc"]: loader = Docx2txtLoader(file_path)
    else: loader = UnstructuredFileLoader(file_path)
    return loader.load()

def process_document(file_path):
    # 1. Load Document
    docs = load_document(file_path)
    
    # 2. Split (Using Recursive for better context)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    
    # 3. Create Vector Store
    # We pass the cached embeddings here
    embeddings = load_embeddings()
    
    # Using a temporary persist directory for the session
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        # We don't persist to disk for the web app demo to avoid locking issues
        # persist_directory="./chroma_db_streamlit" 
    )
    return vectordb

def build_qa_chain(vectordb):
    llm = load_llm()
    
    # Increased 'k' to 5 to give the bot more info to work with
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    
    # --- CUSTOM PROMPT TEMPLATE ---
    custom_template = """You are a precise and helpful assistant. 
    Use the context provided below to answer the question.
    
    IMPORTANT RULES:
    1. Answer ONLY based on the context below.
    2. If the answer is not in the context, say "I cannot find that information in the document."
    3. Keep the answer concise and clear.

    Context:
    {context}

    Question: {question}

    Helpful Answer:"""

    PROMPT = PromptTemplate(
        template=custom_template, 
        input_variables=["context", "question"]
    )

    # --- BUILD CHAIN ---
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        # This is where we inject our strict rules
        combine_docs_chain_kwargs={"prompt": PROMPT}
    )
    return qa_chain

# --- SESSION STATE MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SIDEBAR: FILE UPLOAD ---
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF, TXT, or DOCX", type=["pdf", "txt", "docx"])
    
    # Create temp folder if not exists
    if not os.path.exists("temp_doc"):
        os.makedirs("temp_doc")

    if uploaded_file is not None:
        # Check if we already processed this file to avoid reprocessing on every interaction
        if st.session_state.get("last_uploaded") != uploaded_file.name:
            with st.spinner("Processing document... This might take a minute."):
                # Save file locally
                file_path = save_uploaded_file(uploaded_file)
                
                # Build VectorDB and Chain
                vectordb = process_document(file_path)
                st.session_state.qa_chain = build_qa_chain(vectordb)
                
                # Mark as processed
                st.session_state.last_uploaded = uploaded_file.name
                st.session_state.messages = [] # Reset chat on new file
                st.session_state.chat_history = []
                
                st.success("Document processed successfully!")

# --- MAIN CHAT INTERFACE ---

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about your document..."):
    # 1. Display user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Generate response
    if st.session_state.qa_chain:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain({
                    "question": prompt, 
                    "chat_history": st.session_state.chat_history
                })
                response = result["answer"]
                st.markdown(response)
        
        # 3. Update history
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.chat_history.append((prompt, response))
    else:
        st.warning("Please upload a document first to start chatting.")