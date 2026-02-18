
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import tempfile
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Set page config for a professional look
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS Styling with Dark Theme
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Header Styling */
    h1, h2, h3 {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        color: #FFFFFF !important;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #262730;
        border-right: 1px solid #333;
    }
    
    /* Chat Message Styling */
    .stChatMessage {
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        border: 1px solid #333;
    }
    
    [data-testid="stChatMessageContent"] {
        font-family: 'Inter', sans-serif;
        line-height: 1.6;
        color: #E0E0E0;
    }
    
    /* User Message - Dark Blue */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
        background-color: #1a2332; 
        border-left: 4px solid #3B82F6;
    }

    /* Assistant Message - Dark Gray */
    .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
        background-color: #1c1c1c;
        border-left: 4px solid #10B981;
    }
    
    /* Input Field */
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #FAFAFA;
        border-radius: 8px;
        border: 1px solid #4B5563;
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #4B5563;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background-color: #3B82F6;
    }
    
    /* Toast */
    div[data-testid="stToast"] {
        background-color: #262730;
        color: white;
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #0E1117; 
    }
    ::-webkit-scrollbar-thumb {
        background: #555; 
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #777; 
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_processed_file" not in st.session_state:
    st.session_state.last_processed_file = None

# Sidebar Content
with st.sidebar:
    st.title("🏢 Enterprise RAG")
    st.markdown("Professional Document Assistant")
    st.markdown("---")
    
    # API Configuration (Hidden/Environment based)
    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        st.success("Groq System Connected", icon="🟢")
    else:
        st.error("API Key Not Found", icon="🔴")
        st.info("Please configure GROQ_API_KEY in .env")
        st.stop()
        
    st.markdown("### Document Management")
    uploaded_file = st.file_uploader("Upload PDF Document", type="pdf", help="Upload a PDF to begin analysis")
    
    st.markdown("### Controls")
    if st.button("Clear Conversation", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("© 2026 Enterprise AI Solutions")

# Main Content Area
col1, col2 = st.columns([1, 5])
with col1:
    st.image("https://img.icons8.com/color/96/000000/pdf.png", width=60)
with col2:
    st.title("Document Analysis Assistant")
    st.markdown("Perform strict context-based queries on your documents.")

# System Prompt
SYSTEM_TEMPLATE = """You are a professional RAG assistant designed for enterprise environments.

Your CORE OBJECTIVE is to answer user queries using ONLY the information provided in the context below.

CONTEXT RULES:
1.  **Strict Adherence**: You must strictly adhere to the provided context. Do NOT use external knowledge.
2.  **No Hallucinations**: If the answer is not in the context, explicitly state: "I could not find the answer in the provided document."
3.  **Citation**: Where possible, subtly reference sections or concepts from the text.
4.  **Tone**: Maintain a highly professional, objective, and executive tone. Avoid conversational filler.
5.  **Format**: Use structured formatting (bullet points, bold text for key terms) to enhance readability.

<context>
{context}
</context>
"""

# Processing Logic
if uploaded_file:
    # Check if processing is needed
    should_process = (st.session_state.vectorstore is None) or \
                     (st.session_state.last_processed_file != uploaded_file.name)
    
    if should_process:
        progress_bar = st.progress(0, text="Initializing processing engine...")
        
        try:
            with st.spinner("Analyzing document structure..."):
                # 1. Save File
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                progress_bar.progress(25, text="Loading document content...")
                
                # 2. Load PDF
                loader = PyPDFLoader(tmp_file_path)
                docs = loader.load()
                
                progress_bar.progress(50, text="Splitting text into semantic chunks...")
                
                # 3. Split Text
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(docs)
                
                progress_bar.progress(75, text="Generating vector embeddings (HuggingFace)...")
                
                # 4. Embeddings & Vector Store
                # Using local HuggingFace embeddings to save cost and ensure privacy/speed
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                
                vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
                
                # 5. Update State
                st.session_state.vectorstore = vectorstore
                st.session_state.last_processed_file = uploaded_file.name
                st.session_state.messages = [] # Reset chat on new file
                
                # Cleanup
                try:
                    os.unlink(tmp_file_path)
                except:
                    pass
                
                progress_bar.progress(100, text="Processing complete.")
                time.sleep(1)
                progress_bar.empty()
                st.toast("Document processed successfully!", icon="✅")
                
        except Exception as e:
            st.error(f"Critical Error during processing: {e}")
            progress_bar.empty()

# Chat Interface
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
else:
    if st.session_state.vectorstore:
        st.info("👋 Ready to analyze. Ask a question about your document.")
    else:
        st.info("👋 Please upload a PDF document in the sidebar to begin.")

# Input Handler
if prompt := st.chat_input("Enter your query here..."):
    if st.session_state.vectorstore is None:
        st.warning("Please upload a document to proceed with analysis.")
        st.stop()
        
    # User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Assistant Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # 1. Retriever
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
            
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
            
            # 2. LLM Setup (Groq)
            llm = ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0.1,
                max_tokens=None,
                timeout=None,
                max_retries=2,
                api_key=groq_api_key
            )
            
            prompt_template = ChatPromptTemplate.from_template(SYSTEM_TEMPLATE + "\nQuery: {question}")
            
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt_template
                | llm
                | StrOutputParser()
            )
            
            # 3. Stream Response
            response = rag_chain.stream(prompt)
            for chunk in response:
                full_response += chunk
                message_placeholder.markdown(full_response + "▌")
                
            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            error_msg = f"Processing Error: {str(e)}"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
