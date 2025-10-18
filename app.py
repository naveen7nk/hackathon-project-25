import streamlit as st
import os
import time
from groq import Groq
from dotenv import load_dotenv

# --- Document Processing and RAG Dependencies ---
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import chromadb
from sentence_transformers import SentenceTransformer

# --- Load Environment Variables ---
# This line loads the variables from your .env file
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# --- Page and App Configuration ---
st.set_page_config(
    page_title="AI Health Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("AI Public Health Chatbot 🩺")
st.write(
    "This app uses AI to answer your health questions based on trusted documents. "
    "Your data is deleted after each session."
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("Configuration")
    st.success("The knowledge base has been pre-loaded for you.")
    st.markdown("---")
    if groq_api_key:
        st.success("Groq API Key loaded successfully.")
    else:
        st.error("Groq API Key not found. Please check your .env file.")
    st.markdown("---")
    st.info("Your session data will be erased when you close this window or click 'End Session'.")

# --- Caching for Resource-Intensive Operations ---
@st.cache_resource
def load_and_process_pdfs(data_folder_path):
    """Loads all PDFs from a folder, processes them, and creates a vector store."""
    pdf_files = [f for f in os.listdir(data_folder_path) if f.endswith(".pdf")]
    if not pdf_files:
        return None

    with st.spinner("Initializing knowledge base... This may take a moment."):
        all_chunks = []
        for pdf_file in pdf_files:
            file_path = os.path.join(data_folder_path, pdf_file)
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = text_splitter.split_documents(documents)
            all_chunks.extend(chunks)

        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        client = chromadb.Client()
        collection = client.get_or_create_collection("health_docs_preloaded")

        for i, chunk in enumerate(all_chunks):
            embedding = embedding_model.encode(chunk.page_content).tolist()
            collection.add(ids=[f"chunk_{i}"], embeddings=[embedding], documents=[chunk.page_content])
    
    st.sidebar.success(f"Knowledge base ready! Loaded {len(pdf_files)} documents.")
    return collection

# --- Main App Logic for Loading Data ---
DATA_FOLDER = "data"
vector_store = None
if not os.path.exists(DATA_FOLDER):
    st.error(f"The '{DATA_FOLDER}' folder is missing. Please create it and add your PDF files.")
else:
    vector_store = load_and_process_pdfs(DATA_FOLDER)

# --- RAG and Chatbot Logic ---
def get_groq_response(prompt, user_data):
    """Generates a response using Groq and the RAG pipeline."""
    if vector_store is None:
        return "The knowledge base is not loaded. Please ensure the 'data' folder contains PDF files."

    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = embedding_model.encode(prompt).tolist()

    results = vector_store.query(query_embeddings=[query_embedding], n_results=4)
    context = "\n\n".join(results['documents'][0])

    system_prompt = (
        "You are an AI health assistant. Your purpose is to provide information from the provided context."
        "You must answer questions based ONLY on the text in the provided CONTEXT section. "
        "If the information is not in the context, you must reply with: "
        "'I do not have enough information to answer that question.' "
        "Do not make up information. Do not give medical advice. "
        "Always conclude your answer by reminding the user to consult a healthcare professional for medical advice."
    )
    
    conversation_history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in st.session_state.messages[-4:]])
    
    final_prompt = f"""
    {system_prompt}

    CONTEXT:
    ---
    {context}
    ---
    
    CONVERSATION HISTORY:
    ---
    {conversation_history}
    ---

    USER'S QUESTION: {prompt}
    """

    try:
        client = Groq(api_key=groq_api_key)
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": final_prompt}],
            model="gemma2-9b-it",
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        st.error(f"Error calling Groq API: {e}")
        return "Sorry, I am having trouble connecting to the AI model right now."


# --- Session State and UI Management ---
if 'step' not in st.session_state:
    st.session_state.step = 1
    st.session_state.user_data = {}
    st.session_state.messages = []

def end_session():
    st.session_state.clear()
    st.rerun()

# --- Page 1: User Info ---
def display_user_info_form():
    st.header("Step 1: Tell Us a Bit About Yourself")
    with st.form("user_form"):
        name = st.text_input("Name", help="Your name will be deleted after the session.")
        age = st.number_input("Age", 1, 120, 25)
        gender = st.selectbox("Gender", ["Prefer not to say", "Male", "Female", "Other"])
        if st.form_submit_button("Next"):
            st.session_state.user_data.update({"Name": name, "Age": age, "Gender": gender})
            st.session_state.step = 2
            st.rerun()

# --- Page 2: Health Questions ---
def display_health_questions_form():
    st.header("Step 2: A Few Health Questions")
    with st.form("health_form"):
        has_bp = st.radio("Do you have a history of high blood pressure?", ("No", "Yes", "Unsure"))
        has_diabetes = st.radio("Do you have a history of diabetes?", ("No", "Yes", "Unsure"))
        if st.form_submit_button("Start Chat"):
            st.session_state.user_data.update({"High BP": has_bp, "Diabetes": has_diabetes})
            st.session_state.step = 3
            st.session_state.messages = [{"role": "assistant", "content": f"Hi {st.session_state.user_data['Name']}! How can I help you today?"}]
            st.rerun()

# --- Page 3: Chatbot Interface ---
def display_chatbot():
    st.header("AI Health Assistant")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your symptoms or a health condition..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Finding information..."):
                response = get_groq_response(prompt, st.session_state.user_data)
                st.markdown(response)
        
        st.session_state.messages.append({"role": "assistant", "content": response})

    if st.button("End Session and Erase My Data"):
        with st.spinner("Erasing session data..."):
            time.sleep(1)
        end_session()

# --- Main App Router ---
if not groq_api_key:
    st.warning("Groq API key not found. Please create a .env file and add your key.")
elif vector_store is None:
    st.warning("The knowledge base is empty. Please add PDF files to the 'data' folder and restart the app.")
else:
    if st.session_state.step == 1:
        display_user_info_form()
    elif st.session_state.step == 2:
        display_health_questions_form()
    elif st.session_state.step == 3:
        display_chatbot()