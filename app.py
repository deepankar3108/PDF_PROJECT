import os
import streamlit as st
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("📄 PDF Chatbot")
st.write("Upload a PDF and ask questions!")

uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file:
    pdf_reader = PdfReader(uploaded_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_text(text)

    with st.spinner("Processing PDF..."):
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )
        vectorstore = FAISS.from_texts(chunks, embeddings)
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.3
        )
        chain = ConversationalRetrievalChain.from_llm(
            llm,
            vectorstore.as_retriever()
        )

    st.success("✅ PDF ready! Ask your question below.")

    if "history" not in st.session_state:
        st.session_state.history = []

    for msg in st.session_state.history:
        st.chat_message("user").write(msg[0])
        st.chat_message("assistant").write(msg[1])

    question = st.chat_input("Ask anything about your PDF...")

    if question:
        st.chat_message("user").write(question)
        with st.spinner("Thinking..."):
            response = chain({
                "question": question,
                "chat_history": st.session_state.history
            })
            answer = response["answer"]
        st.chat_message("assistant").write(answer)
        st.session_state.history.append((question, answer))