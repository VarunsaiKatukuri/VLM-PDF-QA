import streamlit as st
import requests
import os

st.set_page_config(page_title="Resume QA", page_icon="📄")

st.title("📄 LLM-powered Resume QA")
st.markdown("Upload a resume PDF and ask questions about the candidate.")

# Backend URL
BACKEND_URL = "http://localhost:8000"

# Sidebar for file upload
with st.sidebar:
    st.header("Resume Upload")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        if st.button("Process Resume"):
            with st.spinner("Processing resume (VLM OCR + Embeddings)..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{BACKEND_URL}/upload", files=files)
                
                if response.status_code == 200:
                    st.success("Resume processed successfully!")
                    st.session_state["resume_processed"] = True
                else:
                    st.error(f"Error: {response.json().get('detail')}")

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about the resume"):
    if not st.session_state.get("resume_processed"):
        st.warning("Please upload and process a resume first.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get answer from backend
        with st.spinner("Thinking..."):
            response = requests.post(f"{BACKEND_URL}/ask", json={"question": prompt})
            
            if response.status_code == 200:
                answer = response.json().get("answer")
                # Add assistant message to chat history
                st.session_state.messages.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.markdown(answer)
            else:
                st.error("Failed to get an answer.")

# Optional: Add clear chat button
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()
