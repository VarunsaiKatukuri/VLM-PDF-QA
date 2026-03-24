# 📄 PDF-VLM_Extracter: Local AI Resume PDF QA

A high-performance, privacy-focused AI application that allows you to chat with your resume PDF using entirely local models. No data leaves your machine, and no expensive API keys are required.

## 🚀 Features
- **Hybrid Extraction Pipeline**: 
  - **Instant**: Direct text extraction for digital (searchable) PDFs.
  - **Vision-Powered**: Fallback to local VLM for scanned or image-based PDFs.
- **Ultra-Fast Local Inference**: Running lightweight models (256M and 135M) that work on standard laptop CPUs.
- **RAG Architecture**: Uses FAISS vector storage for grounded, context-aware answers.
- **Privacy First**: 100% offline-capable once models are downloaded.

## 🛠️ The Tech Stack
- **Vision (OCR/Extraction):** [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) — An extremely lightweight vision model optimized for speed.
- **QA LLM:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) — A tiny yet powerful model for professional RAG tasks.
- **Embeddings:** `all-MiniLM-L6-v2` via Sentence Transformers.
- **Vector DB:** FAISS.
- **Backend:** FastAPI (Python).
- **Frontend:** Streamlit.

## 📂 Project Structure
- `main.py`: The FastAPI backend orchestrating the pipeline.
- `app.py`: The Streamlit frontend for the chat interface.
- `ingestion/`: Handles PDF loading and image conversion.
- `vision/`: Contains local VLM inference logic.
- `qa/`: Contains local LLM generation logic.
- `embeddings/`: Handles local vector representations.
- `retrieval/`: Manages the FAISS vector database.

## ⚙️ How It Works (Step-by-Step)

1. **Upload**: You upload a PDF via the Streamlit UI.
2. **Hybrid Extraction**:
   - The system first attempts to read the text layer directly (takes < 1s).
   - If no text is found (e.g., a scan), it converts the PDF to images and uses **SmolVLM** to "see" and transcribe the text.
3. **Chunking & Embedding**: The extracted text is cleaned, split into semantic chunks, and converted into mathematical vectors.
4. **Vector Storage**: Chunks are stored in **FAISS** for fast similarity searching.
5. **Retrieval**: When you ask a question, the system finds the 3 most relevant sections of your resume.
6. **Local Generation**: The **SmolLM2** model reads those 3 sections and generates a professional answer instantly.

## 🚀 Getting Started

1. **Clone the project** and navigate into the directory.
2. **Create a Virtual Environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **Set Up Environment**:
   Create a `.env` file with your Hugging Face Token (required to download gated models):
   ```
   HF_TOKEN=your_token_here
   ```
5. **Run the Backend**:
   ```powershell
   python main.py
   ```
6. **Run the Frontend**:
   ```powershell
   streamlit run app.py
   ```

## 🔮 Future Improvements
- [ ] **Multi-Format Support**: Support for `.docx`, `.txt`, and `.html` files.
- [ ] **Advanced RAG**: Implement re-ranking (Cross-Encoders) for even higher accuracy.
- [ ] **Quantization**: Support for GGUF/bitsandbytes to run even larger models on low-VRAM hardware.
- [ ] **UI Polish**: Add dark mode toggle and chat history persistence.
- [ ] **Dockerization**: Easy one-click deployment using Docker.
