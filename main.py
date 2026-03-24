from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import os
import shutil
import fitz
from typing import List, Optional
from ingestion.pdf_handler import convert_pdf_to_images, extract_text_directly
from vision.vlm_processor import extract_text_from_images, clear_vlm_model
from processing.text_utils import clean_text, chunk_text
from embeddings.embedder import get_embeddings
from retrieval.vector_db import VectorDB
from qa.qa_engine import generate_answer

app = FastAPI(title="LLM-powered Resume QA API")

# Global storage for the current resume's vector DB and chunks
# In a real app, this would be per-session or stored in a persistent DB
vector_db = None
chunks_cache = []

class QuestionRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_resume(file: UploadFile = File(...)):
    global vector_db, chunks_cache
    
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    # Save uploaded file
    temp_pdf_path = f"temp_{file.filename}"
    with open(temp_pdf_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # 1. Try Direct Text Extraction (Searchable PDF)
        print("Attempting direct text extraction...")
        full_text = extract_text_directly(temp_pdf_path)
        page_count = 1
        
        if full_text:
            print("Successfully extracted text directly from PDF.")
            # Still get page count for metadata
            doc = fitz.open(temp_pdf_path)
            page_count = len(doc)
            doc.close()
        else:
            print("Direct extraction failed or empty. Falling back to VLM OCR...")
            # 2. Convert PDF to Images
            image_folder = "data/images"
            image_paths = convert_pdf_to_images(temp_pdf_path, image_folder)
            page_count = len(image_paths)
            
            # 3. Vision: Extract Text using VLM
            full_text = extract_text_from_images(image_paths)
        
        # 4. Processing: Clean and Chunk
        cleaned_text = clean_text(full_text)
        chunks = chunk_text(cleaned_text)
        chunks_cache = chunks
        
        # 5. Embeddings & Vector DB
        embeddings = get_embeddings(chunks)
        vector_db = VectorDB(dimension=len(embeddings[0]))
        vector_db.add_embeddings(embeddings, chunks)
        
        return {"message": "Resume processed successfully.", "page_count": page_count}
    
    except Exception as e:
        print(f"Error in upload_resume: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)
        # Clear VLM model from memory after processing
        clear_vlm_model()

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    global vector_db
    
    if vector_db is None:
        raise HTTPException(status_code=400, detail="Please upload a resume first.")
    
    try:
        # 1. Convert question to embedding
        question_embedding = get_embeddings([request.question])[0]
        
        # 2. Retrieve top-k chunks
        results = vector_db.search(question_embedding, k=3)
        context_chunks = [res[0] for res in results]
        
        # 3. Generate answer
        answer = generate_answer(request.question, context_chunks)
        
        return {"answer": answer, "sources": context_chunks}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
