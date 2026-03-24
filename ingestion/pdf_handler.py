import fitz  # PyMuPDF
import os
from PIL import Image
from typing import List

def convert_pdf_to_images(pdf_path: str, output_folder: str) -> List[str]:
    """
    Converts each page of a PDF into an image and saves it to the output folder.
    Returns a list of image paths.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    doc = fitz.open(pdf_path)
    image_paths = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))  # Optimized resolution for VLM
        image_name = f"page_{page_num + 1}.png"
        image_path = os.path.join(output_folder, image_name)
        
        # Convert to PIL Image and save
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img.save(image_path, "PNG")
        image_paths.append(image_path)

    doc.close()
    return image_paths

def extract_text_directly(pdf_path: str) -> str:
    """
    Attempts to extract text directly from the PDF (for digital/searchable PDFs).
    Returns the text if found, else empty string.
    """
    text = ""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception as e:
        print(f"Error extracting text directly: {e}")
    return text.strip()

if __name__ == "__main__":
    # Test block
    # convert_pdf_to_images("sample.pdf", "../data/images")
    pass
