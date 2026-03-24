import re
from typing import List

def clean_text(text: str) -> str:
    """Cleans extracted text by removing extra whitespace and special characters."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """
    Splits text into chunks of approximately `chunk_size` words.
    Includes an overlap to maintain context.
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
            
    return chunks

if __name__ == "__main__":
    # Test block
    # test_text = "This is a test resume string with some words to chunk accordingly."
    # print(chunk_text(test_text, chunk_size=5))
    pass
