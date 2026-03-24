from sentence_transformers import SentenceTransformer
from typing import List

# Use a small, efficient local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(text_chunks: List[str]) -> List[List[float]]:
    """
    Converts a list of text chunks into embeddings using Sentence Transformers.
    """
    if not text_chunks:
        return []
    
    # Encode returns a numpy array, we convert it to a list
    embeddings = model.encode(text_chunks)
    return embeddings.tolist()

if __name__ == "__main__":
    # Test block
    test_chunks = ["Hello world", "Resume processing"]
    print(get_embeddings(test_chunks))
