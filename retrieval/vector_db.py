import faiss
import numpy as np
from typing import List, Tuple

class VectorDB:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks = []

    def add_embeddings(self, embeddings: List[List[float]], text_chunks: List[str]):
        """Adds embeddings and their corresponding text chunks to the database."""
        embeddings_np = np.array(embeddings).astype('float32')
        self.index.add(embeddings_np)
        self.chunks.extend(text_chunks)

    def search(self, query_embedding: List[float], k: int = 3) -> List[Tuple[str, float]]:
        """Searches the database for the top-k most similar chunks."""
        query_np = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_np, k)
        
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx != -1:
                results.append((self.chunks[idx], float(distances[0][i])))
        return results

    def save(self, path: str):
        """Saves the index to a file."""
        faiss.write_index(self.index, path)

    def load(self, path: str):
        """Loads the index from a file."""
        self.index = faiss.read_index(path)

if __name__ == "__main__":
    # Test block
    # db = VectorDB(dimension=1536)
    # db.add_embeddings([[0.1]*1536], ["chunk 1"])
    # print(db.search([0.1]*1536))
    pass
