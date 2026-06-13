import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [
   
    """Retrieval-Augmented Generation (RAG) is an AI architecture
    that combines information retrieval with text generation.""",

    """RAG retrieves relevant documents from a knowledge base
    before generating an answer.""",

    """RAG reduces hallucinations because answers are grounded
    in retrieved information rather than relying only on model memory.""",

    """FAISS is a vector database library developed by Meta
    for efficient similarity search.""",

    """Embeddings convert text into numerical vectors
    that capture semantic meaning."""
]


doc_embeddings = embed_model.encode(documents)

index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(np.array(doc_embeddings).astype('float32'))

print(f"Indexed {index.ntotal} documents.") 