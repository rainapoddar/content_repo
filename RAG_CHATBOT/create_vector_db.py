import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_vector_db():
    print("--- Starting Vector DB Creation ---")
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    templates_dir = os.path.join(base_dir, "templates")
    db_path = os.path.join(base_dir, "faiss_index")
    
    # Ensure templates directory exists
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
        print(f"Created templates directory at: {templates_dir}")
        
    print(f"Reading templates from: {templates_dir}")
    
    # Load all documents from templates folder
    documents = []
    
    # Custom loading for txt and pdf files
    for filename in os.listdir(templates_dir):
        file_path = os.path.join(templates_dir, filename)
        if filename.endswith(".txt"):
            try:
                loader = TextLoader(file_path, encoding="utf-8")
                documents.extend(loader.load())
                print(f"Loaded text file: {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        elif filename.endswith(".pdf"):
            try:
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
                print(f"Loaded PDF file: {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                
    if not documents:
        print("[ERROR] No documents found in templates directory! Please add text or PDF templates.")
        return

    # Text Splitting
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    docs = text_splitter.split_documents(documents)
    print(f"Created {len(docs)} chunks.")

    # Embeddings
    print("Loading HuggingFace Embeddings model ('all-MiniLM-L6-v2')...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # FAISS Vector Store
    print("Building FAISS vector database...")
    db = FAISS.from_documents(docs, embeddings)
    
    # Save vector store
    print(f"Saving vector database to: {db_path}")
    db.save_local(db_path)
    print("[SUCCESS] Vector database created and saved successfully!")

if __name__ == "__main__":
    build_vector_db()
