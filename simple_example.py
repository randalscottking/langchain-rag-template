"""
Simple Usage Example for Langchain RAG with Chroma and Claude

This script demonstrates a quick setup and usage of the RAG system.
"""

from langchain_rag_template import RAGSystem

# Setup
rag = RAGSystem(
    model_name="claude-sonnet-4-20250514",
    persist_directory="./chroma_db",
    collection_name="my_knowledge_base"
)

# First time setup: Load and index documents
print("Loading documents...")
documents = rag.load_documents(
    directory_path="./documents",  # Change to your documents directory
    file_types=[".txt", ".pdf", ".md"]
)

print("Splitting documents...")
chunks = rag.split_documents(documents, chunk_size=1000, chunk_overlap=200)

print("Creating vector store...")
rag.create_vectorstore(chunks)

# Setup retriever and chain
rag.setup_retriever(search_type="similarity", k=4)
rag.create_rag_chain()

# Ask questions
questions = [
    "What are the main topics covered in the documents?",
    "Can you summarize the key findings?",
]

for question in questions:
    print(f"\n{'='*60}")
    print(f"Q: {question}")
    print(f"{'='*60}")
    
    result = rag.query_with_sources(question)
    
    print(f"\nA: {result['answer']}")
    print(f"\n(Based on {len(result['sources'])} source documents)")
