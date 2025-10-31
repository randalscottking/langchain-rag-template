# Langchain RAG Template with Chroma and Claude

A production-ready template for building a Retrieval-Augmented Generation (RAG) system using:
- **Langchain** - Framework for LLM applications
- **Chroma** - Vector database for semantic search
- **Claude (Sonnet 4)** - Anthropic's LLM for generation
- **HuggingFace Embeddings** - For document embeddings

## Features

- ✅ Document loading from multiple file types (TXT, PDF, Markdown)
- ✅ Automatic text chunking with overlap
- ✅ Persistent vector storage with Chroma
- ✅ Semantic search retrieval
- ✅ Claude-powered answer generation
- ✅ Source attribution for answers
- ✅ Easy-to-use Python class interface

## Installation

1. **Clone or download the template files**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set up your API key:**

Create a `.env` file in the project directory:
```
ANTHROPIC_API_KEY=your_api_key_here
```

Or set it as an environment variable:
```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

## Quick Start

### 1. Prepare Your Documents

Create a `documents` directory and add your text files, PDFs, or Markdown files:
```bash
mkdir documents
# Add your files to the documents/ directory
```

### 2. Basic Usage

```python
from langchain_rag_template import RAGSystem

# Initialize the RAG system
rag = RAGSystem(
    model_name="claude-sonnet-4-20250514",
    persist_directory="./chroma_db",
    collection_name="my_documents"
)

# Load and index documents (first time only)
documents = rag.load_documents("./documents")
chunks = rag.split_documents(documents)
rag.create_vectorstore(chunks)

# Setup retriever and chain
rag.setup_retriever(k=4)
rag.create_rag_chain()

# Ask questions
answer = rag.query("What is the main topic?")
print(answer)
```

### 3. Using an Existing Vector Store

After creating the vector store once, you can load it directly:

```python
from langchain_rag_template import RAGSystem

rag = RAGSystem(persist_directory="./chroma_db")
rag.load_existing_vectorstore()
rag.setup_retriever()
rag.create_rag_chain()

# Query immediately
answer = rag.query("Your question here")
```

## Advanced Usage

### Custom Prompt Template

```python
custom_prompt = """You are a helpful research assistant.
Answer the question based on the following context.
If the answer is not in the context, say so clearly.

Context: {context}

Question: {question}

Detailed Answer:"""

rag.create_rag_chain(custom_prompt=custom_prompt)
```

### Get Sources with Answer

```python
result = rag.query_with_sources("What are the key findings?")

print(f"Answer: {result['answer']}")
print(f"\nBased on {len(result['sources'])} sources:")
for source in result['sources']:
    print(f"- {source['content'][:100]}...")
    print(f"  Metadata: {source['metadata']}")
```

### Adjust Retrieval Parameters

```python
# Use MMR (Maximum Marginal Relevance) for more diverse results
rag.setup_retriever(search_type="mmr", k=6)

# Or stick with similarity search
rag.setup_retriever(search_type="similarity", k=4)
```

### Custom Chunking Strategy

```python
chunks = rag.split_documents(
    documents,
    chunk_size=500,      # Smaller chunks for more precise retrieval
    chunk_overlap=100    # Overlap to maintain context
)
```

## Configuration Options

### RAGSystem Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `anthropic_api_key` | `None` | API key (uses env var if not provided) |
| `model_name` | `claude-sonnet-4-20250514` | Claude model to use |
| `embedding_model` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `persist_directory` | `./chroma_db` | Where to store Chroma database |
| `collection_name` | `rag_collection` | Name of the collection |

### Available Claude Models

- `claude-sonnet-4-20250514` - Latest Sonnet (recommended)
- `claude-opus-4-20250514` - Most capable
- `claude-3-5-sonnet-20241022` - Previous version

## Project Structure

```
.
├── langchain_rag_template.py  # Main RAG system class
├── simple_example.py          # Quick start example
├── requirements.txt           # Python dependencies
├── .env                       # API keys (create this)
├── documents/                 # Your documents (create this)
└── chroma_db/                 # Vector store (auto-created)
```

## SQL Integration Example

Since you work with SQL, here's how to use RAG with SQL query results:

```python
import pandas as pd
from langchain.schema import Document

# Get data from SQL
df = pd.read_sql("SELECT * FROM documentation", conn)

# Convert to documents
documents = [
    Document(
        page_content=row['content'],
        metadata={'id': row['id'], 'category': row['category']}
    )
    for _, row in df.iterrows()
]

# Index documents
chunks = rag.split_documents(documents)
rag.create_vectorstore(chunks)
```

## Troubleshooting

### Issue: "ANTHROPIC_API_KEY not found"
- Make sure your `.env` file is in the same directory
- Or pass the key directly: `RAGSystem(anthropic_api_key="your-key")`

### Issue: "No documents found"
- Check that your documents directory path is correct
- Verify file types are supported (.txt, .pdf, .md)

### Issue: Slow performance
- Reduce `chunk_size` or `k` (number of retrieved documents)
- Use a smaller embedding model
- Consider using Claude Haiku for faster responses

## Best Practices

1. **Chunk Size**: Start with 1000 characters, adjust based on your content
2. **Overlap**: Use 10-20% of chunk_size for overlap
3. **Retrieval K**: Start with 3-5 documents, increase if answers lack context
4. **Prompts**: Customize prompts for your specific use case
5. **Persistence**: Always use persist_directory to avoid re-indexing

## License

This is a template - use it however you like!

## Resources

- [Langchain Documentation](https://python.langchain.com/)
- [Claude API Documentation](https://docs.anthropic.com/)
- [Chroma Documentation](https://docs.trychroma.com/)
