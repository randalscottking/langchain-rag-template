"""
Langchain RAG Template with Chroma Vector Store and Claude LLM

This template demonstrates how to build a Retrieval-Augmented Generation (RAG) system
using Langchain, Chroma as the vector store, and Claude as the LLM.

Prerequisites:
pip install langchain langchain-anthropic chromadb langchain-community pypdf python-dotenv
"""

import os
from dotenv import load_dotenv
from typing import List

from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.embeddings import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()


class RAGSystem:
    """
    A RAG system using Chroma for vector storage and Claude for generation.
    """

    def __init__(
        self,
        anthropic_api_key: str = None,
        model_name: str = "claude-sonnet-4-20250514",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_collection",
    ):
        """
        Initialize the RAG system.

        Args:
            anthropic_api_key: Anthropic API key (defaults to ANTHROPIC_API_KEY env var)
            model_name: Claude model to use
            embedding_model: HuggingFace embedding model
            persist_directory: Directory to persist Chroma database
            collection_name: Name of the Chroma collection
        """
        self.api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set")

        # Initialize Claude LLM
        self.llm = ChatAnthropic(
            model=model_name,
            anthropic_api_key=self.api_key,
            temperature=0.7,
            max_tokens=4096,
        )

        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

        # Initialize vector store
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.vectorstore = None
        self.retriever = None
        self.chain = None

    def load_documents(self, directory_path: str, file_types: List[str] = None):
        """
        Load documents from a directory.

        Args:
            directory_path: Path to directory containing documents
            file_types: List of file extensions to load (e.g., ['.txt', '.pdf'])
        """
        documents = []

        if file_types is None:
            file_types = [".txt", ".pdf", ".md"]

        for file_type in file_types:
            if file_type == ".pdf":
                loader = DirectoryLoader(
                    directory_path,
                    glob=f"**/*{file_type}",
                    loader_cls=PyPDFLoader,
                )
            else:
                loader = DirectoryLoader(
                    directory_path,
                    glob=f"**/*{file_type}",
                    loader_cls=TextLoader,
                )

            documents.extend(loader.load())

        print(f"Loaded {len(documents)} documents from {directory_path}")
        return documents

    def split_documents(self, documents, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Split documents into chunks for embedding.

        Args:
            documents: List of documents to split
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        splits = text_splitter.split_documents(documents)
        print(f"Split into {len(splits)} chunks")
        return splits

    def create_vectorstore(self, documents):
        """
        Create or load Chroma vector store from documents.

        Args:
            documents: List of document chunks to embed
        """
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )

        print(f"Vector store created with {len(documents)} documents")
        return self.vectorstore

    def load_existing_vectorstore(self):
        """
        Load an existing Chroma vector store from disk.
        """
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

        print("Loaded existing vector store")
        return self.vectorstore

    def setup_retriever(self, search_type: str = "similarity", k: int = 4):
        """
        Setup the retriever for the vector store.

        Args:
            search_type: Type of search ('similarity' or 'mmr')
            k: Number of documents to retrieve
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or load_existing_vectorstore first.")

        self.retriever = self.vectorstore.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )

        print(f"Retriever setup with search_type={search_type}, k={k}")
        return self.retriever

    def create_rag_chain(self, custom_prompt: str = None):
        """
        Create the RAG chain combining retrieval and generation.

        Args:
            custom_prompt: Optional custom prompt template
        """
        if self.retriever is None:
            raise ValueError("Retriever not initialized. Call setup_retriever first.")

        # Default prompt template
        if custom_prompt is None:
            template = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise.

Context: {context}

Question: {question}

Answer:"""
        else:
            template = custom_prompt

        prompt = ChatPromptTemplate.from_template(template)

        # Create the RAG chain
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        print("RAG chain created")
        return self.chain

    def query(self, question: str):
        """
        Query the RAG system.

        Args:
            question: Question to ask

        Returns:
            Answer from the RAG system
        """
        if self.chain is None:
            raise ValueError("RAG chain not initialized. Call create_rag_chain first.")

        return self.chain.invoke(question)

    def query_with_sources(self, question: str):
        """
        Query the RAG system and return both answer and source documents.

        Args:
            question: Question to ask

        Returns:
            Dictionary with 'answer' and 'sources'
        """
        if self.retriever is None:
            raise ValueError("Retriever not initialized. Call setup_retriever first.")

        # Retrieve relevant documents
        docs = self.retriever.invoke(question)

        # Generate answer
        answer = self.query(question)

        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                }
                for doc in docs
            ],
        }


# Example usage
def main():
    """
    Example usage of the RAG system.
    """
    # Initialize RAG system
    rag = RAGSystem(
        model_name="claude-sonnet-4-20250514",
        persist_directory="./chroma_db",
        collection_name="my_documents",
    )

    # Option 1: Create new vector store from documents
    # documents = rag.load_documents("./data", file_types=[".txt", ".pdf"])
    # chunks = rag.split_documents(documents, chunk_size=1000, chunk_overlap=200)
    # rag.create_vectorstore(chunks)

    # Option 2: Load existing vector store
    rag.load_existing_vectorstore()

    # Setup retriever and chain
    rag.setup_retriever(search_type="similarity", k=4)
    rag.create_rag_chain()

    # Query the system
    question = "What is the main topic of the documents?"
    answer = rag.query(question)
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")

    # Query with sources
    result = rag.query_with_sources(question)
    print(f"\nAnswer: {result['answer']}")
    print(f"\nSources ({len(result['sources'])} documents):")
    for i, source in enumerate(result["sources"], 1):
        print(f"\nSource {i}:")
        print(f"Content: {source['content'][:200]}...")
        print(f"Metadata: {source['metadata']}")


if __name__ == "__main__":
    main()
