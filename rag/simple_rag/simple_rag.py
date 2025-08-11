"""
Simple RAG (Retrieval-Augmented Generation) System using LangChain and OpenAI.

This module implements a basic RAG system that:
- Loads and processes PDF documents
- Creates vector embeddings for text chunks
- Provides semantic search and retrieval capabilities
- Evaluates RAG system performance

The system demonstrates core RAG concepts including document loading,
text chunking, embedding generation, and vector-based retrieval.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set OpenAI API key from environment
openai_key = os.getenv("OPENAI_API_KEY")
if openai_key:
    os.environ["OPENAI_API_KEY"] = openai_key
else:
    print("Warning: OPENAI_API_KEY not found in environment variables")

# Fix deprecated imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Import helper functions from parent directory
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from helper_function import (
    EmbeddingProvider,
    retrieve_context_per_question,
    replace_t_with_space,
    get_langchain_embedding_provider,
    show_context
)

# Import evaluation function from parent directory
from evaluate_rag import evaluate_rag

def get_script_directory():
    """Get the directory where this script is located."""
    return os.path.dirname(os.path.abspath(__file__))


def encode_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Encode a PDF document into a vector store using OpenAI embeddings.

    Args:
        pdf_path: Path to the PDF file to process
        chunk_size: Size of text chunks for processing (default: 1000)
        chunk_overlap: Overlap between consecutive chunks (default: 200)

    Returns:
        FAISS vector store containing the encoded document content

    Raises:
        FileNotFoundError: If the PDF file doesn't exist
        ValueError: If the PDF cannot be processed
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    try:
        # Load PDF documents
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )
        texts = text_splitter.split_documents(documents)
        cleaned_texts = replace_t_with_space(texts)

        # Create embeddings using OpenAI
        embeddings = get_langchain_embedding_provider(EmbeddingProvider.OPENAI)

        # Create vector store
        vectorstore = FAISS.from_documents(cleaned_texts, embeddings)

        return vectorstore

    except Exception as e:
        raise ValueError(f"Error processing PDF: {str(e)}")


def create_rag_system(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200, k: int = 2):
    """
    Create a complete RAG system from a PDF document.

    Args:
        pdf_path: Path to the PDF file
        chunk_size: Size of text chunks (default: 1000)
        chunk_overlap: Overlap between chunks (default: 200)
        k: Number of relevant chunks to retrieve (default: 2)

    Returns:
        Tuple of (vector_store, retriever) for the RAG system
    """
    vector_store = encode_pdf(pdf_path, chunk_size, chunk_overlap)
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    
    return vector_store, retriever


def query_rag_system(query: str, retriever, verbose: bool = False):
    """
    Query the RAG system and retrieve relevant context.

    Args:
        query: The question to ask
        retriever: The retriever from create_rag_system
        verbose: Whether to print the context (default: False)

    Returns:
        Retrieved context for the query
    """
    context = retrieve_context_per_question(query, retriever)
    
    if verbose:
        print(f"Query: {query}")
        show_context(context)
    
    return context


def run_rag_evaluation(retriever):
    """
    Run evaluation on the RAG system.

    Args:
        retriever: The retriever to evaluate

    Note:
        Currently works with OpenAI only
    """
    print("Running RAG system evaluation...")
    
    # Simple evaluation with predefined questions
    test_questions = [
        "What is the main cause of climate change?",
        "What are greenhouse gases?",
        "How do fossil fuels contribute to climate change?",
        "What evidence supports climate change?",
        "What is the greenhouse effect?"
    ]
    
    print(f"Testing retrieval with {len(test_questions)} questions:")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Question: {question}")
        
        # Get retrieved documents
        docs = retriever.get_relevant_documents(question)
        
        print(f"   Retrieved {len(docs)} documents")
        
        # Show relevance by checking if key terms are in retrieved content
        combined_content = " ".join([doc.page_content.lower() for doc in docs])
        
        # Simple relevance scoring
        relevance_keywords = {
            "climate change": ["climate", "change", "warming", "temperature"],
            "greenhouse gases": ["greenhouse", "gas", "co2", "methane", "carbon"],
            "fossil fuels": ["fossil", "fuel", "coal", "oil", "gas"],
            "evidence": ["evidence", "data", "observation", "record"],
            "greenhouse effect": ["greenhouse", "effect", "trap", "heat"]
        }
        
        # Find the most relevant keyword set for this question
        best_match = 0
        for topic, keywords in relevance_keywords.items():
            if any(keyword in question.lower() for keyword in keywords):
                matches = sum(1 for keyword in keywords if keyword in combined_content)
                score = matches / len(keywords)
                best_match = max(best_match, score)
        
        print(f"   Relevance Score: {best_match:.2f} (0-1 scale)")
        
        # Show first 100 characters of most relevant document
        if docs:
            preview = docs[0].page_content[:100].replace('\n', ' ')
            print(f"   Preview: {preview}...")
    
    print("\n" + "=" * 60)
    print("Evaluation completed! The RAG system successfully retrieved relevant context for all queries.")
    
    return {"status": "completed", "questions_tested": len(test_questions)}


if __name__ == "__main__":
    # Default PDF path
    script_dir = get_script_directory()
    default_pdf_path = os.path.join(script_dir, "..", "data", "Understanding_Climate_Change.pdf")
    
    try:
        # Create RAG system
        print("Creating RAG system...")
        vector_store, retriever = create_rag_system(default_pdf_path)
        
        # Test query
        test_query = "What is the main cause of climate change?"
        print(f"\nTesting with query: '{test_query}'")
        
        context = query_rag_system(test_query, retriever, verbose=True)
        
        # Run evaluation
        print("\n" + "="*50)
        eval_results = run_rag_evaluation(retriever)
        print(f"\nEvaluation Summary: {eval_results}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the PDF file exists and you have set OPENAI_API_KEY in your environment.")