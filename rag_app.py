import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, StorageContext
from llama_index.core.embeddings import resolve_embed_model
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client

load_dotenv()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: list = []

class RAGApplication:
    def __init__(self, data_dir="./data", model_name="gpt-3.5-turbo"):
        """
        Initialize the RAG application
        
        Args:
            data_dir: Directory containing documents to index
            model_name: OpenAI model to use for generation
        """
        self.data_dir = data_dir
        self.model_name = model_name
        self.index = None
        self.query_engine = None
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.collection_name = os.getenv("QDRANT_COLLECTION_NAME", "documents")
        
        # Set up LLM and embedding model
        Settings.llm = OpenAI(model=model_name, temperature=0.1)
        Settings.embed_model = resolve_embed_model("local:BAAI/bge-small-en-v1.5")
        
        # Initialize Qdrant client and vector store
        self.client = qdrant_client.QdrantClient(url=self.qdrant_url)
        self.vector_store = QdrantVectorStore(
            client=self.client, 
            collection_name=self.collection_name
        )
        
    def load_documents(self):
        """Load documents from the data directory"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory {self.data_dir} not found")
        
        documents = SimpleDirectoryReader(self.data_dir).load_data()
        print(f"Loaded {len(documents)} documents")
        return documents
        
    def create_index(self):
        """Create vector index from documents using Qdrant"""
        documents = self.load_documents()
        
        # Create storage context with Qdrant vector store
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        
        # Create index with Qdrant storage
        self.index = VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context
        )
        print(f"Vector index created successfully with Qdrant (collection: {self.collection_name})")
        
    def setup_query_engine(self):
        """Set up the query engine"""
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first")
        
        self.query_engine = self.index.as_query_engine()
        print("Query engine set up successfully")
        
    def query(self, question):
        """Query the RAG system"""
        if self.query_engine is None:
            raise ValueError("Query engine not set up. Call setup_query_engine() first")
        
        response = self.query_engine.query(question)
        return response
        
    def initialize(self):
        """Initialize the complete RAG pipeline"""
        self.create_index()
        self.setup_query_engine()
        print("RAG application initialized successfully")

# Initialize RAG application
rag_app = RAGApplication()

# Initialize FastAPI app
app = FastAPI(title="RAG Application API", description="A RAG application built with LlamaIndex")

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG application on startup"""
    try:
        rag_app.initialize()
        print("RAG API ready!")
    except Exception as e:
        print(f"Failed to initialize RAG application: {e}")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "RAG Application API is running"}

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query the RAG system with a question"""
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        response = rag_app.query(request.question)
        
        # Extract sources if available
        sources = []
        if hasattr(response, 'source_nodes'):
            sources = [node.node.metadata.get('file_name', 'Unknown') for node in response.source_nodes]
        
        return QueryResponse(
            answer=str(response),
            sources=sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/health")
async def health_check():
    """Check if the RAG system is properly initialized"""
    is_initialized = rag_app.query_engine is not None
    return {
        "status": "healthy" if is_initialized else "not_initialized",
        "rag_initialized": is_initialized
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)