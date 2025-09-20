# RAG Application with LlamaIndex, FastAPI, and Qdrant

A Retrieval-Augmented Generation (RAG) application built with LlamaIndex, FastAPI, and Qdrant vector database.

## Setup

1. Start Qdrant database:
```bash
docker-compose up -d
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your configuration in `.env`:
```
OPENAI_API_KEY=your_openai_api_key_here
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=documents
```

4. Add documents to the `data/` directory (txt, pdf, etc.)

## Running the Application

```bash
python rag_app.py
```

The API will be available at `http://localhost:8000`

## API Endpoints

- `GET /` - Health check
- `GET /health` - Check RAG system status
- `POST /query` - Query the documents

### Example Query

```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is RAG?"}'
```

## Qdrant Management

- Qdrant UI: `http://localhost:6333/dashboard`
- Collections are automatically created when documents are indexed
- Embeddings are persistently stored in Qdrant

## Interactive Documentation

Visit `http://localhost:8000/docs` for Swagger UI documentation.