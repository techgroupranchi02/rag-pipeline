import os
import numpy as np
import json
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.metrics.pairwise import cosine_similarity

# LangChain imports
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI

# Google Generative AI
import google.generativeai as genai

from sentence_transformers import SentenceTransformer
import numpy as np
import tempfile

# Load environment variables — first from local .env, then fall back to parent project .env
load_dotenv()  # local rag_pipeline/.env
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '.env'), override=False)

# Configure logging to file
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.log')),
        logging.StreamHandler(),
    ]
)

class Config:
    """Configuration class for all settings"""
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    MONGODB_URI = "mongodb://31.97.230.38:27017/"
    DATABASE_NAME = "avt_database"
    COLLECTION_NAME = "documents"
    JSON_FILE_PATH = 'screens.json'
    EMBEDDING_MODEL = "models/embedding-001"
    LLM_MODEL = "gemini-2.5-flash"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TEMPERATURE = 0.2
    USE_LOCAL_EMBEDDINGS = True  # Use local embeddings to avoid API limits

class LocalEmbeddings(Embeddings):
    """Local embedding model to avoid API limits"""
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def embed_documents(self, texts):
        """Embed documents using local model"""
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text):
        """Embed a query using local model"""
        return self.model.encode([text])[0].tolist()

class GoogleEmbeddings(Embeddings):
    """Custom embedding class using Google's embedding model"""
    def __init__(self, api_key):
        if not api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        self.model = Config.EMBEDDING_MODEL
        
    def embed_documents(self, texts):
        """Embed documents using Google's embedding model."""
        embeddings = []
        for text in texts:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="RETRIEVAL_DOCUMENT"
            )
            embeddings.append(result["embedding"])
        return embeddings
    
    def embed_query(self, text):
        """Embed a query using Google's embedding model."""
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="RETRIEVAL_QUERY"
        )
        return result["embedding"]

class MongoDBManager:
    """Manager class for MongoDB operations"""
    def __init__(self):
        self.client = MongoClient(Config.MONGODB_URI)
        self.db = self.client[Config.DATABASE_NAME]
        self.collection = self.db[Config.COLLECTION_NAME]
    
    def store_documents(self, texts, metadatas, vectors):
        """Store documents with embeddings in MongoDB"""
        for i in range(len(texts)):
            record = {
                "text": texts[i],
                "metadata": metadatas[i],
                "embedding": vectors[i],
                "embedding_type": "local" if Config.USE_LOCAL_EMBEDDINGS else "google"
            }
            self.collection.insert_one(record)
    
    def get_all_documents(self):
        """Fetch all documents from MongoDB"""
        return list(self.collection.find({}))
    
    def clear_collection(self):
        """Clear all documents from the collection"""
        self.collection.delete_many({})
    
    def get_document_count(self):
        """Get the number of documents in the collection"""
        return self.collection.count_documents({})

class DocumentProcessor:
    """Class to handle document loading and processing"""
    
    @staticmethod
    def load_and_process_documents(json_file_path=None):
        """Load JSON documents and split them into chunks"""
        file_path = json_file_path or Config.JSON_FILE_PATH
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"JSON file not found: {file_path}")
        
        loader = JSONLoader(
            file_path=file_path,
            jq_schema='.',  # Loads the entire JSON
            text_content=False
        )
        json_documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        return text_splitter.split_documents(json_documents)
    
    @staticmethod
    def load_original_json(json_file_path=None):
        """Load the original JSON file for reference"""
        file_path = json_file_path or Config.JSON_FILE_PATH
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"JSON file not found: {file_path}")
            
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def process_json_data(json_data, temp_file_path=None):
        """Process JSON data directly (for API uploads)"""
        # Create temporary file if no path provided
        if temp_file_path is None:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                json.dump(json_data, f)
                temp_file_path = f.name
        
        # Process the temporary file
        documents = DocumentProcessor.load_and_process_documents(temp_file_path)
        
        # Clean up temporary file if we created it
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
            
        return documents

class QueryProcessor:
    """Class to handle query processing and retrieval"""
    def __init__(self, embeddings, mongo_manager):
        self.embeddings = embeddings
        self.mongo_manager = mongo_manager
    
    def query_mongodb(self, user_query, top_k=3):
        """Query MongoDB for similar documents using cosine similarity"""
        # Step 1: Embed the query
        query_embedding = self.embeddings.embed_query(user_query)

        # Step 2: Fetch all documents from MongoDB
        all_docs = self.mongo_manager.get_all_documents()
        if not all_docs:
            return "No documents found in the database."

        # Step 3: Extract embeddings and texts
        doc_embeddings = [doc["embedding"] for doc in all_docs]
        texts = [doc["text"] for doc in all_docs]

        # Step 4: Compute cosine similarity
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]

        # Step 5: Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(texts[i], similarities[i]) for i in top_indices]

class ResponseGenerator:
    """Class to generate responses using LLM"""
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=Config.LLM_MODEL,
            google_api_key=Config.GOOGLE_API_KEY,
            temperature=Config.TEMPERATURE
        )
    
    def generate_test_cases_json(self, context, question, original_data):
        """Generate test cases in JSON format using LLM with provided context"""
        prompt = self._create_json_prompt(context, question, original_data)
        
        try:
            response = self.llm.invoke(prompt)
            content = response.content
            
            # Try to extract JSON from the response
            return self._extract_json_from_response(content)
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return json.dumps({"error": f"Failed to generate response: {str(e)}"})
    
    def _extract_json_from_response(self, response_content):
        """Extract clean JSON from LLM response"""
        import re
        
        # Remove markdown code blocks if present
        content = re.sub(r'```json\s*', '', response_content)
        content = re.sub(r'```\s*$', '', content)
        
        # Find the first JSON array or object
        json_array_match = re.search(r'(\[.*\])', content, re.DOTALL)
        if json_array_match:
            return json_array_match.group(1).strip()
        
        json_object_match = re.search(r'(\{.*\})', content, re.DOTALL)
        if json_object_match:
            return json_object_match.group(1).strip()
        
        # If no JSON structure found, return the original content
        return content.strip()
    
    @staticmethod
    def _create_json_prompt(context, question, original_data):
        """Create formatted prompt for LLM to generate JSON response with descriptions"""
        return f"""
Based on the following screen information and web elements, generate additional test cases in the exact same JSON format as the input, but with added descriptions.

ORIGINAL DATA STRUCTURE (for reference):
{json.dumps(original_data, indent=2)}

CONTEXT INFORMATION:
{context}

USER REQUEST: {question}

INSTRUCTIONS:
1. Generate 3-5 additional test cases that follow the same JSON structure as the original data
2. Include complete test case objects with test_case_id, name, screen_id, url
3. Include test_actions arrays with proper order_list, test_action_value, action_name, etc.
4. Use consistent webelement_ids and test_action_ids (increment from existing ones)
5. Maintain the exact same JSON structure as the input
6. **IMPORTANT**: Add a "description" field to each test case object that provides a brief 1-2 sentence description of what the test case validates or tests
7. **IMPORTANT**: Add a "step_description" field to each test action that briefly describes what that specific action does
8. Return ONLY valid JSON - no explanations, no markdown, just the JSON array

ENHANCED STRUCTURE EXAMPLE:
[
  {{
    "screen": {{...}},
    "web_elements": [...],
    "test_case": {{
      "test_case_id": "...",
      "name": "...",
      "description": "Brief description of what this test case validates (1-2 sentences)",
      "screen_id": "...",
      "url": "..."
    }},
    "test_actions": [
      {{
        "order_list": 1,
        "step_description": "Brief description of this action step",
        "test_action_value": "...",
        "action_name": "Enter Text",
        "action_group_name": "Input",
        "test_action_name": "Type valid email",
        "webelement_id": "...",
        "test_action_id": "..."
      }}
    ],
    "export_timestamp": "2025-09-08T10:13:30.465Z",
    "project_id": "13"
  }}
]

IMPORTANT: 
- Each test case must have a "description" field explaining its purpose
- Each test action must have a "step_description" field explaining the action
- Each test action MUST have "action_group_name" (e.g. "Input", "Button", "Validation", "General", "Navigation") and "test_action_name" (a short descriptive name like "Type valid email", "Click submit")
- Your response must start with [ and end with ] and contain only valid JSON
- Make descriptions concise but informative
"""


from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import json
from typing import List, Optional, Dict, Any, Union
import uvicorn
import tempfile
import os
import asyncio

# Import your existing classes and functions
# from existing_code import (
#     Config,
#     LocalEmbeddings,
#     GoogleEmbeddings,
#     MongoDBManager,
#     DocumentProcessor,
#     QueryProcessor,
#     ResponseGenerator
# )

app = FastAPI(title="Test Case Generator API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3
    generate_test_cases: Optional[bool] = True

class JSONDataRequest(BaseModel):
    json_data: Dict[str, Any]
    query: str
    top_k: Optional[int] = 3
    generate_test_cases: Optional[bool] = True
    process_immediately: Optional[bool] = True

class JSONUploadRequest(BaseModel):
    json_data: Dict[str, Any]
    process_immediately: Optional[bool] = True

class DocumentResponse(BaseModel):
    text: str
    similarity_score: float
    metadata: dict

class TestCaseInfo(BaseModel):
    """Model for test case summary information"""
    test_case_id: str
    name: str
    description: Optional[str] = None
    screen_id: Optional[str] = None
    url: Optional[str] = None
    total_actions: int

class TestActionInfo(BaseModel):
    """Model for test action summary information"""
    order: int
    action_name: str
    step_description: Optional[str] = None
    target_element: Optional[str] = None

class TestCaseSummary(BaseModel):
    """Model for test case summary with actions"""
    test_case: TestCaseInfo
    actions: List[TestActionInfo]

# Enhanced response model that includes summaries
class TestCaseResponse(BaseModel):
    test_cases: Union[List[Dict[str, Any]], Dict[str, Any]]
    test_case_summaries: Optional[List[TestCaseSummary]] = None
    context_documents: List[DocumentResponse]
    total_test_cases: int

class StatusResponse(BaseModel):
    status: str
    message: str
    document_count: int

class UploadResponse(BaseModel):
    status: str
    message: str
    documents_processed: int
    total_documents: int

# Global instances
embeddings = None
mongo_manager = None
query_processor = None
response_generator = None
original_data = None
current_json_data = None

@app.on_event("startup")
async def startup_event():
    """Initialize components on application startup"""
    global embeddings, mongo_manager, query_processor, response_generator, original_data, current_json_data
    
    try:
        # Initialize embeddings
        if Config.USE_LOCAL_EMBEDDINGS:
            embeddings = LocalEmbeddings()
            print("Using local embeddings...")
        else:
            embeddings = GoogleEmbeddings(Config.GOOGLE_API_KEY)
            print("Using Google embeddings...")
        
        # Initialize managers
        mongo_manager = MongoDBManager()
        query_processor = QueryProcessor(embeddings, mongo_manager)
        response_generator = ResponseGenerator()
        
        # Load original JSON data if file exists
        if os.path.exists(Config.JSON_FILE_PATH):
            original_data = DocumentProcessor.load_original_json()
            current_json_data = original_data
            print(f"Loaded original JSON data from {Config.JSON_FILE_PATH}")
        else:
            original_data = {}
            current_json_data = {}
            print("No initial JSON file found. Please upload JSON data via API.")
        
        # Check and process documents if needed
        existing_docs = mongo_manager.get_all_documents()
        
        if existing_docs:
            # Check embedding type consistency
            first_doc = existing_docs[0]
            existing_embedding_type = first_doc.get("embedding_type", "unknown")
            current_embedding_type = "local" if Config.USE_LOCAL_EMBEDDINGS else "google"
            
            if existing_embedding_type != current_embedding_type:
                print(f"Recreating embeddings due to type mismatch...")
                mongo_manager.clear_collection()
                existing_docs = []
        
        if not existing_docs and os.path.exists(Config.JSON_FILE_PATH):
            print("Processing documents for the first time...")
            documents = DocumentProcessor.load_and_process_documents()
            
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            print("Generating embeddings...")
            vectors = embeddings.embed_documents(texts)
            
            print("Storing documents in MongoDB...")
            mongo_manager.store_documents(texts, metadatas, vectors)
            print(f"Stored {len(texts)} documents")
        
        print("API startup completed successfully")
        
    except Exception as e:
        print(f"Error during startup: {str(e)}")
        raise e

@app.get("/")
async def root():
    """Root endpoint"""
    doc_count = mongo_manager.get_document_count() if mongo_manager else 0
    return {
        "message": "Test Case Generator API with JSON Upload Support", 
        "status": "running",
        "document_count": doc_count,
        "has_json_data": current_json_data is not None
    }

@app.get("/status", response_model=StatusResponse)
async def get_status():
    """Get current system status"""
    try:
        doc_count = mongo_manager.get_document_count()
        return StatusResponse(
            status="success",
            message="System is running" if current_json_data else "System ready - please upload JSON data",
            document_count=doc_count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def extract_test_case_summaries(test_cases_data):
    """Extract summaries from test cases data for easier consumption"""
    summaries = []
    
    if isinstance(test_cases_data, list):
        for item in test_cases_data:
            if isinstance(item, dict) and 'test_case' in item:
                # Extract test case info
                test_case_data = item['test_case']
                test_case_info = TestCaseInfo(
                    test_case_id=test_case_data.get('test_case_id', ''),
                    name=test_case_data.get('name', ''),
                    description=test_case_data.get('description', 'No description provided'),
                    screen_id=test_case_data.get('screen_id'),
                    url=test_case_data.get('url'),
                    total_actions=len(item.get('test_actions', []))
                )
                
                # Extract actions info
                actions_info = []
                if 'test_actions' in item:
                    for action in item['test_actions']:
                        action_info = TestActionInfo(
                            order=action.get('order_list', 0),
                            action_name=action.get('action_name', ''),
                            step_description=action.get('step_description', 'No description provided'),
                            target_element=action.get('test_action_value', '')
                        )
                        actions_info.append(action_info)
                
                summary = TestCaseSummary(
                    test_case=test_case_info,
                    actions=actions_info
                )
                summaries.append(summary)
    
    return summaries

def clean_json_response(response_string: str) -> str:
    """Clean the LLM response to extract valid JSON"""
    # Remove any text before the first [ or {
    import re
    
    # Try to find JSON array first
    json_array_match = re.search(r'\[.*\]', response_string, re.DOTALL)
    if json_array_match:
        return json_array_match.group(0)
    
    # Try to find JSON object
    json_object_match = re.search(r'\{.*\}', response_string, re.DOTALL)
    if json_object_match:
        return json_object_match.group(0)
    
    # If no JSON structure found, return original
    return response_string

@app.post("/reload-documents")
async def reload_documents():
    """Reload and reprocess all documents using current JSON data"""
    global current_json_data
    
    try:
        if not current_json_data:
            raise HTTPException(status_code=400, detail="No JSON data available. Please upload JSON data first.")
        
        # Process current JSON data
        documents = DocumentProcessor.process_json_data(current_json_data)
        
        # Clear existing documents
        mongo_manager.clear_collection()
        
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Generate embeddings
        vectors = embeddings.embed_documents(texts)
        
        # Store in MongoDB
        mongo_manager.store_documents(texts, metadatas, vectors)
        
        return {
            "status": "success",
            "message": f"Reloaded {len(texts)} documents from current JSON data",
            "document_count": len(texts)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/count")
async def get_document_count():
    """Get the number of documents in the database"""
    try:
        count = mongo_manager.get_document_count()
        return {"document_count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/current-json/info")
async def get_current_json_info():
    """Get information about the currently loaded JSON data"""
    try:
        if not current_json_data:
            return {"has_data": False, "message": "No JSON data loaded"}
        
        # Basic info about the JSON structure
        if isinstance(current_json_data, list):
            return {
                "has_data": True,
                "type": "array",
                "item_count": len(current_json_data),
                "sample_structure": current_json_data[0] if current_json_data else {}
            }
        elif isinstance(current_json_data, dict):
            return {
                "has_data": True,
                "type": "object",
                "keys": list(current_json_data.keys()),
                "sample_structure": current_json_data
            }
        else:
            return {
                "has_data": True,
                "type": type(current_json_data).__name__,
                "sample": str(current_json_data)[:100] + "..." if len(str(current_json_data)) > 100 else str(current_json_data)
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# NEW ENDPOINT: Accept JSON data directly in request body (for programmatic use)
@app.post("/query-with-json", response_model=TestCaseResponse)
async def query_with_json_data(request: JSONDataRequest):
    """
    Endpoint that accepts JSON data directly in the request body (no file upload needed)
    This is designed for programmatic use where the frontend generates JSON data
    """
    global current_json_data

    def _blocking_query_with_json(json_data, query, top_k, generate_test_cases, process_immediately):
        """Run all blocking operations (embedding, MongoDB, LLM) in a thread."""
        global current_json_data
        current_json_data = json_data

        # Process the JSON data immediately if requested
        documents_processed = 0
        if process_immediately:
            documents = DocumentProcessor.process_json_data(json_data)

            # Clear existing documents and store new ones
            mongo_manager.clear_collection()

            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]

            vectors = embeddings.embed_documents(texts)
            mongo_manager.store_documents(texts, metadatas, vectors)
            documents_processed = len(texts)

        # Execute query
        retrieved_docs = query_processor.query_mongodb(query, top_k)

        if isinstance(retrieved_docs, str):
            raise HTTPException(status_code=404, detail=retrieved_docs)

        # Prepare context
        context = "\n\n".join([text for text, score in retrieved_docs])

        # Prepare document responses
        document_responses = [
            DocumentResponse(
                text=text,
                similarity_score=float(score),
                metadata={}
            )
            for text, score in retrieved_docs
        ]

        # Generate test cases if requested
        test_cases = []
        test_case_summaries = []

        if generate_test_cases:
            json_response_string = response_generator.generate_test_cases_json(
                context, query, json_data
            )

            try:
                # Try to parse as JSON
                test_cases = json.loads(clean_json_response(json_response_string))
                # Extract summaries for easier consumption
                test_case_summaries = extract_test_case_summaries(test_cases)

            except json.JSONDecodeError as e:
                # If parsing fails, return error structure
                test_cases = {
                    "error": "Failed to parse JSON",
                    "details": str(e),
                    "raw_response": json_response_string
                }

        return TestCaseResponse(
            test_cases=test_cases,
            test_case_summaries=test_case_summaries,
            context_documents=document_responses,
            total_test_cases=len(test_case_summaries) if test_case_summaries else 0
        )

    try:
        # Run all blocking operations in a thread pool with a 240-second timeout
        result = await asyncio.wait_for(
            asyncio.to_thread(
                _blocking_query_with_json,
                request.json_data,
                request.query,
                request.top_k,
                request.generate_test_cases,
                request.process_immediately,
            ),
            timeout=240,
        )
        return result

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="AI test case generation timed out after 240 seconds. Please try with a simpler query."
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# UPDATED MERGED ENDPOINT: Enhanced to handle both file upload and programmatic JSON
@app.post("/query")
async def merged_query_endpoint(
    file: Optional[UploadFile] = File(None),
    process_immediately: Optional[bool] = Form(True),
    query: Optional[str] = Form(None),
    top_k: Optional[int] = Form(3),
    generate_test_cases: Optional[bool] = Form(True),
    json_data: Optional[str] = Form(None)  # New parameter for direct JSON data
):
    """
    Enhanced merged endpoint that can handle:
    - JSON file upload (multipart/form-data)
    - Direct JSON data in form field (for programmatic use)
    - Query processing with existing data
    
    Usage examples:
    1. Upload file + query:
       curl -X POST "http://localhost:8005/query" \
         -F "file=@screens.json" \
         -F "query=test cases"
    
    2. Direct JSON data + query:
       curl -X POST "http://localhost:8005/query" \
         -F "json_data={\"test\": \"data\"}" \
         -F "query=test cases"
    
    3. Query only (existing data):
       curl -X POST "http://localhost:8005/query" \
         -F "query=test cases"
    """
    global current_json_data
    
    try:
        documents_processed = 0
        json_data_used = None
        
        # Step 1: Handle file upload if provided (priority over json_data field)
        if file is not None:
            if not file.filename.endswith('.json'):
                raise HTTPException(status_code=400, detail="File must be a JSON file")
            
            # Read and parse JSON file
            content = await file.read()
            json_data_used = json.loads(content)
            current_json_data = json_data_used
            
            # Save to temporary file for processing
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
                json.dump(json_data_used, temp_file)
                temp_file_path = temp_file.name
            
            if process_immediately:
                # Process the uploaded JSON
                documents = DocumentProcessor.process_json_data(json_data_used, temp_file_path)
                
                # Clear existing documents and store new ones
                mongo_manager.clear_collection()
                
                texts = [doc.page_content for doc in documents]
                metadatas = [doc.metadata for doc in documents]
                
                vectors = embeddings.embed_documents(texts)
                mongo_manager.store_documents(texts, metadatas, vectors)
                documents_processed = len(texts)
            
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
                
        # Step 2: Handle direct JSON data if no file provided
        elif json_data is not None:
            try:
                json_data_used = json.loads(json_data)
                current_json_data = json_data_used
                
                if process_immediately:
                    documents = DocumentProcessor.process_json_data(json_data_used)
                    
                    # Clear existing documents and store new ones
                    mongo_manager.clear_collection()
                    
                    texts = [doc.page_content for doc in documents]
                    metadatas = [doc.metadata for doc in documents]
                    
                    vectors = embeddings.embed_documents(texts)
                    mongo_manager.store_documents(texts, metadatas, vectors)
                    documents_processed = len(texts)
                    
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid JSON data in json_data field")
        
        # Step 3: Handle query if provided
        if query is None:
            # If no query provided, return upload status
            return {
                "status": "success",
                "message": "JSON data processed successfully",
                "documents_processed": documents_processed,
                "total_documents": mongo_manager.get_document_count(),
                "query_executed": False,
                "data_source": "file" if file else "json_data" if json_data else "existing"
            }
        
        # Step 4: Execute query (use current data or existing data)
        query_data = json_data_used if json_data_used else current_json_data
        if not query_data:
            raise HTTPException(status_code=400, detail="No JSON data available. Please provide JSON data or upload a file.")
        
        # Query the database
        retrieved_docs = query_processor.query_mongodb(query, top_k)
        
        if isinstance(retrieved_docs, str):
            raise HTTPException(status_code=404, detail=retrieved_docs)
        
        # Prepare context
        context = "\n\n".join([text for text, score in retrieved_docs])
        
        # Prepare document responses
        document_responses = [
            DocumentResponse(
                text=text,
                similarity_score=float(score),
                metadata={}
            )
            for text, score in retrieved_docs
        ]
        
        # Generate test cases if requested
        test_cases = []
        test_case_summaries = []
        
        if generate_test_cases:
            json_response_string = response_generator.generate_test_cases_json(
                context, query, query_data
            )
            
            try:
                # Try to parse as JSON
                test_cases = json.loads(clean_json_response(json_response_string))
                # Extract summaries for easier consumption
                test_case_summaries = extract_test_case_summaries(test_cases)
                
            except json.JSONDecodeError as e:
                # If parsing fails, return error structure
                test_cases = {
                    "error": "Failed to parse JSON",
                    "details": str(e),
                    "raw_response": json_response_string
                }
        
        # Prepare response
        response_data = {
            "status": "success",
            "query_executed": True,
            "file_uploaded": file is not None,
            "json_data_used": json_data is not None,
            "test_cases": test_cases,
            "test_case_summaries": test_case_summaries,
            "context_documents": document_responses,
            "total_test_cases": len(test_case_summaries) if test_case_summaries else 0,
            "total_documents": mongo_manager.get_document_count()
        }
        
        if file is not None or json_data is not None:
            response_data.update({
                "documents_processed": documents_processed,
                "data_processed": process_immediately
            })
        
        return response_data
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON file or data")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Keep the original query endpoint for backward compatibility
@app.post("/query-json", response_model=TestCaseResponse)
async def process_query_json(request: QueryRequest):
    """Original query endpoint for JSON content type (backward compatibility)"""
    global current_json_data
    
    try:
        if not current_json_data:
            raise HTTPException(status_code=400, detail="No JSON data available. Please upload JSON data first.")
        
        # Query the database
        retrieved_docs = query_processor.query_mongodb(request.query, request.top_k)
        
        if isinstance(retrieved_docs, str):
            raise HTTPException(status_code=404, detail=retrieved_docs)
        
        # Prepare context
        context = "\n\n".join([text for text, score in retrieved_docs])
        
        # Prepare document responses
        document_responses = [
            DocumentResponse(
                text=text,
                similarity_score=float(score),
                metadata={}
            )
            for text, score in retrieved_docs
        ]
        
        # Generate test cases if requested
        test_cases = []
        test_case_summaries = []
        
        if request.generate_test_cases:
            json_response_string = response_generator.generate_test_cases_json(
                context, request.query, current_json_data
            )
            
            try:
                # Try to parse as JSON
                test_cases = json.loads(clean_json_response(json_response_string))
                # Extract summaries for easier consumption
                test_case_summaries = extract_test_case_summaries(test_cases)
                
            except json.JSONDecodeError as e:
                # If parsing fails, return error structure
                test_cases = {
                    "error": "Failed to parse JSON",
                    "details": str(e),
                    "raw_response": json_response_string
                }
        
        return TestCaseResponse(
            test_cases=test_cases,
            test_case_summaries=test_case_summaries,
            context_documents=document_responses,
            total_test_cases=len(test_case_summaries) if test_case_summaries else 0
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =====================================================================
# AUTOMATION ORCHESTRATOR ENDPOINTS
# =====================================================================

from api_client import AVTApiClient
from ai_engine import AIEngine
from orchestrator import AutomationOrchestrator

# Initialize automation components
_avt_api_client = AVTApiClient()
_ai_engine = None
_orchestrator = None


def _get_orchestrator():
    """Lazy-init orchestrator to avoid startup failure if API key missing."""
    global _ai_engine, _orchestrator
    if _orchestrator is None:
        _ai_engine = AIEngine(google_api_key=Config.GOOGLE_API_KEY)
        _orchestrator = AutomationOrchestrator(_avt_api_client, _ai_engine)
    return _orchestrator


def _extract_token(authorization: str = "") -> str:
    """Extract bearer token from Authorization header."""
    import logging as _log
    _log.getLogger(__name__).info(f"_extract_token: raw auth header length={len(authorization)}, starts_with_bearer={authorization.startswith('Bearer ')}")
    if authorization.startswith("Bearer "):
        token = authorization[7:]
        _log.getLogger(__name__).info(f"_extract_token: extracted token length={len(token)}, first20={token[:20]}...")
        return token
    _log.getLogger(__name__).warning(f"_extract_token: no Bearer prefix, returning as-is, length={len(authorization)}")
    return authorization


# ── Pydantic models for automation ──────────────────────────────────

class ScanRequest(BaseModel):
    project_id: str
    url: str
    screen_name: Optional[str] = ""
    screen_description: Optional[str] = ""
    tags: Optional[List[str]] = None


class GenerateRequest(BaseModel):
    project_id: str
    screen_id: str
    screen_url: str
    screen_name: str
    elements: List[Dict[str, Any]]
    multi_page_screens: Optional[List[Dict[str, Any]]] = None


class BulkCreateRequest(BaseModel):
    project_id: str
    screen_id: str
    screen_url: str
    ai_actions: List[Dict[str, Any]]
    ai_test_cases: List[Dict[str, Any]]
    create_suite: Optional[bool] = True
    suite_name: Optional[str] = ""
    create_job: Optional[bool] = False
    job_name: Optional[str] = ""
    browser: Optional[str] = "chrome"
    cron_format: Optional[str] = "0 0 9 * * ?"


class FullPipelineRequest(BaseModel):
    project_id: str
    url: str
    screen_name: Optional[str] = ""
    screen_description: Optional[str] = ""
    create_suite: Optional[bool] = True
    create_job: Optional[bool] = True
    browser: Optional[str] = "chrome"
    multi_page_urls: Optional[List[str]] = None
    pre_req_test_case_id: Optional[str] = ""
    force_url: Optional[str] = "1"


# ── Automation endpoints ────────────────────────────────────────────

from fastapi import Header


@app.post("/api/v1/automate/scan")
async def automate_scan(request: ScanRequest, authorization: str = Header("")):
    """Scan a URL: creates screen and discovers web elements. Returns preview."""
    import logging as _log
    _logger = _log.getLogger(__name__)
    try:
        token = _extract_token(authorization)
        if not token:
            _logger.error("No auth token provided")
            return {"error": "No authorization token provided. Please login first."}
        _logger.info(f"automate_scan: project_id={request.project_id}, url={request.url}, token_len={len(token)}")
        orch = _get_orchestrator()
        result = await orch.scan_url(
            token, request.project_id, request.url,
            request.screen_name, request.screen_description,
            request.tags,
        )
        _logger.info(f"automate_scan result keys: {list(result.keys()) if isinstance(result, dict) else 'not-dict'}")
        return result
    except Exception as e:
        _logger.error(f"automate_scan exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/automate/generate")
async def automate_generate(request: GenerateRequest, authorization: str = Header("")):
    """AI generates test actions and test cases from scanned elements. Returns preview."""
    import logging as _log
    _logger = _log.getLogger(__name__)
    try:
        token = _extract_token(authorization)
        _logger.info(f"automate_generate: {len(request.elements)} elements, screen={request.screen_name}")
        if request.elements:
            _logger.info(f"automate_generate: first element keys: {list(request.elements[0].keys())}")
            _logger.info(f"automate_generate: first element: {str(request.elements[0])[:300]}")
        else:
            _logger.warning("automate_generate: NO ELEMENTS provided!")
        orch = _get_orchestrator()
        result = await orch.generate_tests(
            token, request.project_id, request.screen_id,
            request.screen_url, request.screen_name,
            request.elements, request.multi_page_screens,
        )
        _logger.info(f"automate_generate result: actions={len(result.get('ai_actions', []))}, cases={len(result.get('ai_test_cases', []))}")
        return result
    except Exception as e:
        _logger.error(f"automate_generate exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/automate/bulk-create")
async def automate_bulk_create(request: BulkCreateRequest, authorization: str = Header("")):
    """Bulk create all entities from AI-generated suggestions."""
    try:
        token = _extract_token(authorization)
        orch = _get_orchestrator()
        result = await orch.bulk_create(
            token, request.project_id, request.screen_id,
            request.screen_url, request.ai_actions, request.ai_test_cases,
            request.create_suite, request.suite_name,
            request.create_job, request.job_name,
            request.browser, request.cron_format,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/automate/full-pipeline")
async def automate_full_pipeline(request: FullPipelineRequest, authorization: str = Header("")):
    """Execute the complete URL-to-test pipeline in one shot.
    Supports multi-page flows via multi_page_urls list."""
    try:
        token = _extract_token(authorization)
        orch = _get_orchestrator()
        result = await orch.full_pipeline(
            token, request.project_id, request.url,
            request.screen_name, request.screen_description,
            request.create_suite, request.create_job,
            request.browser, request.multi_page_urls,
            request.pre_req_test_case_id, request.force_url,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/automate/debug-create-screen")
async def debug_create_screen(request: ScanRequest, authorization: str = Header("")):
    """DEBUG: Test raw create_screen API response to diagnose extract_id issues."""
    try:
        token = _extract_token(authorization)
        client = _avt_api_client
        
        # Raw create screen call
        import httpx as httpx_mod
        async with httpx_mod.AsyncClient(timeout=60.0) as http_client:
            resp = await http_client.post(
                f"{client.base_url}/projects/{request.project_id}/screens",
                headers=client._headers(token),
                json={
                    "project_id": request.project_id,
                    "screen_name": request.screen_name or "Debug Screen",
                    "screen_url": request.url,
                    "screen_description": request.screen_description or "debug",
                    "pre_req_test_case_id": "",
                    "force_url": "0",
                },
            )
            raw_text = resp.text
            parsed = client._parse_response(resp)
            extracted_screen_id = client.extract_id(parsed, "screen_id")
            extracted_generated_id = client.extract_id(parsed, "generated_id")
            
            return {
                "http_status": resp.status_code,
                "raw_text_first_500": raw_text[:500],
                "raw_type": type(resp.json()).__name__,
                "parsed": parsed,
                "parsed_type": type(parsed).__name__,
                "extracted_screen_id": extracted_screen_id,
                "extracted_generated_id": extracted_generated_id,
            }
    except Exception as e:
        import traceback
        return {"error": str(e), "traceback": traceback.format_exc()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8005)