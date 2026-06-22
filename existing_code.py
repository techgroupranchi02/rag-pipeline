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

# Load environment variables
load_dotenv()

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
        "action_name": "...",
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
- Your response must start with [ and end with ] and contain only valid JSON
- Make descriptions concise but informative
"""

def main():
    """Main execution function"""
    # Initialize components with the appropriate embedding class
    if Config.USE_LOCAL_EMBEDDINGS:
        embeddings = LocalEmbeddings()
        print("Using local embeddings...")
    else:
        embeddings = GoogleEmbeddings(Config.GOOGLE_API_KEY)
        print("Using Google embeddings...")
    
    mongo_manager = MongoDBManager()
    query_processor = QueryProcessor(embeddings, mongo_manager)
    response_generator = ResponseGenerator()
    
    # Load original JSON for reference
    original_data = DocumentProcessor.load_original_json()
    
    # Check if database already has documents to avoid reprocessing
    existing_docs = mongo_manager.get_all_documents()
    
    # If documents exist but were created with a different embedding type, clear and reprocess
    if existing_docs:
        # Check if existing embeddings match current configuration
        first_doc = existing_docs[0]
        existing_embedding_type = first_doc.get("embedding_type", "unknown")
        current_embedding_type = "local" if Config.USE_LOCAL_EMBEDDINGS else "google"
        
        if existing_embedding_type != current_embedding_type:
            print(f"Existing embeddings type ({existing_embedding_type}) doesn't match current type ({current_embedding_type})")
            print("Clearing database and reprocessing documents...")
            mongo_manager.clear_collection()
            existing_docs = []
    
    if not existing_docs:
        print("Loading and processing documents...")
        documents = DocumentProcessor.load_and_process_documents()
        
        # Extract text and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Get embeddings and store in MongoDB
        print("Generating embeddings...")
        vectors = embeddings.embed_documents(texts)
        
        print("Storing documents in MongoDB...")
        mongo_manager.store_documents(texts, metadatas, vectors)
        print(f"Stored {len(texts)} documents in MongoDB")
    else:
        print(f"Using existing {len(existing_docs)} documents from database")
    
    # Query the system
    query = "suggest me more testcase of this screen with their testactions?"
    
    print(f"Processing query: {query}")
    retrieved_docs = query_processor.query_mongodb(query, top_k=3)
    
    # Check if we got valid results
    if isinstance(retrieved_docs, str):
        print(retrieved_docs)
        return
    
    # Create context from retrieved documents
    context = "\n\n".join([text for text, score in retrieved_docs])
    
    # Generate and display response in JSON format
    print("\n" + "="*80)
    print("ADDITIONAL TEST CASES WITH DESCRIPTIONS IN JSON FORMAT:")
    json_response = response_generator.generate_test_cases_json(context, query, original_data)
    
    try:
        # Try to parse the JSON to make it pretty
        parsed_json = json.loads(json_response)
        formatted_json = json.dumps(parsed_json, indent=2)
        print(formatted_json)
    except json.JSONDecodeError:
        # If it's not valid JSON, just print the raw response
        print(json_response)
    
    print("="*80)

if __name__ == "__main__":
    main()