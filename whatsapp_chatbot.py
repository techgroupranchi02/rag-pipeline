import os
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime
import json
import google.generativeai as genai
import gspread
from google.oauth2.service_account import Credentials
from flask import Flask, request, jsonify
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('whatsapp_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SimpleMemory:
    """Simple memory storage for conversation context"""
    def __init__(self):
        self.conversations = {}
        logger.info("SimpleMemory initialized")
    
    def store(self, user_id: str, key: str, value: Any):
        try:
            if user_id not in self.conversations:
                self.conversations[user_id] = {}
            self.conversations[user_id][key] = value
            logger.debug(f"Stored data for user {user_id}, key: {key}")
        except Exception as e:
            logger.error(f"Error storing data for user {user_id}: {e}")
    
    def retrieve(self, user_id: str, key: str) -> Any:
        try:
            value = self.conversations.get(user_id, {}).get(key)
            logger.debug(f"Retrieved data for user {user_id}, key: {key}")
            return value
        except Exception as e:
            logger.error(f"Error retrieving data for user {user_id}: {e}")
            return None
    
    def get_conversation_history(self, user_id: str) -> List[Dict]:
        return self.retrieve(user_id, 'history') or []

class GoogleGeminiChatModel:
    """Real Google Gemini Chat Model Integration"""
    
    def __init__(self, api_key: str):
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-pro')
            self.safety_settings = [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
            ]
            logger.info("Google Gemini Chat Model initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini model: {e}")
            raise
    
    def generate_response(self, prompt: str, context: Dict = None) -> str:
        try:
            # Enhance prompt with context
            enhanced_prompt = self._build_enhanced_prompt(prompt, context)
            
            response = self.model.generate_content(
                enhanced_prompt,
                safety_settings=self.safety_settings
            )
            
            if response.text:
                logger.info("Successfully generated response from Gemini")
                return response.text
            else:
                logger.warning("Empty response from Gemini")
                return "I apologize, but I couldn't generate a response. Please try again."
                
        except Exception as e:
            logger.error(f"Error generating response from Gemini: {e}")
            return "I'm experiencing technical difficulties. Please try again later."
    
    def _build_enhanced_prompt(self, prompt: str, context: Dict = None) -> str:
        base_prompt = """
        You are a helpful customer service assistant for a business that uses WhatsApp for customer interactions.
        Your role is to assist customers with inventory checks, order placements, and general questions.
        
        Current Context:
        - You can access inventory data
        - You can help with order placements
        - You have access to FAQ information
        
        Please be concise, helpful, and professional in your responses.
        
        User Message: {prompt}
        """
        
        if context:
            context_str = json.dumps(context, indent=2)
            base_prompt += f"\n\nAdditional Context:\n{context_str}"
        
        return base_prompt.format(prompt=prompt)

class SheetManager:
    """Real Google Sheets integration using gspread"""
    
    def __init__(self, credentials_file: str, sheet_url: str):
        try:
            # Authenticate with Google Sheets
            scope = [
                "https://spreadsheets.google.com/feeds",
                "https://www.googleapis.com/auth/drive"
            ]
            creds = Credentials.from_service_account_file(credentials_file, scopes=scope)
            self.client = gspread.authorize(creds)
            self.sheet = self.client.open_by_url(sheet_url)
            logger.info("Google Sheets integration initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Google Sheets: {e}")
            raise
    
    def read_sheet(self, sheet_name: str) -> pd.DataFrame:
        """Read data from Google Sheet"""
        try:
            worksheet = self.sheet.worksheet(sheet_name)
            data = worksheet.get_all_records()
            df = pd.DataFrame(data)
            logger.info(f"Successfully read {len(df)} records from {sheet_name}")
            return df
        except Exception as e:
            logger.error(f"Error reading sheet {sheet_name}: {e}")
            return pd.DataFrame()
    
    def append_to_sheet(self, sheet_name: str, data: Dict) -> bool:
        """Append data to Google Sheet"""
        try:
            worksheet = self.sheet.worksheet(sheet_name)
            
            # Get headers to maintain order
            headers = worksheet.row_values(1)
            
            # Prepare row data in correct order
            row_data = []
            for header in headers:
                row_data.append(data.get(header, ""))
            
            worksheet.append_row(row_data)
            logger.info(f"Successfully appended data to {sheet_name}")
            return True
        except Exception as e:
            logger.error(f"Error appending to sheet {sheet_name}: {e}")
            return False

class GatInventory:
    """Inventory management system with real Sheets integration"""
    
    def __init__(self, sheet_manager: SheetManager):
        self.sheet_manager = sheet_manager
        logger.info("GatInventory initialized")
    
    def read_inventory(self) -> pd.DataFrame:
        """Read inventory from sheet"""
        return self.sheet_manager.read_sheet("inventory")
    
    def check_stock(self, product_id: str = None) -> str:
        """Check stock levels"""
        try:
            inventory_df = self.read_inventory()
            
            if inventory_df.empty:
                return "Sorry, I couldn't access the inventory data at the moment."
            
            if product_id:
                # Case-insensitive search
                product = inventory_df[
                    inventory_df['product_id'].astype(str).str.upper() == product_id.upper()
                ]
                if not product.empty:
                    product_info = product.iloc[0]
                    return (
                        f"📦 Product: {product_info.get('product_name', 'N/A')}\n"
                        f"🆔 ID: {product_info.get('product_id', 'N/A')}\n"
                        f"📊 Stock: {product_info.get('stock', 0)} units\n"
                        f"💰 Price: ${product_info.get('price', 0):.2f}"
                    )
                else:
                    return f"❌ Product {product_id} not found in inventory."
            
            # Return summary if no specific product requested
            summary = "📦 Current Inventory Summary:\n"
            for _, row in inventory_df.iterrows():
                summary += f"• {row.get('product_name', 'N/A')}: {row.get('stock', 0)} in stock\n"
            
            return summary
        except Exception as e:
            logger.error(f"Error checking stock: {e}")
            return "Sorry, I encountered an error while checking inventory."

class FAQSystem:
    """FAQ management system with real Sheets integration"""
    
    def __init__(self, sheet_manager: SheetManager):
        self.sheet_manager = sheet_manager
        logger.info("FAQSystem initialized")
    
    def read_faq(self) -> pd.DataFrame:
        """Read FAQ from sheet"""
        return self.sheet_manager.read_sheet("faq")
    
    def get_answer(self, question: str) -> str:
        """Get answer for a question using semantic matching"""
        try:
            faq_df = self.read_faq()
            
            if faq_df.empty:
                return "Sorry, I couldn't access the FAQ data at the moment."
            
            question_lower = question.lower()
            
            # Simple keyword matching with scoring
            best_match = None
            best_score = 0
            
            for _, row in faq_df.iterrows():
                faq_question = row.get('question', '').lower()
                faq_answer = row.get('answer', '')
                
                # Calculate simple match score
                score = self._calculate_match_score(question_lower, faq_question)
                
                if score > best_score and score > 0.3:  # Threshold for matching
                    best_score = score
                    best_match = (faq_question, faq_answer)
            
            if best_match:
                return f"❓ Q: {best_match[0].capitalize()}\n💡 A: {best_match[1]}"
            else:
                return "🤔 I couldn't find a specific answer for your question. Please contact customer support for more assistance."
        except Exception as e:
            logger.error(f"Error getting FAQ answer: {e}")
            return "Sorry, I encountered an error while searching FAQs."
    
    def _calculate_match_score(self, user_question: str, faq_question: str) -> float:
        """Calculate match score between user question and FAQ question"""
        user_words = set(user_question.split())
        faq_words = set(faq_question.split())
        
        if not user_words or not faq_words:
            return 0.0
        
        intersection = user_words.intersection(faq_words)
        return len(intersection) / len(user_words)

class OrderSystem:
    """Order management system with real Sheets integration"""
    
    def __init__(self, sheet_manager: SheetManager):
        self.sheet_manager = sheet_manager
        logger.info("OrderSystem initialized")
    
    def append_order(self, order_data: Dict) -> bool:
        """Append new order to sheet"""
        return self.sheet_manager.append_to_sheet("orders", order_data)
    
    def create_order(self, user_id: str, product_id: str, quantity: int) -> str:
        """Create a new order"""
        try:
            # Validate quantity
            if quantity <= 0:
                return "❌ Please specify a valid quantity (minimum 1)."
            
            order_data = {
                'order_id': f"ORD{datetime.now().strftime('%Y%m%d%H%M%S')}",
                'customer_id': user_id,
                'product_id': product_id.upper(),
                'quantity': quantity,
                'status': 'pending',
                'timestamp': datetime.now().isoformat(),
                'customer_phone': user_id
            }
            
            success = self.append_order(order_data)
            if success:
                logger.info(f"Order created successfully: {order_data['order_id']}")
                return (
                    f"✅ Order created successfully!\n"
                    f"📦 Order ID: {order_data['order_id']}\n"
                    f"🆔 Product: {product_id.upper()}\n"
                    f"📊 Quantity: {quantity}\n"
                    f"📝 Status: Pending"
                )
            else:
                return "❌ Sorry, there was an error creating your order. Please try again."
        except Exception as e:
            logger.error(f"Error creating order: {e}")
            return "❌ Sorry, I encountered an error while creating your order."

class AIAgent:
    """Main AI Agent that coordinates all components"""
    
    def __init__(self):
        try:
            # Initialize components with real APIs
            self.sheet_manager = SheetManager(
                credentials_file=os.getenv('GOOGLE_SHEETS_CREDENTIALS_FILE'),
                sheet_url=os.getenv('SHEET_URL')
            )
            self.memory = SimpleMemory()
            self.gemini = GoogleGeminiChatModel(api_key=os.getenv('GOOGLE_API_KEY'))
            self.inventory = GatInventory(self.sheet_manager)
            self.faq = FAQSystem(self.sheet_manager)
            self.orders = OrderSystem(self.sheet_manager)
            logger.info("AIAgent initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize AIAgent: {e}")
            raise
    
    def process_message(self, user_id: str, message: str) -> str:
        """Process incoming WhatsApp message"""
        try:
            logger.info(f"Processing message from {user_id}: {message}")
            
            # Store conversation in memory
            conversation_history = self.memory.retrieve(user_id, 'history') or []
            conversation_history.append({
                'timestamp': datetime.now().isoformat(),
                'user_message': message,
                'bot_response': None
            })
            # Keep only last 10 messages to prevent memory bloat
            conversation_history = conversation_history[-10:]
            self.memory.store(user_id, 'history', conversation_history)
            
            # Determine intent and route accordingly
            response = self._route_message(user_id, message, conversation_history)
            
            # Update conversation history with bot response
            conversation_history[-1]['bot_response'] = response
            self.memory.store(user_id, 'history', conversation_history)
            
            return response
        except Exception as e:
            logger.error(f"Error processing message from {user_id}: {e}")
            return "❌ Sorry, I encountered an error processing your message. Please try again."
    
    def _route_message(self, user_id: str, message: str, history: List[Dict]) -> str:
        """Route message to appropriate handler"""
        message_lower = message.lower()
        
        # Inventory queries
        if any(keyword in message_lower for keyword in ['inventory', 'stock', 'product', 'available', 'items']):
            return self._handle_inventory_query(message)
        
        # Order queries
        elif any(keyword in message_lower for keyword in ['order', 'buy', 'purchase', 'place order']):
            return self._handle_order_query(user_id, message)
        
        # FAQ queries
        elif any(keyword in message_lower for keyword in ['faq', 'help', 'question', 'what', 'how', 'when', 'where']):
            return self._handle_faq_query(message)
        
        # General conversation - use Gemini
        else:
            context = {
                'user_id': user_id,
                'conversation_history': history[-5:],
                'current_time': datetime.now().isoformat(),
                'available_services': ['inventory check', 'order placement', 'FAQ']
            }
            return self.gemini.generate_response(message, context)
    
    def _handle_inventory_query(self, message: str) -> str:
        """Handle inventory-related queries"""
        # Extract product ID if mentioned
        product_id = None
        words = message.upper().split()
        for word in words:
            if word.startswith('P') and len(word) == 4 and word[1:].isdigit():
                product_id = word
                break
        
        return self.inventory.check_stock(product_id)
    
    def _handle_order_query(self, user_id: str, message: str) -> str:
        """Handle order-related queries"""
        # Extract product ID and quantity
        words = message.upper().split()
        product_id = None
        quantity = 1  # Default quantity
        
        for word in words:
            if word.startswith('P') and len(word) == 4 and word[1:].isdigit():
                product_id = word
                # Look for quantity in next words
                idx = words.index(word)
                if idx + 1 < len(words) and words[idx + 1].isdigit():
                    quantity = int(words[idx + 1])
                break
        
        if product_id:
            return self.orders.create_order(user_id, product_id, quantity)
        else:
            return (
                "🛒 To place an order, please specify the product ID.\n"
                "Example: 'Order P001' or 'Buy 2 P002'\n\n"
                "Use 'inventory' to see available products."
            )
    
    def _handle_faq_query(self, message: str) -> str:
        """Handle FAQ queries"""
        return self.faq.get_answer(message)

class WhatsAppBot:
    """Main WhatsApp Bot class with Flask webhook integration"""
    
    def __init__(self):
        try:
            self.ai_agent = AIAgent()
            self.verify_token = os.getenv('WHATSAPP_VERIFY_TOKEN')
            self.access_token = os.getenv('WHATSAPP_ACCESS_TOKEN')
            logger.info("WhatsApp Bot initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize WhatsApp Bot: {e}")
            raise
    
    def handle_webhook(self, request):
        """Handle incoming WhatsApp webhook"""
        try:
            if request.method == 'GET':
                return self._verify_webhook(request)
            elif request.method == 'POST':
                return self._process_message(request)
            else:
                return jsonify({'status': 'error', 'message': 'Method not allowed'}), 405
        except Exception as e:
            logger.error(f"Webhook handling error: {e}")
            return jsonify({'status': 'error', 'message': 'Internal server error'}), 500
    
    def _verify_webhook(self, request):
        """Verify WhatsApp webhook"""
        mode = request.args.get('hub.mode')
        token = request.args.get('hub.verify_token')
        challenge = request.args.get('hub.challenge')
        
        if mode and token:
            if mode == 'subscribe' and token == self.verify_token:
                logger.info("Webhook verified successfully")
                return challenge, 200
            else:
                logger.warning("Webhook verification failed")
                return jsonify({'status': 'error', 'message': 'Verification failed'}), 403
        else:
            return jsonify({'status': 'error', 'message': 'Missing parameters'}), 400
    
    def _process_message(self, request):
        """Process incoming WhatsApp message"""
        try:
            data = request.get_json()
            logger.info(f"Received webhook data: {json.dumps(data)}")
            
            if data.get('object') == 'whatsapp_business_account':
                for entry in data.get('entry', []):
                    for change in entry.get('changes', []):
                        if change.get('field') == 'messages':
                            message_data = change.get('value', {})
                            self._handle_message_event(message_data)
            
            return jsonify({'status': 'success'}), 200
        except Exception as e:
            logger.error(f"Error processing webhook: {e}")
            return jsonify({'status': 'error', 'message': 'Processing failed'}), 500
    
    def _handle_message_event(self, message_data: Dict):
        """Handle individual message event"""
        try:
            messages = message_data.get('messages', [])
            for message in messages:
                if message.get('type') == 'text':
                    user_id = message.get('from')
                    message_text = message.get('text', {}).get('body')
                    
                    if user_id and message_text:
                        # Process message through AI agent
                        response = self.ai_agent.process_message(user_id, message_text)
                        
                        # Send response back to WhatsApp
                        self._send_whatsapp_message(user_id, response)
        except Exception as e:
            logger.error(f"Error handling message event: {e}")
    
    def _send_whatsapp_message(self, user_id: str, message: str):
        """Send message back via WhatsApp API"""
        try:
            # This is a simplified version - in production, you'd use the WhatsApp Business API
            # For now, we'll just log the response
            logger.info(f"Would send to {user_id}: {message}")
            
            # Example of actual API call (commented out for safety):
        
            import requests
            
            url = f"https://graph.facebook.com/v17.0/{os.getenv('WHATSAPP_PHONE_NUMBER_ID')}/messages"
            headers = {
                'Authorization': f'Bearer {self.access_token}',
                'Content-Type': 'application/json'
            }
            data = {
                'messaging_product': 'whatsapp',
                'to': user_id,
                'text': {'body': message}
            }
            
            response = requests.post(url, headers=headers, json=data)
            response.raise_for_status()
            
            
        except Exception as e:
            logger.error(f"Error sending WhatsApp message: {e}")

# Flask Application
app = Flask(__name__)
bot = WhatsAppBot()

@app.route('/webhook', methods=['GET', 'POST'])
def webhook():
    return bot.handle_webhook(request)

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    logger.info("Starting WhatsApp Bot Flask application")
    app.run(host='0.0.0.0', port=5000, debug=False)