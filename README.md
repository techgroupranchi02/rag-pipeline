# 🔍 AVT RAG Pipeline & Intelligent Test Generation Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-blueviolet.svg)](https://www.langchain.com/)
[![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4.svg)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](Dockerfile)

The **AVT RAG Pipeline** is an intelligent test generation engine and orchestration microservice. It analyzes DOM web elements discovered during page scans, aligns actions with standardized database schemas using Google Gemini LLMs, synthesizes positive, negative, and validation test cases, and automatically creates complete test suites and automation jobs. It also features a conversational WhatsApp AI assistant with Google Sheets synchronization.

---

## 🚀 Key Features

- 🎯 **Schema-Compliant Action Synthesis**: Maps scanned DOM components directly into strict database action groups (`Button`, `Input`, `Validation`, `Navigation`, `Sync`, etc.) avoiding hallucinated action names.
- 🧪 **Multi-Facet Test Generation**: Generates comprehensive test coverage including functional click/type actions, UI presence/text assertions, and negative edge cases.
- 🔑 **Credential Placeholder Injection**: Intelligently identifies authentication input fields and tags them with `{{ASK_USER:valid_email}}` and `{{ASK_USER:valid_password}}` placeholders.
- ⚙️ **End-to-End Test Orchestrator**: Supports multi-page workflows, prerequisite test case chains (e.g. login before dashboard), and automated suite/job creation.
- 💬 **WhatsApp AI Bot Integration**: Includes an integrated WhatsApp assistant using Google Gemini and Google Sheets for real-time inventory and customer interaction.

---

## 🏗️ Automation Workflow

```mermaid
graph TD
    A["Web Application URL"] -->|Web Element Tracker Scan| B["Discovered DOM Elements"]
    B --> C["AI Engine (ai_engine.py)"]
    C -->|Gemini LLM Prompting| D["Schema-Valid Test Actions"]
    D -->|Test Case Synthesis| E["Generated Test Cases"]
    E --> F["Bulk Create in AVT Backend"]
    F --> G["Test Suite Created"]
    G --> H["Automation Job Scheduled"]
```

---

## 📂 Project Structure

```
rag-pipeline/
├── ai_engine.py           # Gemini-based action & test case generator
├── api_client.py          # HTTP client communicating with AVT Laravel API & RabbitMQ
├── orchestrator.py        # High-level pipeline coordinator for multi-step flows
├── rag_pipeline.py        # FastAPI service exposing automation REST endpoints
├── whatsapp_chatbot.py    # Flask-based WhatsApp chatbot with Google Sheets memory
├── Dockerfile             # Container configuration
└── requirements.txt       # Dependencies (langchain, google-generativeai, fastapi, torch)
```

---

## ⚙️ Installation & Setup

### 1. Install Dependencies
```bash
git clone https://github.com/techgroupranchi02/rag-pipeline.git
cd rag-pipeline

python -m venv venv
source venv/bin/activate  # Or .\venv\Scripts\activate on Windows

pip install -r requirements.txt
```

### 2. Environment Configuration
Create a `.env` file:
```env
GOOGLE_API_KEY=your_google_gemini_api_key
AVT_API_BASE_URL=http://localhost:4002/api/v1
JOBRUNNER_API_BASE_URL=http://localhost:4003/api/v1
PORT=8005
```

### 3. Start the Server
```bash
# Start FastAPI Automation Pipeline
uvicorn rag_pipeline:app --host 0.0.0.0 --port 8005 --reload

# (Optional) Start WhatsApp Bot
python whatsapp_chatbot.py
```

---

## 📡 REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/automate/scan` | Scans a screen URL and discovers web elements |
| `POST` | `/api/v1/automate/generate` | Generates AI test actions and test cases from elements |
| `POST` | `/api/v1/automate/bulk-create` | Commits generated actions, cases, suites, and jobs to DB |
| `POST` | `/api/v1/automate/full-pipeline` | Executes scan, generation, and creation in a single step |
| `POST` | `/api/v1/automate/debug-create-screen` | Diagnostics endpoint for screen registration validation |

---

## 📜 License
This project is licensed under the MIT License.
