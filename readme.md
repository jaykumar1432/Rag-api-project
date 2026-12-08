# PDF-Based Conversational RAG API

## 1. Project Overview

This project is a backend application built using **FastAPI**. It allows users to upload PDF documents, extract text, create chunks, generate embeddings, and store them in a vector database.

Users can then ask questions about the uploaded documents through a conversational RAG system.

The application also supports multi-turn chat memory and interview booking through a conversational API.

## 2. Main Features

- Upload PDF documents.
- Extract text from PDF files.
- Support two chunking strategies:
  - Fixed Chunking
  - Recursive Chunking
- Generate text embeddings.
- Store embeddings in Qdrant Cloud.
- Store document metadata in MySQL.
- Retrieve relevant document chunks.
- Generate answers using an LLM.
- Maintain multi-turn conversation memory using Redis.
- Collect interview details through chat.
- Save confirmed interview bookings in MySQL.

## 3. Technologies and Tools Used

| Technology / Library | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| FastAPI | Build REST APIs |
| Uvicorn | Run the FastAPI application |
| PyMuPDF | Extract text from PDF files |
| LangChain | Text processing and LLM integration |
| LangChain Text Splitters | Fixed and recursive chunking |
| Sentence Transformers | Generate text embeddings |
| all-MiniLM-L6-v2 | Embedding model (384 dimensions) |
| Qdrant Cloud | Store and search vectors |
| MySQL | Store document metadata and bookings |
| SQLAlchemy | Connect Python with MySQL |
| Redis | Store conversation history and booking state |
| Groq API | Generate conversational responses |
| Pydantic | Validate API request data |
| python-dotenv | Load environment variables |
| Swagger UI | Test REST API endpoints |

## 4. Project Requirements

Install the following tools:

- Python 3.12
- Ubuntu Linux
- MySQL Server
- Redis Server
- Qdrant Cloud account
- Groq API key

## 5. Ubuntu Setup Instructions

### Step 1: Update Ubuntu

```bash
sudo apt update
sudo apt upgrade -y
```

### Step 2: Install Python and Required Packages

```bash
sudo apt install python3 python3-pip python3-venv -y
```

Check Python:

```bash
python3 --version
```

### Step 3: Create the Project Folder

```bash
mkdir "Palm Mind AI"
cd "Palm Mind AI"
```

### Step 4: Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### Step 5: Install Project Libraries

Create a `requirements.txt` file containing:

```text
fastapi
uvicorn[standard]
python-multipart
python-dotenv
pydantic[email]
langchain
langchain-community
langchain-core
langchain-text-splitters
langchain-groq
sentence-transformers
pymupdf
qdrant-client==1.20.0
sqlalchemy
pymysql
redis
```

Install the libraries:

```bash
pip install -r requirements.txt
```

### Step 6: Install and Start Redis

Install Redis:

```bash
sudo apt install redis-server -y
```

Start Redis:

```bash
sudo service redis-server start
```

Check Redis:

```bash
redis-cli ping
```

Expected output:

```text
PONG
```

### Step 7: Install and Start MySQL

Install MySQL:

```bash
sudo apt install mysql-server -y
```

Start MySQL:

```bash
sudo service mysql start
```

Open MySQL:

```bash
sudo mysql
```

Create the project database:

```sql
CREATE DATABASE rag_db;
```

Exit MySQL:

```sql
EXIT;
```

Configure a MySQL user and password with the required database permissions. Use those credentials in the `.env` file.

### Step 8: Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b

QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key

DATABASE_URL=mysql+pymysql://root:your_password@localhost:3306/rag_db

REDIS_URL=redis://localhost:6379/0

COLLECTION_NAME=documents

MAX_UPLOAD_SIZE_MB=10
```

Replace the example values with your actual credentials.

**Important:** Never upload your `.env` file or API keys to GitHub.

## 6. Run the Application

Make sure your virtual environment is activated.

Run:

```bash
python -m uvicorn main:app --reload
```

The application should run at:

```text
http://127.0.0.1:8000
```

Open Swagger UI to test the APIs:

```text
http://127.0.0.1:8000/docs
```

## 7. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Check application |
| GET | `/qdrant/health` | Check Qdrant connection |
| GET | `/database/health` | Check MySQL connection |
| GET | `/redis/health` | Check Redis connection |
| POST | `/setup-qdrant-collection` | Create Qdrant collection |
| POST | `/documents/upload` | Upload and process PDF |
| POST | `/chat` | Ask questions about documents |
| POST | `/interview/booking/chat` | Book an interview through chat |
| GET | `/interview/bookings/{session_id}` | Retrieve booking details |

## 8. API Testing: Step by Step

You can test all endpoints using Swagger UI.

Open:

```text
http://127.0.0.1:8000/docs
```

### Test 1: Check Application

**Method:** GET

**Endpoint:** `/`

Click `Try it out` and then `Execute`.

Expected result: HTTP 200 OK.

### Test 2: Check Qdrant Connection

**Method:** GET

**Endpoint:** `/qdrant/health`

Expected result: The API should report the Qdrant connection status.

### Test 3: Check MySQL Connection

**Method:** GET

**Endpoint:** `/database/health`

Expected result: The API should report the database connection status.

### Test 4: Check Redis Connection

**Method:** GET

**Endpoint:** `/redis/health`

Expected result: The API should report the Redis connection status.

### Test 5: Create Qdrant Collection

**Method:** POST

**Endpoint:** `/setup-qdrant-collection`

Click `Try it out` and `Execute`.

Expected result: The `documents` collection should be available in Qdrant.

### Test 6: Upload a PDF Document

**Method:** POST

**Endpoint:** `/documents/upload`

Steps:

1. Click `Try it out`.
2. Select your PDF file.
3. Select the chunking strategy.
4. Choose either `fixed` or `recursive`.
5. Click `Execute`.

Expected result:

- PDF text extracted successfully.
- Text divided into chunks.
- Embeddings generated.
- Vectors stored in Qdrant.
- Document metadata stored in MySQL.

Example response:

```json
{
  "message": "Document uploaded and stored successfully",
  "filename": "Resume.pdf",
  "file_type": "pdf",
  "chunking_strategy": "recursive",
  "total_characters": 10503,
  "total_chunks": 12,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "vector_dimension": 384,
  "qdrant_collection": "documents",
  "qdrant_vectors_stored": 12,
  "mysql_metadata": "Stored successfully"
}
```

The numbers above are an example from a successful PDF upload.

### Test 7: Ask Questions About the PDF

**Method:** POST

**Endpoint:** `/chat`

Request body:

```json
{
  "session_id": "jay-chat-001",
  "question": "What programming languages and technical skills are mentioned in my resume?"
}
```

Expected result:

The API retrieves relevant document chunks and generates an answer using the Groq LLM.

### Test 8: Test Multi-Turn Chat Memory

Use the same session ID.

**Method:** POST

**Endpoint:** `/chat`

Request body:

```json
{
  "session_id": "jay-chat-001",
  "question": "What was my previous question?"
}
```

Expected result:

The application should remember the previous question using Redis conversation memory.

**Important:** Use the same `session_id` for messages in the same conversation.

### Test 9: Start Interview Booking

**Method:** POST

**Endpoint:** `/interview/booking/chat`

Request body:

```json
{
  "session_id": "booking-test-001",
  "message": "I want to book an interview."
}
```

Expected result:

The API should ask for the candidate's full name.

### Test 10: Provide Candidate Name

Use the same session ID.

```json
{
  "session_id": "booking-test-001",
  "message": "Jay Kumar Mahato"
}
```

Expected result: The API asks for the email address.

### Test 11: Provide Email Address

```json
{
  "session_id": "booking-test-001",
  "message": "jay.kumar@example.com"
}
```

Expected result: The API asks for the interview date.

### Test 12: Provide Interview Date

```json
{
  "session_id": "booking-test-001",
  "message": "2026-12-20"
}
```

Expected result: The API asks for the interview time.

Use a future date.

### Test 13: Provide Interview Time

```json
{
  "session_id": "booking-test-001",
  "message": "2:30 PM"
}
```

Expected result: The API displays the collected interview details for confirmation.

### Test 14: Confirm Interview Booking

```json
{
  "session_id": "booking-test-001",
  "message": "YES"
}
```

Expected result:

- Booking confirmed.
- Booking details saved in MySQL.
- Booking ID returned in the response.

### Test 15: Retrieve Interview Booking

**Method:** GET

**Endpoint:**

```text
/interview/bookings/booking-test-001
```

Expected result:

The API should return the saved interview booking details.

## 9. Database Usage

### Qdrant Cloud

Stores document embeddings and associated chunk information.

### MySQL

Stores:

- Document metadata.
- Interview candidate name.
- Email address.
- Interview date and time.
- Booking status.

### Redis

Stores:

- Conversation history.
- Temporary interview booking state.

The interview booking state expires after 24 hours.

## 10. Important Notes

- The project currently supports PDF document uploads.
- The embedding model produces 384-dimensional vectors.
- The RAG retrieval and response generation are implemented manually; the `RetrievalQAChain` is not used.
- Redis maintains conversation state between messages.
- Interview booking information is saved only after confirmation.
- The application does not currently check real calendar availability or send email invitations.
- The booking retrieval endpoint should have authentication and authorization before production use.
- Swagger UI is used for API testing; a separate frontend is not included.

## 11. Project Structure

```text
Palm Mind AI/
│
├── main.py
├── requirements.txt
├── readme.md
├── .env
├
│
├── output_images/
│   └── (Generated images)
│
├── .vscode/
│   └── (VS Code settings)
│
├── __pycache__/
│   └── (Python cache files)
│
└── venv/
    └── (Python virtual environment)
```

**Note:** Add any additional Python modules or folders that exist in your actual project.

## 12. Conclusion

This project demonstrates how to build a document-based conversational RAG application using FastAPI.

It combines PDF text extraction, text chunking, embeddings, vector search, LLM-based responses, Redis conversation memory, and MySQL interview booking storage.

The APIs can be tested independently through Swagger UI.