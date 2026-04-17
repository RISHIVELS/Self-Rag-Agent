---
title: Rishivel'sAssistant
app_file: agent.py
sdk: gradio
sdk_version: 5.49.1
---

# Digital Twin Agent

Digital Twin Agent is a personal AI representative built with Gradio, OpenAI, LangChain, and FAISS. It answers questions about a person's background, skills, projects, and experience by retrieving relevant context from a personal knowledge base PDF and using that context to generate grounded responses.

The project is designed for portfolio or personal website use cases where visitors can ask career-related questions and receive accurate, context-aware replies. It also captures lead information and stores unanswered questions so the knowledge base can be improved over time.

## What This Project Does

- Creates a chat interface for a personal AI assistant
- Uses a PDF knowledge base as the source of truth
- Builds or loads a FAISS vector index for semantic retrieval
- Retrieves relevant context for every user query
- Generates answers with OpenAI chat models
- Records user contact details when a visitor shows interest
- Records unknown questions for later review
- Sends optional Pushover notifications for recorded events

## How It Works

The application follows a retrieval-augmented generation flow:

1. On startup, the app loads environment variables from `.env`.
2. It checks whether a FAISS index already exists in `faiss_index/`.
3. If the index is missing, it reads `me/Rishivel_Personal_KB.pdf`, splits the content into chunks, creates embeddings, and stores the index locally.
4. When a user sends a message, the app performs similarity search against the FAISS index.
5. The retrieved text is added to the system prompt as context.
6. The OpenAI chat model generates a response using the retrieved context and chat history.
7. If needed, the model can call tools to:
   - record user details
   - record unknown questions
8. The final answer is evaluated, and if the response is judged weak or off-target, the app attempts one more corrected response.

## Project Structure

```text
digital-twin-agent/
├── agent.py
├── requirements.txt
├── README.md
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
└── me/
    └── Rishivel_Personal_KB.pdf
```

## File Overview

- `agent.py`  
  Main application file. It handles environment setup, vector store initialization, retrieval, tool definitions, response generation, evaluation, and the Gradio chat UI.

- `requirements.txt`  
  Python dependencies required to run the project.

- `me/Rishivel_Personal_KB.pdf`  
  Source knowledge base used to answer user questions.

- `faiss_index/`  
  Local vector database generated from the PDF for fast semantic search.

## Tech Stack

- Python
- Gradio
- OpenAI Python SDK
- LangChain
- FAISS
- Pydantic
- python-dotenv
- Requests

## Prerequisites

- Python 3.10+
- An OpenAI API key
- Optional Pushover credentials for notifications

## Environment Variables

Create a `.env` file in the project root with the following values:

```env
OPENAI_API_KEY=your_openai_api_key
PUSHOVER_USER=your_pushover_user_key
PUSHOVER_TOKEN=your_pushover_app_token
```

`PUSHOVER_USER` and `PUSHOVER_TOKEN` are optional. If they are not provided, the app still runs, but notifications are disabled.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Project

```bash
python agent.py
```

When the application starts:

- it loads the existing FAISS index if available
- otherwise it builds a new index from the PDF
- it launches a Gradio chat interface in the browser

## Response and Data Flow

```text
User Question
   -> Retrieve relevant PDF chunks from FAISS
   -> Build prompt with retrieved context + chat history
   -> Generate response with OpenAI model
   -> Optionally call tools
   -> Evaluate response quality
   -> Return final answer in Gradio chat
```

## Use Cases

- Personal portfolio assistant
- Resume-based Q&A bot
- Career and project showcase assistant
- Lead capture assistant for freelance or job opportunities

## Notes

- The FAISS index is generated from the PDF knowledge base and should be rebuilt when the PDF content changes.
- The assistant is tuned for career, skills, experience, and project-related conversations.
- Unknown or unrelated questions can be logged for future knowledge base updates.

## Future Improvements

- Add a dedicated script for rebuilding the FAISS index
- Store captured leads in a database instead of notifications only
- Add streaming responses
- Add source citations from retrieved chunks
- Improve prompt and evaluation safeguards

## License

Add a license file if you plan to distribute or open-source this project.
