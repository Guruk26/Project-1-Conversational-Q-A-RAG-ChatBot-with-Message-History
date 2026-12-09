# Conversational Q&A RAG ChatBot with Message History

A Retrieval-Augmented Generation (RAG) Q&A chatbot built with **LangChain**, **Groq (`llama-3.1-8b-instant`)**, **OpenAI Embeddings**, and **ChromaDB** that scrapes web product content and answers follow-up questions using conversation history.

## Overview

This project demonstrates how to build a conversational RAG pipeline in a Jupyter Notebook ([`rag_chat.ipynb`](rag_chat.ipynb)):

1. **Document Loading** — Fetches web page content (e.g., an Amazon product page for the Samsung Galaxy S26 Ultra 5G) using `WebBaseLoader`.
2. **Text Splitting** — Splits the loaded document into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`.
3. **Vector Store & Retrieval** — Embeds chunks with `OpenAIEmbeddings` and stores them in a `Chroma` vector database for similarity retrieval.
4. **Basic RAG Chain** — Combines `create_stuff_documents_chain` and `create_retrieval_chain` with `ChatGroq` (`llama-3.1-8b-instant`) for single-turn Q&A.
5. **History-Aware Conversational RAG** — Uses `create_history_aware_retriever` and `MessagesPlaceholder("chat_history")` to reformulate follow-up questions into standalone queries and maintain multi-turn conversation context via `HumanMessage` and `AIMessage`.

## Tech Stack

- **LLM:** Groq (`ChatGroq` — `llama-3.1-8b-instant`)
- **Embeddings:** OpenAI (`OpenAIEmbeddings`)
- **Vector Database:** ChromaDB (`langchain-chroma`)
- **Framework:** LangChain (`langchain`, `langchain-core`, `langchain-community`)
- **Web Scraping:** `WebBaseLoader` + `beautifulsoup4`
- **Environment Management:** `python-dotenv`

## Project Structure

```text
.
├── rag_chat.ipynb      # Main notebook implementing the RAG & conversational history pipeline
├── requirements.txt    # Python dependencies
├── .env.example        # Template for required environment variables
├── .gitignore          # Excludes .env, virtual environments, and cache files from Git
└── README.md           # Project documentation
```

## Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Project-1-Conversational-Q-A-RAG-ChatBot-with-Message-History
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

Required variables in `.env`:

```env
GROQ_API_KEY="your-groq-api-key"
OPENAI_API_KEY="your-openai-api-key"
```

Optional variables (for LangSmith tracing and `WebBaseLoader` request identification):

```env
LANGSMITH_TRACING=false
LANGSMITH_API_KEY="your-langsmith-api-key"
LANGSMITH_PROJECT="RAG-Chatbot"
USER_AGENT="rag-chatbot/1.0"
```

> **Note:** Never commit your `.env` file to GitHub. `.gitignore` is configured to exclude `.env` automatically.

### 5. Run the notebook

Open [`rag_chat.ipynb`](rag_chat.ipynb) in JupyterLab, Jupyter Notebook, or VS Code, select your virtual environment kernel, and run the cells sequentially.

## How the Conversational History Works

```text
User Question + chat_history
        │
        ▼
create_history_aware_retriever
(Reformulates follow-up question into a standalone query)
        │
        ▼
Chroma Retriever (fetches relevant document chunks)
        │
        ▼
create_stuff_documents_chain + ChatGroq
(Generates concise answer using retrieved context + chat_history)
        │
        ▼
Append HumanMessage & AIMessage to chat_history
```

## Troubleshooting

- **401 AuthenticationError (Groq / OpenAI):** Verify that `GROQ_API_KEY` and `OPENAI_API_KEY` in `.env` are valid, active, and not expired.
- **403 Forbidden from LangSmith:** If you do not have a valid `LANGSMITH_API_KEY`, set `LANGSMITH_TRACING=false` (and `LANGCHAIN_TRACKING_V2=false`) in `.env`.
- **LangChain version compatibility:** `requirements.txt` pins `langchain==0.2.16`. The notebook also includes a fallback to `langchain_classic.chains` if run in a LangChain 1.x environment.
