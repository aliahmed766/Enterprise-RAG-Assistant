
# Streamlit RAG Assistant

A retrieval-augmented generation (RAG) assistant built with Streamlit and LangChain, designed to answer questions strictly based on the content of an uploaded PDF document.

## Features

- **Upload PDF**: Easily upload any PDF document.
- **RAG Implementation**: Uses LangChain to split text, create embeddings (OpenAI), and store them in a FAISS vector database.
- **Strict Context Usage**: Answering questions ONLY using the provided context, as per strict system prompts.
- **Interactive Chat**: A simple chat interface using Streamlit's chat elements.

## Prerequisites

- Python 3.8+
- OpenAI API Key

## Installation

1. Open a terminal in the project directory.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit application:

```bash
streamlit run app.py
```

2. Enter your OpenAI API Key in the sidebar.
3. Upload a PDF document.
4. Once processed, start asking questions in the chat interface.

## System Prompt

The assistant uses the following strict system prompt:

> You are a Retrieval-Augmented Generation (RAG) assistant inside a Streamlit application.
> Your purpose is to answer questions using ONLY the provided PDF document context.
> ...
> If the answer is not found in the context, say: "I could not find the answer in the uploaded PDF."

## Note

This application uses an in-memory FAISS vector store. The index is cleared when the application restarts or the page is refreshed.
