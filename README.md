# 🟦 AmbedkarGPT – Offline RAG AI System  
### AI Intern Task – Kalpit Pvt Ltd, UK  
### Built with LangChain • ChromaDB • MiniLM • Mistral 7B (Ollama)

---

##  Overview

**AmbedkarGPT** is a fully offline **Retrieval-Augmented Generation (RAG)** system built as part of the AI Intern Assignment for **Kalpit Pvt Ltd (UK)**.  
It loads *speech.txt*, chunks it, creates embeddings, stores vectors locally, retrieves the most relevant context, and generates answers using **Mistral 7B** through **Ollama**.

The system works **100% offline** — no API keys, no internet, no paid models.

---

## Features

- Fully local **RAG Pipeline**
- Uses **sentence-transformers MiniLM-L6-v2** for embeddings  
- Uses **ChromaDB** as the vector store  
- Uses **Mistral 7B** via **Ollama** for generation  
- Clean CLI interface  
- Three answer modes:
  - **Short** (1–2 sentences)  
  - **Medium** (4–5 sentences)  
  - **Long** (2–3 paragraphs)  

---

## Architecture

**1. Load Document**  
Reads *speech.txt* from the project folder.

**2. Chunking**  
Splits text into overlapping chunks for accurate retrieval.

**3. Embedding Generation**  
Creates vector embeddings locally using HuggingFace MiniLM.

**4. Vector Store Creation**  
Stores embeddings in a persistent **ChromaDB** directory.

**5. Retrieval**  
Fetches top-k relevant chunks for every question.

**6. Generation**  
Uses locally running **Mistral 7B** (via Ollama) to generate answers.



