
# Intelligent PDF Assistant - RAG System

## Project Description

Intelligent PDF Assistant is a Retrieval-Augmented Generation
(RAG) system that allows users to ask questions about PDF
documents and receive answers based on the document content.

The system retrieves relevant passages using semantic search
and generates grounded answers with source references.

## Technologies

- Python
- PyMuPDF
- Sentence Transformers
- FAISS
- Hugging Face Transformers
- PyTorch

## Architecture

PDF Documents
      |
Text Extraction
      |
Text Cleaning
      |
Chunking
      |
Embeddings
      |
FAISS Vector Index
      |
Question Retrieval
      |
Context Construction
      |
Language Model
      |
Answer + Sources

## Project Structure

RAG_Project/
- data/documents/
- build_index.py
- ask.py
- evaluate.py
- evaluation.json
- requirements.txt
- README.md

## Installation

Create a virtual environment:

python -m venv .venv

Activate it on Windows:

.venv\Scripts\activate

Install PyTorch CPU:

pip install torch --index-url https://download.pytorch.org/whl/cpu

Install the requirements:

pip install -r requirements.txt

## Usage

1. Put PDF files inside data/documents/.
2. Run:

python build_index.py

3. Ask questions:

python ask.py

4. Evaluate retrieval:

python evaluate.py

## Evaluation

The project uses:

- Precision@k
- Recall@k
- Mean Reciprocal Rank (MRR)

## Limitations

- Scanned PDFs may require OCR.
- Retrieval quality depends on document extraction
  and chunking.
- The local language model has limited capacity.
- Generated answers must be checked against their sources.

## Academic Project

Course: Generative Artificial Intelligence

Project: Retrieval-Augmented Generation (RAG)

Student: YOUR NAME

University: Université Dr Moulay Tahar - Saïda
