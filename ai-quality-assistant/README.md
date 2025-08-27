# AI Quality Assistant: Chatbot + PDF/Imagen Scanner

## Requirements
- Python 3.10+
- Tesseract OCR installed:
  - Ubuntu/Debian: `sudo apt-get install tesseract-ocr poppler-utils`
  - macOS (brew): `brew install tesseract poppler`
  - Windows: Instalar Tesseract (UB Mannheim) y Poppler or Fitz for Windows, 
  and add your routes to the `PATH`.

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with your API key:
```
OPENAI_API_KEY=tu_api_key
```

## Run
```bash
python main.py --pdf samples/ejemplo.pdf
```

## what does this do  
- Extracts text from PDFs (digital with PyMuPDF and, if not, OCR with Tesseract).
- Validates required fields (configurable in `qa_rules.json`).
- Chatbot provides answers based on the PDF content (lightweight gpt-4o-mini model).
- If the bot can't find the answer in context, it logs a ticket in `ticket.txt`.
