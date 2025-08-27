import os, pytesseract
import json
import argparse
import fitz  # type: ignore
from dataclasses import dataclass
from typing import List, Tuple
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI

import pytesseract
from pdf2image import convert_from_path
from PyPDF2 import PdfReader

TICKET_FILE = "ticket.txt"

# ---------- Text extraction ----------

def extract_text_from_digital_pdf(pdf_path: str) -> str:
    """Intenta extraer texto 'digital' (no escaneado) con PyPDF2."""
    try:
        reader = PdfReader(pdf_path)
        pages_txt = []
        for page in reader.pages:
            pages_txt.append(page.extract_text() or "")
        return "\n".join(pages_txt).strip()
    except Exception:
        return ""

def extract_text_via_ocr(pdf_path: str, dpi: int = 300, lang: str = "eng") -> str:
    text_chunks = []
    zoom = dpi / 72.0  # 72 dpi base
    mat = fitz.Matrix(zoom, zoom)
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=mat)
            mode = "RGB" if pix.alpha == 0 else "RGBA"
            img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
            text_chunks.append(pytesseract.image_to_string(img, lang=lang))
    return "\n".join(text_chunks).strip()


def extract_text(pdf_path: str) -> Tuple[str, str]:
    """Devuelve (texto, método_usado). Primero intenta digital; si vacío, usa OCR."""
    txt = extract_text_from_digital_pdf(pdf_path)
    if len((txt or "").strip()) > 50:
        return txt, "digital"
    txt_ocr = extract_text_via_ocr(pdf_path)
    return txt_ocr, "ocr"

# ---------- QA validation ----------

@dataclass
class QAResult:
    missing_fields: List[str]
    passed: bool

def load_rules(path: str = "qa_rules.json") -> dict:
    if not os.path.exists(path):
        return {"required_fields": ["Serial Number", "Date", "Reference"]}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def check_quality(text: str, required_fields: List[str]) -> QAResult:
    text_norm = text or ""
    # Búsqueda insensible a mayúsculas y variantes simples
    low = text_norm.lower()
    variants = {
        "serial number": ["serial number", "serial no.", "s/n"],
        "date": ["date", "fecha"],
        "reference": ["reference", "ref."]
    }

    missing = []
    for field in required_fields:
        key = field.lower()
        # usa variantes si existen, si no busca el field literal (insensitive)
        candidates = variants.get(key, [key])
        if not any(cand in low for cand in candidates):
            missing.append(field)
    return QAResult(missing_fields=missing, passed=(len(missing) == 0))

# ---------- Chatbot (OpenAI) ----------

def init_openai_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Falta OPENAI_API_KEY en el entorno o en .env")
    return OpenAI(api_key=api_key)

def ask_bot(client: OpenAI, question: str, context: str) -> str:
    """
    Chat básico con modelo liviano (gpt-4o-mini). Pasa el texto del PDF como contexto.
    """
    system = (
        "Eres un asistente técnico conciso. "
        "Si no encuentras la respuesta exactamente en el contexto proporcionado, "
        "responde SOLAMENTE con 'NO ENCONTRADO EN CONTEXTO'."
    )
    user = f"Contexto (extracto del documento):\n{context[:8000]}\n\nPregunta: {question}"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        temperature=0.2,
        max_tokens=250
    )
    return resp.choices[0].message.content.strip()

# ---------- Tickets ----------

def append_ticket(question: str, note: str = "") -> None:
    with open(TICKET_FILE, "a", encoding="utf-8") as f:
        f.write(f"- Consulta pendiente: {question}\n")
        if note:
            f.write(f"  Nota: {note}\n")
    print(f"📝 Ticket registrado en {TICKET_FILE}")

# ---------- CLI  ----------

def main():
    parser = argparse.ArgumentParser(description="AI Quality Assistant")
    parser.add_argument("--pdf", required=True, help="Ruta al PDF a analizar")
    parser.add_argument("--lang", default="eng", help="Idioma OCR (eng/spa/...)")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        raise FileNotFoundError(f"No existe: {args.pdf}")

    print("📄 Extrayendo texto del documento…")
    text, method = extract_text(args.pdf)
    if not text:
        print("No se pudo extraer texto del PDF (ni digital ni OCR).")
        return
    print(f"✅ Texto extraído vía: {method}")

    rules = load_rules("qa_rules.json")
    required = rules.get("required_fields", [])

    qa = check_quality(text, required)
    if qa.passed:
        print("✅ Calidad OK: se encontraron todos los campos requeridos.")
    else:
        print("⚠️ Faltan campos:", qa.missing_fields)

    # Initialize the bot
    client = init_openai_client()
    print("\n🤖 Chat listo. Escribe tu pregunta sobre el PDF (o 'salir').\n")

    while True:
        try:
            q = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n¡Listo! 👋")
            break

        if q.lower() in ("salir", "exit", "quit"):
            print("¡Listo! 👋")
            break

        answer = ask_bot(client, q, text)
        print(f"Bot: {answer}\n")

        # If the bot indicates that it did not find the context, log a ticket.
        if "NO ENCONTRADO EN CONTEXTO" in answer.upper():
            append_ticket(q, note="No hallado en el documento actual.")

        # It also logs a ticket if critical fields are missing.
        if not qa.passed:
            append_ticket(
                q,
                note=f"Documento con campos faltantes: {', '.join(qa.missing_fields)}"
            )

if __name__ == "__main__":
    main()
