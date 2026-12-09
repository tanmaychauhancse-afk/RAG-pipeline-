import re
import docx
from spellchecker import SpellChecker

spell = SpellChecker()

def read_docx(file) -> str:
    doc = docx.Document(file)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)

def sanitized_text(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def handle_spelling(query: str) -> str:
    if not query:
        return ""
    user_input = query.split()
    correction = [spell.correction(word) or word for word in user_input]
    return " ".join(correction)