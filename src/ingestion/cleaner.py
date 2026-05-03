"""
src/ingestion/cleaner.py
────────────────────────
Cleans raw document text before chunking.
Fixes common issues: extra whitespace, broken lines, encoding artifacts.
"""

import re
from langchain_core.documents import Document
from typing import List


def clean_text(text: str) -> str:
    """
    Clean a single text string.
    Order matters — apply fixes from most destructive to least.
    """
    # Replace Windows line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null bytes and other control characters (except newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix hyphenated line breaks (common in PDFs): "infor-\nmation" → "information"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Collapse 3+ consecutive newlines into 2 (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces/tabs into a single space per line
    text = re.sub(r"[ \t]+", " ", text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Final strip
    text = text.strip()

    return text


def clean_documents(docs: List[Document]) -> List[Document]:
    """
    Apply clean_text to all documents.
    Skips documents that become empty after cleaning.
    """
    cleaned = []
    skipped = 0

    for doc in docs:
        cleaned_content = clean_text(doc.page_content)

        # Skip if document is too short to be meaningful (< 50 chars)
        if len(cleaned_content) < 50:
            skipped += 1
            continue

        cleaned.append(Document(
            page_content=cleaned_content,
            metadata=doc.metadata
        ))

    if skipped:
        print(f"  [clean] Skipped {skipped} empty/short pages after cleaning")

    return cleaned
