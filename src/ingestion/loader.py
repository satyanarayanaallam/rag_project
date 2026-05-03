"""
src/ingestion/loader.py
───────────────────────
Loads documents from a folder. Supports PDF, TXT, DOCX, and Markdown.
Returns a list of LangChain Document objects with source metadata.
"""

from pathlib import Path
from typing import List
from langchain_core.documents import Document


# Map file extensions to loader functions
def _load_pdf(path: Path) -> List[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    # PyPDFLoader already sets page metadata — just add source filename
    for doc in docs:
        doc.metadata["source"] = path.name
        doc.metadata["doc_type"] = "pdf"
    return docs


def _load_txt(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(
        page_content=text,
        metadata={"source": path.name, "doc_type": "txt", "page": 0}
    )]


def _load_md(path: Path) -> List[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(
        page_content=text,
        metadata={"source": path.name, "doc_type": "markdown", "page": 0}
    )]


def _load_docx(path: Path) -> List[Document]:
    try:
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(str(path))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = path.name
            doc.metadata["doc_type"] = "docx"
        return docs
    except Exception as e:
        print(f"  [warn] Could not load {path.name}: {e}. Install: pip install docx2txt")
        return []


SUPPORTED = {
    ".pdf":  _load_pdf,
    ".txt":  _load_txt,
    ".md":   _load_md,
    ".docx": _load_docx,
}


def load_documents(input_dir: Path) -> List[Document]:
    """
    Load supported files from a directory (recursive) or a single file path.
    Returns a flat list of Document objects.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    all_docs: List[Document] = []
    found_files: List[Path] = []

    # Support both: a single uploaded file path and a directory path.
    if input_dir.is_file():
        ext = input_dir.suffix.lower()
        if ext in SUPPORTED:
            found_files = [input_dir]
    else:
        for ext in SUPPORTED:
            found_files.extend(input_dir.rglob(f"*{ext}"))

    if not found_files:
        print(f"  [warn] No supported files found in {input_dir}")
        print(f"  Supported types: {', '.join(SUPPORTED.keys())}")
        return []

    for file_path in sorted(found_files):
        ext = file_path.suffix.lower()
        loader_fn = SUPPORTED.get(ext)
        if loader_fn:
            try:
                docs = loader_fn(file_path)
                all_docs.extend(docs)
                print(f"  loaded  {file_path.name}  ({len(docs)} page(s))")
            except Exception as e:
                print(f"  [error] {file_path.name}: {e}")

    return all_docs
