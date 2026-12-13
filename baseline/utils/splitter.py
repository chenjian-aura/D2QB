import re
from pathlib import Path
from typing import List


def split_document(
    text: str, chunk_size: int = 1000, overlap: int = 100, strategy: str = "fixed"
) -> List[str]:
    """
    Split document into chunks.

    Args:
        text: Input document text
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks in characters
        strategy: Splitting strategy - "fixed", "sentence", or "paragraph"

    Returns:
        List of text chunks
    """
    if strategy == "sentence":
        return _split_by_sentence(text, chunk_size, overlap)
    elif strategy == "paragraph":
        return _split_by_paragraph(text, chunk_size, overlap)
    else:
        return _split_fixed(text, chunk_size, overlap)


def _split_fixed(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Simple fixed-size chunking"""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start >= text_len:
            break

    return chunks


def _split_by_sentence(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split by sentences, trying to keep sentences intact"""
    # Split by sentence endings
    sentences = re.split(r"([.!?]+[\s\"\')\]]*)", text)

    chunks = []
    current_chunk = ""

    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        punctuation = sentences[i + 1] if i + 1 < len(sentences) else ""
        full_sentence = sentence + punctuation

        if len(current_chunk) + len(full_sentence) <= chunk_size:
            current_chunk += full_sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = full_sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def _split_by_paragraph(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split by paragraphs, merging small paragraphs"""
    paragraphs = text.split("\n\n")

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) <= chunk_size:
            current_chunk += para + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + "\n\n"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def save_chunks(chunks: List[str], output_dir: Path) -> None:
    """Save chunks to individual files"""
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, chunk in enumerate(chunks):
        chunk_file = output_dir / f"chunk_{i}.txt"
        with open(chunk_file, "w") as f:
            f.write(chunk)


def load_chunks(chunk_dir: Path) -> List[dict]:
    """Load all chunks from directory"""
    chunks = []
    chunk_files = sorted(chunk_dir.glob("chunk_*.txt"))

    for chunk_file in chunk_files:
        chunk_id = chunk_file.stem
        with open(chunk_file, "r") as f:
            content = f.read()
        chunks.append({"id": chunk_id, "content": content})

    return chunks