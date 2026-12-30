"""Load and chunk the EchoThreads help-centre knowledge base."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path("data/kb")


@dataclass
class Chunk:
    doc_id: str
    title: str
    text: str


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """One chunk per document for now; documents are short policy pages."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text().strip()
        title = text.splitlines()[0].lstrip("# ").strip()
        chunks.append(Chunk(doc_id=path.name, title=title, text=text))
    return chunks
