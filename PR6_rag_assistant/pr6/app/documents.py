import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


class FilterError(ValueError):
    pass


@dataclass
class Chunk:
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def _sections(body: str) -> list[tuple[str, str]]:
    buckets: list[tuple[str, list[str]]] = [("", [])]
    for line in body.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            buckets.append((line[3:].strip(), []))
        else:
            buckets[-1][1].append(line)
    sections = []
    for name, lines in buckets:
        text = "\n".join(lines).strip()
        if text:
            sections.append((name, text))
    return sections


def _blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    current_is_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        is_table = stripped.startswith("|")
        if current and is_table != current_is_table:
            blocks.append("\n".join(current))
            current = []
        current.append(line)
        current_is_table = is_table
    if current:
        blocks.append("\n".join(current))
    return blocks


def _fit_table(lines: list[str], size: int) -> list[str]:
    has_separator = len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ")
    head = lines[:2] if has_separator else lines[:1]
    rows = lines[len(head):]
    parts: list[str] = []
    current: list[str] = []
    for row in rows:
        candidate = "\n".join(head + current + [row])
        if current and len(candidate) > size:
            parts.append("\n".join(head + current))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join(head + current))
    return parts


def _fit_text(block: str, size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?;])\s+", block)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            if cut <= 0:
                cut = size
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if current and len(current) + 1 + len(sentence) > size:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence
    if current:
        parts.append(current)
    return parts


def _fit(block: str, size: int) -> list[str]:
    if len(block) <= size:
        return [block]
    lines = block.splitlines()
    if lines and lines[0].lstrip().startswith("|"):
        return _fit_table(lines, size)
    return _fit_text(block, size)


def _pack(blocks: list[str], size: int, overlap: int) -> list[str]:
    pieces: list[list[str]] = []
    current: list[str] = []
    length = 0
    for block in blocks:
        for part in _fit(block, size):
            extra = len(part) + (2 if current else 0)
            if current and length + extra > size:
                pieces.append(current)
                carry = current[-1]
                current, length = [], 0
                if len(carry) <= overlap and len(carry) + 2 + len(part) <= size:
                    current, length = [carry], len(carry)
                extra = len(part) + (2 if current else 0)
            current.append(part)
            length += extra
    if current:
        pieces.append(current)
    return ["\n\n".join(piece) for piece in pieces]


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    title = (metadata.get("title") or Path(source).stem).strip()
    chunks: list[Chunk] = []
    position = 0
    for section, body in _sections(text):
        heading = section or title
        header = f"Документ: {title}."
        if section:
            header += f" Розділ: {section}."
        for piece in _pack(_blocks(body), CHUNK_SIZE, CHUNK_OVERLAP):
            chunk_metadata = {
                **metadata,
                "title": title,
                "heading": heading,
                "section": section,
                "position": position,
            }
            chunks.append(Chunk(text=f"{header}\n\n{piece}", source=source, metadata=chunk_metadata))
            position += 1
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks


def check_filters(chunks: list[Chunk], filters: dict | None) -> None:
    if not filters:
        return
    known: set[str] = set()
    for chunk in chunks:
        known.update(chunk.metadata.keys())
    unknown = [key for key in filters if key not in known]
    if unknown:
        raise FilterError("немає такого поля в метаданих: " + ", ".join(unknown))


def _norm(value) -> str:
    return str(value).strip().casefold()


def matches(metadata: dict, filters: dict | None, exclude: dict | None = None) -> bool:
    for key, wanted in (filters or {}).items():
        values = wanted if isinstance(wanted, list) else [wanted]
        if _norm(metadata.get(key, "")) not in {_norm(v) for v in values}:
            return False
    for key, banned in (exclude or {}).items():
        if _norm(metadata.get(key, "")) == _norm(banned):
            return False
    return True
