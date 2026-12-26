"""PDF -> clean lines -> section-aware chunks -> de-duplicated chunks."""
import re
from dataclasses import asdict, dataclass, field

import pdfplumber

from . import config


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    category: str
    page: int
    section: str
    duplicates: int = 0  # how many near-identical copies were removed
    also_in: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def clean_line(line: str) -> str:
    line = line.replace("(cid:127)", "-").replace("**", "")
    line = re.sub(r"\[([^\]]+)\]\(#[^)]*\)", r"\1", line)  # leftover markdown links
    # The rupee sign is extracted as the letter "n": n1,000 -> ₹1,000
    line = re.sub(r"(?<![A-Za-z0-9])n(?=\d)", "₹", line)
    return re.sub(r"[ \t]+", " ", line).strip()


def _table_rows(header, rows):
    """Keep every value next to its column name, so a row still makes sense on its own."""
    out = []
    for row in rows:
        cells = [f"{h}: {c}" for h, c in zip(header, row) if c]
        if cells:
            out.append("| " + "; ".join(cells))
    return out


def extract_lines(path):
    """Return [(page_number, line)] in reading order, with tables rewritten row by row."""
    result = []
    open_header = None  # header of a table that may continue on the next page
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]
            items = []
            for ln in page.extract_text_lines():
                middle = (ln["top"] + ln["bottom"]) / 2
                if not any(b[1] <= middle <= b[3] for b in boxes):
                    items.append((ln["top"], "text", ln["text"]))
            for t in tables:
                items.append((t.bbox[1], "table", t.extract()))
            items.sort(key=lambda x: x[0])

            for index, (_, kind, value) in enumerate(items):
                if kind == "text":
                    open_header = None
                    line = clean_line(value)
                    if line:
                        result.append((number, line))
                    continue
                rows = [[clean_line((c or "").replace("\n", " ")) for c in r] for r in value]
                if index == 0 and open_header and len(open_header) == len(rows[0]):
                    header, body = open_header, rows
                    if body[0] == header:
                        body = body[1:]
                else:
                    header, body = rows[0], rows[1:]
                open_header = header
                result.extend((number, r) for r in _table_rows(header, body))
    return result


SECTION = re.compile(r"^Section ((?:[A-Z]+-)*[0-9]+(?:\.[0-9]+)?):\s*(.+)$")
SUBSECTION = re.compile(r"^\d+\.\d+\s+[A-Z].{3,80}$")
FAQ = re.compile(r"^Q\d{3}:")


def split_blocks(lines):
    """Group lines into logical blocks: one per section, sub-section or FAQ."""
    blocks, current = [], None
    section = "Document overview"
    in_toc = False

    def start(title, page):
        nonlocal current
        current = {"section": title, "page": page, "lines": []}
        blocks.append(current)

    for page, line in lines:
        if line == "Table of Contents":
            in_toc = True
            continue
        match = SECTION.match(line)
        if in_toc:
            # TOC entries are bulleted; the first un-bulleted "Section N:" is the real start.
            if match and not line.startswith("-"):
                in_toc = False
            else:
                continue
        if match:
            section = f"Section {match.group(1)}: {match.group(2)}"
            start(section, page)
        elif FAQ.match(line):
            start(f"FAQ {line[:4]}", page)
        elif SUBSECTION.match(line) and not line.endswith("."):
            start(f"{section.split(':')[0]} > {line}", page)
        if current is None:
            start(section, page)
        current["lines"].append(line)
    return blocks


def join_wrapped(lines):
    """Re-join sentences that the PDF broke across lines; keep bullets and table rows."""
    out = []
    for line in lines:
        structural = line.startswith(("-", "|", "Section ", "Q0", "Q1")) or SUBSECTION.match(line)
        previous_open = out and not out[-1].endswith((".", ":", "]", "?")) and not out[-1].startswith("|")
        if previous_open and not structural and len(out[-1]) > 70:
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def split_text(text, size, overlap):
    """Split on line boundaries, carrying the last lines forward as overlap."""
    pieces, current = [], []
    for line in text.split("\n"):
        if current and len("\n".join(current + [line])) > size:
            pieces.append("\n".join(current))
            tail = []
            for prev in reversed(current):
                if len("\n".join([prev] + tail)) > overlap:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def signature(text):
    """Text with only identifiers removed. Amounts, rates and time limits are kept,
    so two clauses with different values are never treated as duplicates."""
    t = text
    t = re.sub(r"\[Reference[^\]]*\]", "", t)
    t = re.sub(r"\([^()]*\b(?:case|query|inquiry) \d+\)", "", t)
    t = re.sub(r"\bQ\d{3}:", "", t)
    t = re.sub(r"\b[A-Z]{2,5}(?:-[A-Z]{2,5})*-\d{2,4}\b", "", t)  # FB-OPS-008, PL-VAL-0021
    t = re.sub(r"\b(Section|Clause|Protocol|Rule|Level) \d+(\.\d+)?", r"\1", t)
    t = re.sub(r"(Standards) \d+", r"\1", t)
    return re.sub(r"\W+", " ", t).lower().strip()


def build_chunks(data_dir=None, size=None, overlap=None, dedupe=True):
    data_dir = data_dir or config.DATA_DIR
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    paths = sorted(data_dir.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    chunks, seen = [], {}
    for path in paths:
        category = config.CATEGORIES.get(path.name, "General")
        for block in split_blocks(extract_lines(path)):
            lines = join_wrapped(block["lines"])
            if block["section"].startswith("FAQ"):
                # The bulleted FAQ footers are rotating boilerplate, not part of the answer.
                lines = [l for l in lines if not l.startswith("- ")]
            if len(lines) == 1 and (SECTION.match(lines[0]) or SUBSECTION.match(lines[0])):
                continue  # a heading with no content of its own
            body = "\n".join(lines)
            for part, piece in enumerate(split_text(body, size, overlap)):
                key = (path.name, signature(piece))
                if dedupe and key in seen:
                    original = seen[key]
                    original.duplicates += 1
                    if len(original.also_in) < 5:
                        original.also_in.append(block["section"])
                    continue
                # A short header tells the embedding model which product this is about.
                text = f"[{category} | {block['section']}]\n{piece}" if part else f"[{category}]\n{piece}"
                chunk = Chunk(f"{path.stem}-{len(chunks):05d}", text, path.name,
                              category, block["page"], block["section"])
                seen[key] = chunk
                chunks.append(chunk)
    return chunks


if __name__ == "__main__":
    everything = build_chunks(dedupe=False)
    unique = build_chunks()
    print(f"chunks before de-duplication: {len(everything)}, after: {len(unique)}")
    for name in config.CATEGORIES:
        print(name, sum(c.source == name for c in unique))
