import os
import warnings
import re
from typing import List, Dict
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from pypdf import PdfReader

from .utils import clean_text


def extract_pages(file_path: str, source_url: str, chars_per_page: int = 4000) -> List[Dict]:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return _extract_pdf_pages(file_path, source_url)
    return _extract_text_pages(file_path, source_url, chars_per_page)


def _extract_pdf_pages(file_path: str, source_url: str) -> List[Dict]:
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)
        if not text:
            continue
        pages.append({
            "page_number": i,
            "text": text,
            "source_url": source_url,
        })
    return pages


def _extract_text_pages(file_path: str, source_url: str, chars_per_page: int) -> List[Dict]:
    with open(file_path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="ignore")

    lower_path = file_path.lower()
    if lower_path.endswith((".htm", ".html")):
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(text, "lxml")
        _strip_inline_xbrl(soup)
        text = soup.get_text(separator=" ")
    elif lower_path.endswith((".xml", ".xbrl")):
        soup = BeautifulSoup(text, "lxml-xml")
        text = soup.get_text(separator=" ")

    text = clean_text(text)
    text = _remove_xbrl_tokens(text)
    if not text:
        return []

    pages = _sentence_chunk(text, chars_per_page)
    pages = _filter_noisy_pages(pages)
    for p in pages:
        p["source_url"] = source_url
    return pages


def _sentence_chunk(text: str, chunk_size: int) -> List[Dict]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pages = []
    buf_sents: List[str] = []
    page_no = 1

    def flush_buf():
        nonlocal page_no, buf_sents
        if buf_sents:
            pages.append({"page_number": page_no, "text": " ".join(buf_sents)})
            page_no += 1
            buf_sents = []

    def buf_len() -> int:
        return len(" ".join(buf_sents))

    for sent in sentences:
        if not sent:
            continue

        if len(sent) > chunk_size:
            flush_buf()
            pages.append({"page_number": page_no, "text": sent.strip()})
            page_no += 1
            continue

        if buf_len() + len(sent) + 1 <= chunk_size:
            buf_sents.append(sent)
            continue

        flush_buf()
        buf_sents.append(sent)

    flush_buf()
    return pages


def _filter_noisy_pages(pages: List[Dict]) -> List[Dict]:
    cleaned = []
    for p in pages:
        text = p["text"]
        if _looks_like_xbrl_reference_block(text):
            continue
        if _alpha_ratio(text) < 0.5:
            continue
        cleaned.append(p)
    for i, p in enumerate(cleaned, start=1):
        p["page_number"] = i
    return cleaned


def _alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    letters = sum(1 for c in text if c.isalpha())
    return letters / max(len(text), 1)


def _looks_like_xbrl_reference_block(text: str) -> bool:
    lowered = text.lower()
    return "xbrl.org" in lowered or "presentationref" in lowered or "reference" in lowered[:80]


def _strip_inline_xbrl(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(["script", "style", "noscript"]):
        tag.decompose()

    for tag in soup.find_all(True):
        name = tag.name or ""
        if ":" in name:
            prefix = name.split(":", 1)[0].lower()
            if prefix in {"ix", "xbrli", "xbrl", "xbrldi", "link", "xlink", "xsi"}:
                tag.decompose()
                continue
        attrs = tag.attrs or {}
        class_val = attrs.get("class", [])
        if isinstance(class_val, str):
            class_str = class_val.lower()
        else:
            class_str = " ".join(class_val).lower()
        if "xbrl" in class_str or "ix" in class_str:
            tag.decompose()


def _remove_xbrl_tokens(text: str) -> str:
    text = re.sub(r"\b[a-z]{1,12}(?:-[a-z]{1,12})*:[A-Za-z0-9_]+\b", " ", text)
    text = re.sub(r"\b\d{6,}\b", " ", text)
    return clean_text(text)
