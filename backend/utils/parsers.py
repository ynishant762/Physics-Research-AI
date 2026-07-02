"""PDF and experimental data file parsing utilities."""

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import pandas as pd
import json
import io
import os
from pathlib import Path
from loguru import logger
from typing import Dict, List, Optional, Tuple
import re


def parse_pdf(file_path: str) -> Dict:
    """Extract structured content from a PDF."""
    result = {
        "title": "",
        "abstract": "",
        "sections": [],
        "references": [],
        "figures": [],
        "tables": [],
        "full_text": "",
        "page_count": 0,
    }

    try:
        doc = fitz.open(file_path)
        result["page_count"] = len(doc)
        full_text_parts = []

        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            full_text_parts.append(text)

            # Try OCR fallback for image-heavy pages
            if len(text.strip()) < 100 and page_num < 5:
                try:
                    pix = page.get_pixmap(dpi=200)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ocr_text = pytesseract.image_to_string(img)
                    if len(ocr_text.strip()) > len(text.strip()):
                        full_text_parts[-1] = ocr_text
                        text = ocr_text
                except Exception:
                    pass

        full_text = "\n".join(full_text_parts)
        result["full_text"] = full_text

        # Extract title (first meaningful line)
        lines = [l.strip() for l in full_text.split("\n") if l.strip()]
        if lines:
            result["title"] = lines[0][:300]

        # Extract abstract
        abstract_match = re.search(
            r"(?i)abstract[:\s]*\n?(.*?)(?=\n\s*\n|\n(?:1\.|introduction|keywords))",
            full_text,
            re.DOTALL,
        )
        if abstract_match:
            result["abstract"] = abstract_match.group(1).strip()[:2000]

        # Extract sections
        section_pattern = re.compile(
            r"^(\d+\.?\s+[A-Z][^\n]{5,80})\n", re.MULTILINE
        )
        sections = section_pattern.findall(full_text)
        result["sections"] = sections[:20]

        # Extract references (simple pattern)
        ref_match = re.search(
            r"(?i)references\s*\n(.*?)$", full_text, re.DOTALL
        )
        if ref_match:
            ref_text = ref_match.group(1)
            refs = re.findall(r"\[\d+\][^\[]{10,300}", ref_text)
            result["references"] = [r.strip() for r in refs[:50]]

        doc.close()
    except Exception as e:
        logger.error(f"PDF parsing failed for {file_path}: {e}")

    return result


def parse_experimental_data(file_path: str, file_type: str = None) -> Dict:
    """Parse experimental data from CSV, JSON, or image files."""
    ext = Path(file_path).suffix.lower()
    result = {
        "type": ext,
        "summary": {},
        "data": None,
        "columns": [],
        "description": "",
    }

    try:
        if ext in [".csv", ".tsv"]:
            sep = "\t" if ext == ".tsv" else ","
            df = pd.read_csv(file_path, sep=sep)
            result["columns"] = df.columns.tolist()
            result["data"] = df.head(100).to_dict("records")
            result["summary"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                "stats": json.loads(df.describe().to_json()),
                "missing_values": df.isnull().sum().to_dict(),
            }

        elif ext == ".json":
            with open(file_path) as f:
                data = json.load(f)
            result["data"] = data if isinstance(data, list) else [data]
            result["summary"] = {"record_count": len(result["data"])}

        elif ext in [".xlsx", ".xls"]:
            df = pd.read_excel(file_path)
            result["columns"] = df.columns.tolist()
            result["data"] = df.head(100).to_dict("records")
            result["summary"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "stats": json.loads(df.describe().to_json()),
            }

        elif ext in [".png", ".jpg", ".jpeg", ".tiff"]:
            # OCR the image for text data
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img)
            result["data"] = text
            result["summary"] = {"type": "image", "ocr_text_length": len(text)}
            result["description"] = text[:500]

        elif ext == ".txt":
            with open(file_path) as f:
                text = f.read()
            # Try parsing as space/tab separated data
            try:
                df = pd.read_csv(file_path, sep=r"\s+", header=None)
                result["data"] = df.head(100).to_dict("records")
                result["summary"] = {"rows": len(df), "columns": len(df.columns)}
            except Exception:
                result["data"] = text
                result["summary"] = {"type": "text", "length": len(text)}

    except Exception as e:
        logger.error(f"Data parsing failed for {file_path}: {e}")
        result["error"] = str(e)

    return result


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks for indexing."""
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
