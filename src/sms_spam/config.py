"""Configuration, normalization, PII masking, and runtime environment utilities."""

from __future__ import annotations

import os
import platform
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

LABEL_NAMES = ("ham", "spam")
LABEL_TO_ID = {"ham": 0, "spam": 1}
ID_TO_LABEL = {0: "ham", 1: "spam"}
POSITIVE_LABEL = 1
POSITIVE_LABEL_NAME = "spam"

URL_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|co\.uk|uk|info|biz|tv|me|ly|cc|mobi)\b(?:/\S*)?)",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d[\d\s\-()]{6,}\d|\b0\d{9,10}\b|\b\d{5,6}\b)"
)
DIGIT_PATTERN = re.compile(r"\d")
NUM_TOKEN_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\b")
POSTCODE_OR_ADDR_PATTERN = re.compile(
    r"\b(?:PO\s*Box\s*\d+|[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b",
    re.IGNORECASE,
)


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve relative paths against PROJECT_ROOT while leaving absolute paths intact."""
    path = Path(path_value)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def normalize_key(text: str) -> str:
    """Create canonical deduplication key using NFKC, casefold, and collapsed whitespace."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def template_key(text: str) -> str:
    """Create near-template key by normalizing numbers, phones, emails, and URLs."""
    key = normalize_key(text)
    key = URL_PATTERN.sub("<url>", key)
    key = EMAIL_PATTERN.sub("<email>", key)
    key = PHONE_PATTERN.sub("<phone>", key)
    key = re.sub(r"\d+", "<num>", key)
    return " ".join(key.split())


def mask_pii(text: str) -> str:
    """Mask URLs, emails, phone numbers, shortcodes, and postal codes for safe reporting."""
    masked = " ".join(text.split())
    masked = URL_PATTERN.sub("[URL]", masked)
    masked = EMAIL_PATTERN.sub("[EMAIL]", masked)
    masked = POSTCODE_OR_ADDR_PATTERN.sub("[ADDR]", masked)
    masked = PHONE_PATTERN.sub("[PHONE]", masked)
    return masked


def detect_surface_flags(text: str) -> dict[str, bool]:
    """Return surface indicator flags used in audit and error analysis."""
    return {
        "has_digit": bool(DIGIT_PATTERN.search(text)),
        "has_url": bool(URL_PATTERN.search(text)),
        "has_phone": bool(PHONE_PATTERN.search(text)),
        "has_email": bool(EMAIL_PATTERN.search(text)),
        "has_exclamation": "!" in text,
        "has_currency": any(ch in text for ch in ("£", "$", "€")),
    }


def get_runtime_info() -> dict[str, Any]:
    """Capture Python, hardware, compute device, and key package versions."""
    import datasets
    import joblib
    import matplotlib
    import numpy
    import pandas
    import scipy
    import sklearn

    ram_total_gb: float | None = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram_total_gb = round(mem.ullTotalPhys / (1024**3), 2)
    except Exception:
        ram_total_gb = None

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": ram_total_gb,
        "compute_device": "cpu",
        "packages": {
            "datasets": datasets.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
