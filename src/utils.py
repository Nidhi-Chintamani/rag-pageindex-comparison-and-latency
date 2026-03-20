import os
import time
import re


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def rate_limit_sleep(per_sec: float) -> None:
    if per_sec <= 0:
        return
    time.sleep(1.0 / per_sec)


def normalize_cik(cik: str) -> str:
    digits = re.sub(r"\D", "", cik)
    return digits.zfill(10)


def accession_no_slug(accession_no: str) -> str:
    return accession_no.replace("-", "")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
