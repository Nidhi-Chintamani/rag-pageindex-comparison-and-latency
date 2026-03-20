import json
import os
from typing import Dict, Optional, Tuple
import requests
from bs4 import BeautifulSoup

from .utils import normalize_cik, accession_no_slug, rate_limit_sleep, ensure_dir

SEC_TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"


class SecClient:
    def __init__(self, user_agent: str, rate_limit_per_sec: float = 2.0):
        self.user_agent = user_agent
        self.rate_limit_per_sec = rate_limit_per_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

    def _get(self, url: str) -> requests.Response:
        rate_limit_sleep(self.rate_limit_per_sec)
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp

    def lookup_cik_by_ticker(self, ticker: str) -> Optional[str]:
        data = self._get(SEC_TICKER_URL).json()
        ticker_upper = ticker.upper()
        for _, entry in data.items():
            if entry.get("ticker", "").upper() == ticker_upper:
                return normalize_cik(str(entry.get("cik_str", "")))
        return None

    def get_latest_filing(self, cik: str, form_type: str = "10-K") -> Dict:
        cik_norm = normalize_cik(cik)
        submissions = self._get(SUBMISSIONS_URL.format(cik=cik_norm)).json()
        filings = submissions.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        accession_nos = filings.get("accessionNumber", [])
        primary_docs = filings.get("primaryDocument", [])
        filing_dates = filings.get("filingDate", [])

        for idx, form in enumerate(forms):
            if form == form_type:
                return {
                    "cik": cik_norm,
                    "accession_no": accession_nos[idx],
                    "primary_doc": primary_docs[idx],
                    "filing_date": filing_dates[idx],
                }
        raise RuntimeError(f"No {form_type} filing found for CIK {cik_norm}")

    def find_pdf_in_filing(self, cik: str, accession_no: str) -> Optional[str]:
        cik_norm = normalize_cik(cik)
        acc_slug = accession_no_slug(accession_no)
        index_url = f"{ARCHIVES_BASE}/{int(cik_norm)}/{acc_slug}/index.json"
        try:
            index = self._get(index_url).json()
        except Exception:
            return None
        items = index.get("directory", {}).get("item", [])
        for item in items:
            name = item.get("name", "")
            if name.lower().endswith(".pdf"):
                return f"{ARCHIVES_BASE}/{int(cik_norm)}/{acc_slug}/{name}"
        return None

    def find_narrative_html(self, cik: str, accession_no: str) -> Optional[str]:
        cik_norm = normalize_cik(cik)
        acc_slug = accession_no_slug(accession_no)
        summary_url = f"{ARCHIVES_BASE}/{int(cik_norm)}/{acc_slug}/FilingSummary.xml"
        try:
            xml_text = self._get(summary_url).text
        except Exception:
            return None

        soup = BeautifulSoup(xml_text, "lxml-xml")
        reports = soup.find_all("Report")
        if not reports:
            return None

        def _find_text(r, tag: str) -> str:
            node = r.find(tag)
            return node.get_text(strip=True) if node else ""

        narrative_keywords = [
            "business",
            "risk factors",
            "management's discussion",
            "managements discussion",
            "md&a",
            "financial statements",
            "notes to",
            "results of operations",
        ]
        reject_keywords = [
            "cover",
            "xbrl",
            "idea",
            "exhibit",
            "calculation",
            "presentation",
            "definition",
            "label",
            "reference",
        ]

        def is_reject(name: str) -> bool:
            n = name.lower()
            return any(k in n for k in reject_keywords)

        def is_narrative(name: str) -> bool:
            n = name.lower()
            if is_reject(n):
                return False
            return any(k in n for k in narrative_keywords)

        narrative_reports = []
        non_reject_reports = []
        for r in reports:
            short_name = _find_text(r, "ShortName")
            long_name = _find_text(r, "LongName")
            if not (is_reject(short_name) or is_reject(long_name)):
                non_reject_reports.append(r)
            if is_narrative(short_name) or is_narrative(long_name):
                narrative_reports.append(r)

        def score_report(r) -> int:
            short_name = _find_text(r, "ShortName").lower()
            long_name = _find_text(r, "LongName").lower()
            file_name = _find_text(r, "HtmlFileName").lower()
            is_default = _find_text(r, "IsDefault").lower() == "true"
            score = 0
            if is_default:
                score += 3
            if "10-k" in short_name or "10-k" in long_name:
                score += 3
            if file_name.endswith(".htm") or file_name.endswith(".html"):
                score += 1
            if "reference" in short_name or "reference" in long_name:
                score -= 5
            return score

        candidates = narrative_reports or non_reject_reports or reports
        ranked = sorted(candidates, key=score_report, reverse=True)
        for r in ranked:
            file_name = _find_text(r, "HtmlFileName")
            if not file_name:
                continue
            candidate_url = f"{ARCHIVES_BASE}/{int(cik_norm)}/{acc_slug}/{file_name}"
            if not self._looks_like_inline_xbrl(candidate_url):
                return candidate_url
        return None

    def _looks_like_inline_xbrl(self, url: str) -> bool:
        try:
            sample = self._get(url).text[:4000].lower()
        except Exception:
            return False
        return (
            "<ix:" in sample
            or "xmlns:ix" in sample
            or "xbrli" in sample
            or "idea: xbrl document" in sample
        )

    def download_filing(self, cik: str, accession_no: str, primary_doc: str, out_dir: str) -> Tuple[str, str]:
        ensure_dir(out_dir)
        cik_norm = normalize_cik(cik)
        acc_slug = accession_no_slug(accession_no)

        pdf_url = self.find_pdf_in_filing(cik_norm, accession_no)
        if pdf_url:
            file_name = os.path.basename(pdf_url)
            out_path = os.path.join(out_dir, file_name)
            content = self._get(pdf_url).content
            with open(out_path, "wb") as f:
                f.write(content)
            return out_path, pdf_url

        narrative_url = self.find_narrative_html(cik_norm, accession_no)
        if narrative_url:
            file_name = os.path.basename(narrative_url)
            out_path = os.path.join(out_dir, file_name)
            content = self._get(narrative_url).content
            with open(out_path, "wb") as f:
                f.write(content)
            return out_path, narrative_url

        primary_url = f"{ARCHIVES_BASE}/{int(cik_norm)}/{acc_slug}/{primary_doc}"
        file_name = os.path.basename(primary_doc)
        out_path = os.path.join(out_dir, file_name)
        content = self._get(primary_url).content
        with open(out_path, "wb") as f:
            f.write(content)
        return out_path, primary_url
