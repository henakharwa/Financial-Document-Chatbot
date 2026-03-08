"""Download sample large financial documents (10-K style) for RAG vs PageIndex comparison."""
import os
import sys
from pathlib import Path

import requests

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# Sample large financial PDFs (public, no auth)
# Using SEC EDGAR or company investor PDFs that are typically 50+ pages
DOCS = [
    {
        "name": "fed_financial_stability_2024",
        "url": "https://www.federalreserve.gov/publications/files/2024-financial-stability-report-20241108.pdf",
        "description": "Federal Reserve Financial Stability Report (large, structured)",
    },
    {
        "name": "sec_annual_report_sample",
        "url": "https://www.sec.gov/files/company_tickers.json",  # placeholder - we'll use a real PDF
        "description": "SEC sample (replaced with actual PDF link below)",
    },
]

# Alternative: direct PDF links that are known to work
FALLBACK_URLS = [
    "https://www.federalreserve.gov/publications/files/2024-financial-stability-report-20241108.pdf",
    "https://www.sec.gov/Archives/edgar/data/1652044/000165204424000106/aapl-20240928.htm",  # 10-K often HTML; use PDF
]

# Federal Reserve Financial Stability Report (large, structured, ~80+ pages)
# URL updated - Fed changes report dates; alternatives: 20240419 (April), 20241122 (November)
PRIMARY_PDF = "https://www.federalreserve.gov/publications/files/financial-stability-report-20241122.pdf"


def download_pdf(url: str, save_path: Path) -> bool:
    """Download PDF from URL to save_path."""
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": "Financial-RAG-Bot/1.0"})
        r.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(r.content)
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


FALLBACK_PDF = "https://www.federalreserve.gov/publications/files/financial-stability-report-20240419.pdf"


def main():
    print("Downloading sample financial document...")
    out = DATA_DIR / "fed_financial_stability_2024.pdf"
    if out.exists():
        print(f"Already exists: {out}")
        return
    if download_pdf(PRIMARY_PDF, out):
        print(f"Saved: {out}")
    elif download_pdf(FALLBACK_PDF, out):
        print(f"Saved (fallback): {out}")
    else:
        (DATA_DIR / "README.txt").write_text(
            "Place a large financial PDF here (e.g. 10-K, annual report).\n"
            "You can download from SEC EDGAR or company investor relations."
        )
        print("Download failed. Please add a PDF to the data/ folder manually.")


if __name__ == "__main__":
    main()
