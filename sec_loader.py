"""
SEC EDGAR document loader.
Fetches 10-K, 10-Q, and earnings transcripts via SEC EDGAR full-text search API.
"""

import os
import time
import logging
import requests
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEC_BASE_URL = "https://efts.sec.gov/LATEST/search-index"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

HEADERS = {
    "User-Agent": os.getenv("SEC_USER_AGENT", "Jaswitha Chowdary jaswithacho23@gmail.com"),
    "Accept-Encoding": "gzip, deflate",
}


@dataclass
class SECFiling:
    ticker: str
    company_name: str
    filing_type: str
    filed_date: str
    accession_number: str
    document_url: str
    raw_text: Optional[str] = None


class SECLoader:
    """
    Loads SEC filings (10-K, 10-Q) from EDGAR for a given ticker.

    Usage:
        loader = SECLoader()
        filings = loader.load(ticker="AAPL", filing_type="10-K", years=3)
    """

    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    def get_cik(self, ticker: str) -> str:
        """Resolve ticker symbol to SEC CIK number."""
        url = "https://www.sec.gov/files/company_tickers.json"
        resp = self.session.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        ticker_upper = ticker.upper()
        for entry in data.values():
            if entry["ticker"] == ticker_upper:
                return str(entry["cik_str"]).zfill(10)
        raise ValueError(f"Ticker '{ticker}' not found in SEC database.")

    def get_filings(self, cik: str, filing_type: str, years: int = 3) -> list[dict]:
        """Fetch filing metadata for a given CIK and type."""
        url = f"{SEC_SUBMISSIONS_URL}/CIK{cik}.json"
        resp = self.session.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])

        filings = []
        for form, date, acc in zip(forms, dates, accessions):
            if form == filing_type:
                filings.append({"form": form, "date": date, "accession": acc})

        # Filter to last N years
        from datetime import datetime, timedelta
        cutoff = datetime.now() - timedelta(days=years * 365)
        filings = [
            f for f in filings
            if datetime.strptime(f["date"], "%Y-%m-%d") >= cutoff
        ]

        return filings[:years]  # at most one per year

    def fetch_document_text(self, cik: str, accession: str) -> str:
        """Fetch the raw text of a filing document."""
        acc_clean = accession.replace("-", "")
        index_url = f"{SEC_ARCHIVES_URL}/{int(cik)}/{acc_clean}/{accession}-index.htm"

        try:
            resp = self.session.get(index_url, timeout=15)
            resp.raise_for_status()

            # Find primary document link (usually .htm)
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, "html.parser")
            for row in soup.find_all("tr"):
                cols = row.find_all("td")
                if len(cols) >= 3 and "10-K" in cols[3].text if len(cols) > 3 else False:
                    doc_link = cols[2].find("a")
                    if doc_link:
                        doc_url = f"https://www.sec.gov{doc_link['href']}"
                        doc_resp = self.session.get(doc_url, timeout=30)
                        return BeautifulSoup(doc_resp.text, "html.parser").get_text(
                            separator="\n", strip=True
                        )
        except Exception as e:
            logger.warning(f"Could not fetch document text: {e}")

        return ""

    def load(
        self,
        ticker: str,
        filing_type: str = "10-K",
        years: int = 3,
        save: bool = True,
    ) -> list[SECFiling]:
        """
        Main entry point. Loads filings for a ticker.

        Args:
            ticker: Stock ticker (e.g. "AAPL")
            filing_type: "10-K", "10-Q", etc.
            years: Number of years back to fetch
            save: Whether to save raw text to disk

        Returns:
            List of SECFiling dataclass objects
        """
        logger.info(f"Loading {years}x {filing_type} filings for {ticker}...")

        cik = self.get_cik(ticker)
        logger.info(f"Resolved {ticker} → CIK {cik}")

        filing_metas = self.get_filings(cik, filing_type, years)
        logger.info(f"Found {len(filing_metas)} filings")

        results = []
        for meta in filing_metas:
            logger.info(f"Fetching {meta['date']} filing...")
            text = self.fetch_document_text(cik, meta["accession"])
            time.sleep(0.5)  # Be polite to SEC servers

            filing = SECFiling(
                ticker=ticker,
                company_name="",
                filing_type=filing_type,
                filed_date=meta["date"],
                accession_number=meta["accession"],
                document_url="",
                raw_text=text,
            )

            if save and text:
                out_path = self.output_dir / f"{ticker}_{filing_type}_{meta['date']}.txt"
                out_path.write_text(text, encoding="utf-8")
                logger.info(f"Saved to {out_path}")

            results.append(filing)

        logger.info(f"Done. Loaded {len(results)} filings.")
        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--filing-type", default="10-K")
    parser.add_argument("--years", type=int, default=3)
    args = parser.parse_args()

    loader = SECLoader()
    filings = loader.load(args.ticker, args.filing_type, args.years)
    print(f"\nLoaded {len(filings)} filings for {args.ticker}")
