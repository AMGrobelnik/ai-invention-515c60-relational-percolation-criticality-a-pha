#!/usr/bin/env python3
"""Try to extract GNN baseline metrics from:
1. openreview.net PDF (pdfplumber)
2. Gradio API endpoint
3. arXiv HTML tables
"""

from __future__ import annotations
import json
import re
import sys
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).parent

def try_pdfplumber(pdf_path: str) -> dict:
    """Extract numeric tables from PDF using pdfplumber."""
    try:
        import pdfplumber
        results = {}
        with pdfplumber.open(pdf_path) as pdf:
            print(f"PDF pages: {len(pdf.pages)}")
            for i, page in enumerate(pdf.pages):
                tables = page.extract_tables()
                text = page.extract_text() or ""
                if any(kw in text.lower() for kw in ["rel-f1", "rel-stack", "rel-amazon", "auroc", "mae", "map"]):
                    print(f"\n--- Page {i+1} (has keywords) ---")
                    print(text[:500])
                    for j, tbl in enumerate(tables):
                        print(f"  Table {j}: {tbl[:5]}")
        return results
    except Exception as e:
        print(f"pdfplumber error: {e}")
        return {}


def try_gradio_api() -> dict:
    """Try to fetch from HuggingFace Gradio API."""
    import urllib.request
    import json

    # Try the Gradio API for the leaderboard space
    urls = [
        "https://relbench-leaderboard.hf.space/api/predict",
        "https://huggingface.co/spaces/relbench/leaderboard",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = r.read().decode("utf-8", errors="ignore")
                print(f"URL {url}: got {len(data)} chars")
                # Look for numeric patterns
                if "GraphSAGE" in data or "IDGNN" in data or "GNN" in data:
                    print("  Found GNN references!")
                    # Extract sections around GNN mentions
                    idx = max(data.find("GraphSAGE"), data.find("IDGNN"), data.find("GNN"))
                    print(f"  Context: {data[max(0,idx-200):idx+500]}")
                    return {"found": True, "source": url, "data": data[:5000]}
        except Exception as e:
            print(f"  {url}: {e}")
    return {}


def try_download_paper_pdf() -> str | None:
    """Download paper PDF to local workspace."""
    pdf_path = str(WORKSPACE / "temp/relbench_paper.pdf")
    Path(WORKSPACE / "temp").mkdir(exist_ok=True)

    urls = [
        "https://openreview.net/pdf?id=WEFxOm3Aez",
        "https://arxiv.org/pdf/2407.20060",
    ]
    for url in urls:
        try:
            print(f"Downloading {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
                if len(data) > 100_000:  # at least 100KB
                    with open(pdf_path, "wb") as f:
                        f.write(data)
                    print(f"Downloaded: {len(data)/1024:.0f} KB")
                    return pdf_path
                else:
                    print(f"Too small: {len(data)} bytes")
        except Exception as e:
            print(f"  Failed {url}: {e}")
    return None


def main():
    # Try 1: Download and extract PDF
    pdf_path = try_download_paper_pdf()
    if pdf_path:
        results = try_pdfplumber(pdf_path)
        if results:
            print("\nExtracted baselines from PDF!")
            print(json.dumps(results, indent=2))
            return

    # Try 2: Gradio API
    print("\nTrying Gradio API...")
    api_results = try_gradio_api()
    if api_results.get("found"):
        print("Got Gradio data!")

    print("\nBaseline extraction complete (partial results may be above)")


if __name__ == "__main__":
    main()
