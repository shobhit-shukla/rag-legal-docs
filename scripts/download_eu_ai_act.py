"""
Download the EU AI Act (Regulation 2024/1689) from EUR-Lex.
The AI Act was published in the Official Journal on 12 July 2024.
"""

import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

SOURCES = [
    # Direct PDF from EU Publications Office cellar
    "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689",
    # Alternative: pre-rendered version
    "https://artificialintelligenceact.eu/wp-content/uploads/2024/07/EU-AI-Act-2024-Unofficial-Consolidated-Version.pdf",
]

OUTPUT = Path("data/raw/eu_ai_act.pdf")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


def try_download(url: str) -> bytes | None:
    print(f"  Trying: {url[:80]}...")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                if r.status == 200:
                    data = r.read()
                    if data[:4] == b"%PDF":
                        return data
                    ct = r.headers.get("Content-Type", "")
                    if "pdf" in ct:
                        return data
        except Exception as e:
            print(f"    attempt {attempt}: {e}")
        time.sleep(3)
    return None


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    for url in SOURCES:
        data = try_download(url)
        if data:
            OUTPUT.write_bytes(data)
            print(f"\nSaved {OUTPUT} ({len(data)/1e6:.1f} MB)")
            return

    print(
        "\nAutomatic download failed.\n"
        "Manual steps:\n"
        "  1. Open https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689\n"
        "  2. Save to data/raw/eu_ai_act.pdf\n"
        "  3. Re-run: python scripts/ingest.py"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
