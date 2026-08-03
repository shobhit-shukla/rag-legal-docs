"""
Download the GDPR full text PDF from EUR-Lex.
EUR-Lex uses async PDF generation (202 → poll → 200 PDF).
Falls back to the pre-rendered cellar CDN link if polling times out.
"""

import time
import sys
from pathlib import Path
import urllib.request
import urllib.error

CELLAR_URL = (
    "https://eur-lex.europa.eu/resource.html"
    "?uri=cellar:2bf140bf-a3f8-4ab2-b506-fd71826e6da6.0024.02/DOC_1"
    "&format=PDF"
)
EURLEX_URL = (
    "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/"
    "?uri=CELEX:32016R0679"
)
OUTPUT_PATH = Path("data/raw/gdpr.pdf")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}
MAX_RETRIES = 8
RETRY_DELAY = 5


def _fetch(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status == 200:
                ct = resp.headers.get("Content-Type", "")
                data = resp.read()
                if "pdf" in ct or data[:4] == b"%PDF":
                    return data
    except urllib.error.HTTPError as e:
        if e.code not in (202, 302, 301):
            print(f"  HTTP {e.code} from {url}")
    except Exception as e:
        print(f"  Error: {e}")
    return None


def download_with_retry(url: str, label: str) -> bytes | None:
    print(f"Trying {label}...")
    for attempt in range(1, MAX_RETRIES + 1):
        data = _fetch(url)
        if data:
            return data
        print(f"  Attempt {attempt}/{MAX_RETRIES} — waiting {RETRY_DELAY}s")
        time.sleep(RETRY_DELAY)
    return None


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Try cellar CDN first (pre-rendered, no polling needed)
    data = download_with_retry(CELLAR_URL, "EUR-Lex cellar CDN")

    if not data:
        data = download_with_retry(EURLEX_URL, "EUR-Lex dynamic PDF")

    if not data:
        print(
            "\nAutomatic download failed. EUR-Lex requires a browser session.\n"
            "Manual steps:\n"
            "  1. Open https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32016R0679\n"
            "  2. Save the PDF to data/raw/gdpr.pdf\n"
            "  3. Re-run the ingestion pipeline."
        )
        sys.exit(1)

    OUTPUT_PATH.write_bytes(data)
    size_mb = len(data) / 1_048_576
    print(f"\nSaved {OUTPUT_PATH} ({size_mb:.1f} MB, {len(data):,} bytes)")
    print("GDPR PDF ready for ingestion.")


if __name__ == "__main__":
    main()
