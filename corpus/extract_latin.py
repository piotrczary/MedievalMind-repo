"""
Extract Latin text from bilingual Latin-English HTM/HTML files
in the AquinasOperaOmnia corpus.

The files use a two-column <table> layout:
  - Left column (first <td>): Latin
  - Right column (second <td>): English

Files without this structure (navigation, CSS, images) are skipped.
"""

import os
import re
from pathlib import Path
from bs4 import BeautifulSoup


ROOT = Path(__file__).parent
OUTPUT = ROOT / "corpus_latin.txt"

# Folders that contain only English translations — skip them
SKIP_DIRS = {"english"}


def is_bilingual_table(table):
    """Check if a table has rows with exactly 2 <td> cells (bilingual layout)."""
    rows = table.find_all("tr", recursive=False)
    if not rows:
        rows = table.find_all("tr")
    two_col_rows = 0
    for tr in rows:
        tds = tr.find_all("td", recursive=False)
        if len(tds) == 2:
            two_col_rows += 1
    # Need at least 3 two-column rows to count as bilingual
    return two_col_rows >= 3


def extract_latin_from_file(filepath):
    """Extract Latin text (first column) from a bilingual HTM file."""
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    soup = BeautifulSoup(text, "lxml")

    # Find tables with bilingual structure
    tables = soup.find_all("table")
    if not tables:
        return None

    latin_parts = []
    found_bilingual = False

    for table in tables:
        if not is_bilingual_table(table):
            continue
        found_bilingual = True

        for tr in table.find_all("tr"):
            tds = tr.find_all("td", recursive=False)
            if len(tds) == 2:
                # First <td> is Latin
                latin_td = tds[0]
                latin_text = latin_td.get_text(separator=" ", strip=True)
                if latin_text:
                    latin_parts.append(latin_text)

    if not found_bilingual:
        return None

    return "\n\n".join(latin_parts)


def main():
    files_processed = 0
    total_words = 0

    with open(OUTPUT, "w", encoding="utf-8") as out:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            # Skip the 'english' directory tree
            rel = Path(dirpath).relative_to(ROOT)
            parts = rel.parts
            if parts and parts[0] in SKIP_DIRS:
                dirnames.clear()
                continue

            for fname in sorted(filenames):
                if not fname.lower().endswith((".htm", ".html")):
                    continue

                filepath = Path(dirpath) / fname
                latin = extract_latin_from_file(filepath)
                if latin is None:
                    continue

                files_processed += 1
                words = len(latin.split())
                total_words += words

                # Write with a file header
                rel_path = filepath.relative_to(ROOT)
                out.write(f"### {rel_path} ###\n\n")
                out.write(latin)
                out.write("\n\n")

    print(f"Plików przetworzonych: {files_processed}")
    print(f"Słów łacińskich:       {total_words}")
    print(f"Zapisano do:           {OUTPUT.name}")


if __name__ == "__main__":
    main()
