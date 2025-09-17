#!/usr/bin/env python3
"""
pagasa_pdf_scrape_july2024.py

Goal:
- Find/download PAGASA station monthly PDFs for 2024
- Extract daily rainfall table rows for July 2024
- Write consolidated CSV: station, date, daily_mm

Notes:
- Uses tabula-py and/or camelot to extract tables from PDFs.
- PDF table layouts vary; this script uses heuristics and will log PDFs that fail extraction.
"""

import os
import re
import time
import logging
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm

# Try imports for PDF table extraction
use_tabula = False
use_camelot = False
try:
    import tabula
    use_tabula = True
except Exception:
    use_tabula = False

try:
    import camelot
    use_camelot = True
except Exception:
    use_camelot = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# === CONFIG ===
BASE_URL = "https://www.pagasa.dost.gov.ph/"  # base to join relative links
CLIMATE_DATA_PAGE = "https://www.pagasa.dost.gov.ph/climate/climate-data"  # adjust if PAGASA changes
DOWNLOAD_DIR = "pagasa_pdfs_2024"
OUTPUT_CSV = "pagasa_july2024_daily_by_station.csv"
YEAR = 2024
TARGET_MONTH = 7  # July

os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# === Helper funcs ===
def fetch_page(url):
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    return resp.text

def find_pdf_links_from_climate_page(climate_url):
    """Scrape the climate data page and return absolute PDF links likely relevant to 2024 station/month PDFs."""
    logging.info(f"Fetching climate page: {climate_url}")
    html = fetch_page(climate_url)
    soup = BeautifulSoup(html, "html.parser")
    anchors = soup.find_all("a", href=True)
    pdfs = set()

    # Heuristic: collect links ending with .pdf or containing '2024' and '/climate' or '/station'
    for a in anchors:
        href = a["href"]
        href_lower = href.lower()
        if href_lower.endswith(".pdf") and ("2024" in href_lower or "2024" in a.get_text(strip=True)):
            pdfs.add(urljoin(climate_url, href))
        # also capture links that might be to a listing page with station PDFs
        if ".pdf" in href_lower and "monthly" in href_lower:
            pdfs.add(urljoin(climate_url, href))
    # fallback: include any .pdf link on domain
    if not pdfs:
        for a in anchors:
            href = a["href"]
            if href.lower().endswith(".pdf"):
                pdfs.add(urljoin(climate_url, href))
    logging.info(f"Found {len(pdfs)} PDF links on climate page (filtered heuristically).")
    return sorted(pdfs)

def download_file(url, target_folder=DOWNLOAD_DIR, sleep_sec=0.3):
    localname = os.path.join(target_folder, os.path.basename(urlparse(url).path))
    if os.path.exists(localname):
        logging.debug(f"Already downloaded: {localname}")
        return localname
    try:
        r = requests.get(url, stream=True, timeout=30)
        r.raise_for_status()
        with open(localname, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        time.sleep(sleep_sec)
        logging.info(f"Downloaded: {localname}")
        return localname
    except Exception as e:
        logging.warning(f"Failed to download {url}: {e}")
        return None

def try_extract_tables_with_tabula(pdf_path, pages="all"):
    # returns list of pandas.DataFrame
    try:
        dfs = tabula.read_pdf(pdf_path, pages=pages, multiple_tables=True)
        return dfs
    except Exception as e:
        logging.debug(f"tabula failed on {pdf_path}: {e}")
        return []

def try_extract_tables_with_camelot(pdf_path, pages="1-end"):
    try:
        tables = camelot.read_pdf(pdf_path, pages=pages)
        dfs = [t.df for t in tables]
        return dfs
    except Exception as e:
        logging.debug(f"camelot failed on {pdf_path}: {e}")
        return []

def find_daily_table_from_dfs(dfs):
    """
    Heuristics to find a table that looks like daily rainfall:
    - Contains either 'Day' / 'Date' column, or columns that are day numbers 1..31
    - Or has a column count typical of monthly tables (like 8-40)
    Returns a normalized DataFrame with day columns turned into rows: columns ['day', 'value'] or None.
    """
    for df in dfs:
        # make a copy and unify column names as strings
        df2 = df.copy()
        df2.columns = [str(c).strip() for c in df2.columns]
        # drop empty columns
        df2 = df2.loc[:, ~(df2 == "").all(axis=0)]
        text = " ".join(df2.astype(str).stack().astype(str).str.lower().tolist())

        # If table contains 'day' or 'date' label: try to find a numeric column next to it
        if any(k in text for k in ["day", "date", "daily", "rain", "mm"]):
            # attempt 1: if table is long with two columns: day | value
            if df2.shape[1] == 2:
                left, right = df2.columns[0], df2.columns[1]
                # try to coerce left to day numbers
                try:
                    days = pd.to_numeric(df2[left], errors="coerce")
                    vals = pd.to_numeric(df2[right], errors="coerce")
                    if days.notna().sum() >= 10:
                        res = pd.DataFrame({"day": days.astype('Int64'), "value": vals})
                        return res.dropna(subset=["day"])
                except Exception:
                    pass

            # attempt 2: wide monthly table where columns are days 1..31 (common layout)
            col_names = [c for c in df2.columns]
            # find numeric-like column names
            numeric_colnames = [c for c in col_names if re.match(r'^\s*\d{1,2}\s*$', c)]
            if len(numeric_colnames) >= 6:
                # Reduce to row(s) that might contain a station name row -> find the row with many numeric entries
                for idx, row in df2.iterrows():
                    numeric_count = sum(bool(re.match(r'^\s*-?\d+(\.\d+)?\s*$', str(x))) for x in row[numeric_colnames])
                    if numeric_count >= 6:
                        # build day/value pairs
                        pairs = []
                        for day_col in numeric_colnames:
                            try:
                                val = float(str(row[day_col]).strip())
                            except Exception:
                                val = None
                            daynum = int(day_col.strip())
                            pairs.append((daynum, val))
                        res = pd.DataFrame(pairs, columns=["day", "value"])
                        return res

            # attempt 3: if table contains tokens like '1', '2', ... in first row implies days across columns
            # fallback: try to melt numeric columns
            # coerce entire df to numeric where possible and find the row with many numeric values
            numeric_counts = (df2.apply(pd.to_numeric, errors='coerce').notna()).sum(axis=1)
            if numeric_counts.max() >= 6:
                best_row = numeric_counts.idxmax()
                row = df2.loc[best_row]
                pairs = []
                for col in df2.columns:
                    try:
                        maybe_day = int(str(col).strip())
                        val = pd.to_numeric(row[col], errors='coerce')
                        pairs.append((maybe_day, val))
                    except Exception:
                        # column name not day; skip
                        continue
                if pairs:
                    res = pd.DataFrame(pairs, columns=["day", "value"])
                    return res

    # If nothing matched, return None
    return None

def normalize_daily_df(station_name, day_value_df):
    """Given station name and day/value df where 'day' is day number and 'value' numeric,
    create date column for target YEAR and TARGET_MONTH."""
    df = day_value_df.copy()
    df = df.rename(columns={df.columns[0]: "day", df.columns[1]: "value"}) if list(df.columns)[:2] != ["day","value"] else df
    df["day"] = pd.to_numeric(df["day"], errors="coerce").astype(pd.Int64Dtype())
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["day"])
    df["date"] = pd.to_datetime(dict(year=YEAR, month=TARGET_MONTH, day=df["day"]))
    df["station"] = station_name
    df = df[["station", "date", "value"]].rename(columns={"value":"daily_mm"})
    return df

# === Main workflow ===
def main():
    pdf_links = find_pdf_links_from_climate_page(CLIMATE_DATA_PAGE)

    # If the climate page gave no reasonable pdfs, try searching the base domain for 2024 PDFs (best-effort).
    if not pdf_links:
        logging.info("No PDFs found via climate page heuristics — searching site map (best-effort).")
        # Try to fetch site root and scan for pdf
        try:
            html = fetch_page(BASE_URL)
            soup = BeautifulSoup(html, "html.parser")
            anchors = soup.find_all("a", href=True)
            for a in anchors:
                href = a["href"]
                if href.lower().endswith(".pdf") and "2024" in href:
                    pdf_links.append(urljoin(BASE_URL, href))
        except Exception as e:
            logging.warning(f"Site root scan failed: {e}")

    downloaded = []
    for link in tqdm(pdf_links, desc="Downloading PDFs"):
        lp = download_file(link)
        if lp:
            downloaded.append((link, lp))

    logging.info(f"Total downloaded files: {len(downloaded)}")

    all_rows = []
    failures = []

    for (orig_link, pdf_path) in tqdm(downloaded, desc="Extracting tables"):
        station_guess = os.path.splitext(os.path.basename(pdf_path))[0]
        extracted = []
        # Try tabula
        if use_tabula:
            try:
                dfs = try_extract_tables_with_tabula(pdf_path, pages="all")
                if dfs:
                    extracted = dfs
            except Exception:
                extracted = []
        # If tabula empty, try camelot
        if not extracted and use_camelot:
            try:
                extracted = try_extract_tables_with_camelot(pdf_path, pages="1-end")
            except Exception:
                extracted = []

        if not extracted:
            logging.warning(f"No table extraction succeeded for {pdf_path}")
            failures.append((pdf_path, "no_tables"))
            continue

        # Heuristic: try to find daily table among extracted tables
        dayval = find_daily_table_from_dfs(extracted)
        if dayval is None:
            logging.warning(f"No daily-like table found in {pdf_path} (heuristic failed).")
            failures.append((pdf_path, "no_daily_table"))
            continue

        try:
            norm = normalize_daily_df(station_guess, dayval)
            # filter to target month and year (defensive)
            norm = norm[(norm["date"].dt.year == YEAR) & (norm["date"].dt.month == TARGET_MONTH)]
            if norm.empty:
                logging.warning(f"Normalization produced empty DataFrame for {pdf_path}")
                failures.append((pdf_path, "normalized_empty"))
                continue
            all_rows.append(norm)
            logging.info(f"Extracted {len(norm)} rows for {station_guess}")
        except Exception as e:
            logging.warning(f"Error normalizing table for {pdf_path}: {e}")
            failures.append((pdf_path, f"normalize_error:{e}"))
            continue

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        # Clean values
        combined["daily_mm"] = pd.to_numeric(combined["daily_mm"], errors="coerce")
        # Save
        combined.to_csv(OUTPUT_CSV, index=False)
        logging.info(f"Saved combined CSV: {OUTPUT_CSV} (rows: {len(combined)})")
    else:
        logging.warning("No data extracted from any PDFs.")

    # Save failure report
    if failures:
        with open("pagasa_extraction_failures.txt", "w") as f:
            for p, reason in failures:
                f.write(f"{p}\t{reason}\n")
        logging.info(f"Wrote failures to pagasa_extraction_failures.txt (count: {len(failures)})")

if __name__ == "__main__":
    main()
