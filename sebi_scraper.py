"""
sebi_scraper.py  (v2 — rewritten around the CONFIRMED page structure)
=====================================================================
Step 1 of RegSentinel: download SEBI regulation documents into a local
folder, with a resumable log so an interrupted run continues instead
of starting over.

HOW SEBI's SITE ACTUALLY WORKS (verified by inspecting the live page
source, not guessed):

  1. LISTING PAGE, e.g.:
       /sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0
     shows 25 rows per page: Date | Title (link to a detail page).
     ssid picks the category (7 = Circulars, etc.).
     Paging is JavaScript-driven, so we drive a real browser.

  2. DETAIL PAGE, e.g.:
       /legal/circulars/aug-2026/extension-of-timeline-...-_104094.html
     The PDF is NOT a normal <a href> link — it is embedded in an
     <iframe> whose src wraps the real file:

       <iframe src='../../../web/?file=https://www.sebi.gov.in/
                    sebi_data/attachdocs/aug-2026/1787914585756.pdf'>

     There is EXACTLY ONE such iframe per page, so there's no
     ambiguity about which file is the real attachment. (This is why
     searching the page for <a> links containing ".pdf" never worked:
     the only .pdf <a> links on the page are unrelated sidebar items.)

  3. We pull the real PDF URL out of that iframe's src (the part after
     "file="), then download it directly with requests, reusing the
     browser's cookies so SEBI serves it normally.

USAGE:
    pip install selenium requests beautifulsoup4
    python sebi_scraper.py --category circulars --max-pages 2

OUTPUT:
    ./downloads/<category>/<circular_no>.pdf
    ./sebi_download_log.csv
"""

import argparse
import csv
import hashlib
import os
import re
import sys
import time
from dataclasses import dataclass
from urllib.parse import urljoin, unquote

import requests
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# SEBI titles contain typographic characters (en-dashes, curly quotes,
# Devanagari) that Windows' default console/file encoding (cp1252) cannot
# represent. Without this, merely PRINTING a title raises UnicodeEncodeError
# and kills a multi-hour run. Force UTF-8 and replace anything unmappable
# rather than letting output formatting be a source of failure.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def safe_print(*args):
    """Print that can never crash the run, whatever characters appear."""
    text = " ".join(str(a) for a in args)
    try:
        print(text)
    except Exception:
        try:
            print(text.encode("ascii", "replace").decode("ascii"))
        except Exception:
            pass  # printing is never worth dying for

BASE_URL = "https://www.sebi.gov.in"

# Category name -> ssid, all confirmed by clicking each category on
# sebi.gov.in/legal.html and reading the ssid= value from the URL.
# Note the numbering is NOT sequential — the last three were added to
# the site later and got out-of-sequence ids, so these can't be guessed.
CATEGORIES = {
    "acts": 1,
    "rules": 2,
    "regulations": 3,
    "general_orders": 4,
    "guidelines": 5,
    "master_circulars": 6,
    "circulars": 7,
    "gazette_notification": 82,
    "guidance_notes": 85,
    "advisory_guidance": 96,
}

LOG_FILE = "sebi_download_log.csv"
DOWNLOAD_DIR = "downloads"
LOG_FIELDS = [
    "category", "date", "title", "circular_no",
    "detail_url", "pdf_url", "local_path", "status",
]


@dataclass
class Row:
    category: str
    date: str
    title: str
    detail_url: str


def make_driver(headless: bool = True):
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--window-size=1400,1000")
    # We only read the page's HTML and grab PDF URLs, so rendering images
    # and running extensions just burns memory over thousands of pages.
    opts.add_argument("--disable-extensions")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--blink-settings=imagesEnabled=false")
    opts.add_experimental_option("prefs", {
        "profile.managed_default_content_settings.images": 2,
    })
    return webdriver.Chrome(options=opts)


def load_log() -> dict:
    done = {}
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done[row["detail_url"]] = row
    return done


def append_log(row: dict):
    """Write each result immediately, so an interrupted run loses nothing."""
    file_exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def click_next_page(driver, current_page: int) -> bool:
    """Advance to the next listing page. Returns True if we moved.

    SEBI renders the pager as: 1 2 3 4 5 6  Next ›  Last »
    Matching on the exact text "Next" fails because of the trailing "›"
    character, so we try several strategies in order of reliability:
      1. Click the link whose text is the next page NUMBER (most precise)
      2. Click any link whose text *contains* "Next"
      3. Give up
    After clicking we confirm the table content actually changed, so a
    dead/disabled button can't silently loop us on the same page forever.
    """
    def first_row_signature():
        soup = BeautifulSoup(driver.page_source, "html.parser")
        first = soup.select_one("table a[href*='.html']")
        return first.get_text(strip=True) if first else None

    before = first_row_signature()

    strategies = [
        (By.LINK_TEXT, str(current_page + 1)),
        (By.PARTIAL_LINK_TEXT, "Next"),
    ]

    for how, what in strategies:
        try:
            el = driver.find_element(how, what)
        except Exception:
            continue
        try:
            driver.execute_script("arguments[0].click();", el)
        except Exception:
            continue

        # Wait for the table to actually change rather than a fixed sleep.
        for _ in range(20):
            time.sleep(0.5)
            if first_row_signature() not in (None, before):
                return True

    return False


def scrape_listing_pages(driver, category: str, ssid: int, max_pages: int) -> list[Row]:
    url = f"{BASE_URL}/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid={ssid}&smid=0"
    rows: list[Row] = []
    driver.get(url)
    WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "table"))
    )

    page = 1
    while page <= max_pages:
        soup = BeautifulSoup(driver.page_source, "html.parser")

        page_rows = 0
        for link in soup.select("table a[href*='.html']"):
            title = link.get_text(strip=True)
            href = link.get("href")
            if not title or not href:
                continue
            tr = link.find_parent("tr")
            date_text = ""
            if tr:
                tds = tr.find_all("td")
                if tds:
                    date_text = tds[0].get_text(strip=True)
            rows.append(Row(category, date_text, title, urljoin(BASE_URL, href)))
            page_rows += 1

        safe_print(f"[{category}] page {page}: {page_rows} rows (running total {len(rows)})")

        if not click_next_page(driver, page):
            safe_print(f"[{category}] reached last page ({page}).")
            break
        page += 1

    # SEBI's markup repeats each row (mobile + desktop copies), so dedupe.
    seen, unique = set(), []
    for r in rows:
        key = (r.date, r.title)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def extract_from_detail(html: str) -> tuple[str | None, str | None]:
    """Pull (circular_no, pdf_url) out of a detail page.

    The PDF lives in an <iframe src='.../web/?file=<REAL PDF URL>'>.
    Exactly one such iframe exists per page, so this is unambiguous.
    """
    soup = BeautifulSoup(html, "html.parser")

    circular_no = None
    m = re.search(r"Circular No\.?:?\s*([A-Za-z0-9/().\-]+)", soup.get_text(" ", strip=True))
    if m:
        circular_no = m.group(1)

    pdf_url = None
    for iframe in soup.find_all("iframe", src=True):
        src = iframe["src"]
        if "file=" in src:
            candidate = unquote(src.split("file=", 1)[1])
            if candidate.lower().endswith(".pdf"):
                # Older documents (e.g. 2017-era Rules/Acts) give a relative
                # path like "/sebi_data/attachdocs/..." rather than a full
                # https:// URL, so resolve it against the site root.
                pdf_url = urljoin(BASE_URL, candidate)
                break

    return circular_no, pdf_url


def safe_filename(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._\-]+", "_", name).strip("_")
    return name[:150] or "unnamed"


def sync_cookies(driver, session: requests.Session):
    session.cookies.clear()
    for c in driver.get_cookies():
        session.cookies.set(c["name"], c["value"], domain=c.get("domain"))


def process_row(row: Row, driver, session: requests.Session, done: dict):
    if row.detail_url in done and done[row.detail_url].get("status") == "downloaded":
        safe_print(f"  already done, skipping: {row.title[:55]}")
        return

    entry = {
        "category": row.category, "date": row.date, "title": row.title,
        "circular_no": "", "detail_url": row.detail_url,
        "pdf_url": "", "local_path": "", "status": "failed",
    }
    try:
        driver.get(row.detail_url)
        time.sleep(1)  # let the iframe render
        circular_no, pdf_url = extract_from_detail(driver.page_source)
        entry["circular_no"] = circular_no or ""
        entry["pdf_url"] = pdf_url or ""

        if not pdf_url:
            entry["status"] = "no_pdf_iframe_found"
            append_log(entry)
            safe_print(f"  no PDF iframe: {row.title[:55]}")
            return

        out_dir = os.path.join(DOWNLOAD_DIR, row.category)
        os.makedirs(out_dir, exist_ok=True)
        # The circular number is not unique, and the pattern that reads it stops
        # at its first space ("CIR/MRD/DP/ 18/2017" becomes "CIR/MRD/DP"). Two
        # documents then shared a file name and the second overwrote the first:
        # 400 PDFs were lost this way. A short code from the page address makes
        # every name unique.
        tag = hashlib.sha1(row.detail_url.encode("utf-8")).hexdigest()[:8]
        fname = f"{safe_filename(circular_no or row.title)}__{tag}.pdf"
        local_path = os.path.join(out_dir, fname)

        # Download with retries — big PDFs sometimes get cut off mid-transfer.
        # Only retry on network-level problems; a malformed URL or a 404 will
        # fail identically every time, so retrying just wastes time.
        sync_cookies(driver, session)
        data, last_err = None, None
        for attempt in range(3):
            try:
                resp = session.get(pdf_url, timeout=60)
                resp.raise_for_status()
                data = resp.content
                break
            except (requests.exceptions.MissingSchema,
                    requests.exceptions.InvalidURL,
                    requests.exceptions.HTTPError) as e:
                last_err = e
                break  # not worth retrying
            except Exception as e:
                last_err = e
                safe_print(f"    attempt {attempt + 1} failed, retrying...")
                time.sleep(2)
        if data is None:
            raise last_err

        # Verify it's genuinely a PDF, not an error page dressed up as one.
        if b"%PDF" not in data[:1024]:
            entry["status"] = "not_a_pdf"
            append_log(entry)
            safe_print(f"  not a real PDF: {row.title[:55]}")
            return

        with open(local_path, "wb") as f:
            f.write(data)

        entry["local_path"] = local_path
        entry["status"] = "downloaded"
        safe_print(f"  downloaded: {fname}")
    except Exception as e:
        entry["status"] = f"error:{e}"
        safe_print(f"  FAILED: {row.title[:55]} -> {e}")
    finally:
        append_log(entry)


class BrowserSession:
    """Holds the Chrome instance and can rebuild it if it dies.

    Chrome occasionally crashes or loses its connection during a long
    multi-hour run (typically memory pressure after thousands of page
    loads). Rather than ending the whole job, we detect the dead browser,
    start a fresh one, and carry on from where we were — the download log
    already guarantees we won't redo completed work.
    """

    def __init__(self):
        self.driver = make_driver()
        self.restarts = 0

    def restart(self):
        try:
            self.driver.quit()
        except Exception:
            pass
        time.sleep(3)
        self.driver = make_driver()
        self.restarts += 1
        safe_print(f"  >> browser restarted (restart #{self.restarts})")

    def quit(self):
        try:
            self.driver.quit()
        except Exception:
            pass


def is_browser_dead(err: Exception) -> bool:
    """Distinguish 'the browser itself broke' from ordinary per-document
    failures, so we only pay the cost of a restart when it's warranted."""
    text = str(err).lower()
    return any(s in text for s in (
        "chrome not reachable",
        "invalid session id",
        "session deleted",
        "disconnected",
        "no such window",
        "target window already closed",
        "unable to connect",
        "connection refused",
        "chromedriver",
        "browser has closed",
    ))


def main():
    ap = argparse.ArgumentParser(description="Download SEBI regulation PDFs.")
    ap.add_argument("--category", required=True,
                    choices=list(CATEGORIES.keys()) + ["all"],
                    help="A single category, or 'all' to run every category in turn.")
    ap.add_argument("--max-pages", type=int, default=2,
                    help="Listing pages to crawl per category (25 documents per page). "
                         "Use a large number like 200 to get everything.")
    ap.add_argument("--restart-every", type=int, default=300,
                    help="Proactively restart Chrome after this many documents, to "
                         "release memory before it can build up and crash.")
    args = ap.parse_args()

    categories = list(CATEGORIES.keys()) if args.category == "all" else [args.category]

    done = load_log()
    browser = BrowserSession()
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (RegSentinel-research-scraper)"})

    processed = 0
    try:
        for cat in categories:
            safe_print(f"\n{'=' * 60}\nCATEGORY: {cat}\n{'=' * 60}")

            # Collecting the listing can itself hit a dead browser.
            rows = None
            for attempt in range(3):
                try:
                    rows = scrape_listing_pages(browser.driver, cat, CATEGORIES[cat], args.max_pages)
                    break
                except Exception as e:
                    safe_print(f"  listing attempt {attempt + 1} failed: {e}")
                    if is_browser_dead(e):
                        browser.restart()
                    else:
                        time.sleep(3)
            if rows is None:
                safe_print(f"  CATEGORY SKIPPED (couldn't read listing): {cat}")
                continue

            safe_print(f"Found {len(rows)} documents. Downloading...\n")

            for row in rows:
                # Periodic preventive restart keeps memory from creeping up
                # over thousands of pages.
                if processed and processed % args.restart_every == 0:
                    safe_print(f"  >> preventive restart after {processed} documents")
                    browser.restart()

                try:
                    process_row(row, browser.driver, session, done)
                except Exception as e:
                    if is_browser_dead(e):
                        browser.restart()
                        try:
                            process_row(row, browser.driver, session, done)
                        except Exception as e2:
                            safe_print(f"  FAILED after restart: {row.title[:55]} -> {e2}")
                    else:
                        safe_print(f"  FAILED: {row.title[:55]} -> {e}")
                except BaseException as e:
                    # Absolute last line of defence: no single document is
                    # ever allowed to end a multi-hour run.
                    safe_print(f"  FAILED (unexpected): {e}")
                processed += 1
    finally:
        browser.quit()

    safe_print(f"\nDone. Processed {processed} documents, {browser.restarts} browser restarts.")


if __name__ == "__main__":
    main()
