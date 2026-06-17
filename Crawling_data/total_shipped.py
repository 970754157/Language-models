# -*- coding: utf-8 -*-
"""
VGChartz Game DB crawler example: fetch the full list information for each game.

Extracted columns:
    rank, name, console, publisher,
    vgchartz_score, critic_score, user_score,
    total_shipped_raw, total_shipped_units,
    release_date, last_update, game_url

Dependencies:
    pip install requests beautifulsoup4
Outputs:
    games_total_shipped_full.csv
    vgchartz_errors.txt  (error log)
"""

import csv
import time
from typing import List, Dict, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# ============ Configuration ============
BASE_LIST_URL = (
    "https://www.vgchartz.com/games/games.php?"
    "page={page}&order=TotalShipped&direction=DESC&"
    "ownership=Both&showpublisher=1&showreleasedate=1&showlastupdate=1&"
    "showvgchartzscore=1&showcriticscore=1&showuserscore=1&showshipped=1"
)
BASE_DOMAIN = "https://www.vgchartz.com"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

DEFAULT_CSV_FILENAME = "games_total_shipped_full.csv"
ERROR_LOG_FILE = "vgchartz_errors.txt"
# ================================


def log_error(msg: str, error_log_file: str = ERROR_LOG_FILE) -> None:
    """Print and append an error message to the log file."""
    print(f"[ERROR] {msg}")
    try:
        with open(error_log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except Exception as e:
        # If logging fails, only print to avoid cascading failures.
        print(f"[ERROR] Failed to write to error log: {e}")


def parse_total_shipped(text: str) -> Optional[float]:
    """
    Convert values like '520.00m' / '95.7m' / '100k' into absolute units.

    The returned unit is "copies" (e.g., 520000000.0).
    Returns None for 'N/A' or empty values.
    """
    if not text:
        return None
    t = text.strip()
    if t.upper() == "N/A":
        return None

    multiplier = 1.0
    if t.lower().endswith("m"):
        multiplier = 1e6
        t = t[:-1]
    elif t.lower().endswith("k"):
        multiplier = 1e3
        t = t[:-1]

    # Remove thousands separators.
    t = t.replace(",", "")
    try:
        val = float(t)
    except ValueError:
        return None
    return val * multiplier


def _safe_text(td) -> str:
    """Safely extract text content from a <td>, with whitespace stripped."""
    if td is None:
        return ""
    return td.get_text(strip=True)


def parse_game_rows(
    html: str,
    page: int,
    error_log_file: str = ERROR_LOG_FILE,
) -> List[Dict]:
    """
    Parse a single page of HTML and extract all game rows (all visible columns).

    Each row is parsed in a try/except block; errors are logged and the row is skipped.
    """
    soup = BeautifulSoup(html, "html.parser")

    rows: List[Dict] = []
    for tr in soup.find_all("tr"):
        style = tr.get("style", "")
        # Only keep striped result rows (chartBar_large / chartBar_alt_large).
        if "chartBar" not in style:
            continue

        tds = tr.find_all("td")
        # Expected columns:
        # Pos + image + Game + Console + Publisher + VGScore + Critic + User
        # + TotalShipped + ReleaseDate + LastUpdate  => 11 columns
        if len(tds) < 11:
            # Unexpected layout; skip.
            continue

        rank_text = None  # Keep for error messages.
        try:
            # 0: Pos
            # 1: image
            # 2: game name (a tag)
            # 3: Console (img.alt)
            # 4: Publisher
            # 5: VGChartz Score
            # 6: Critic Score
            # 7: User Score
            # 8: Total Shipped
            # 9: Release Date
            # 10: Last Update

            # rank
            rank_text = _safe_text(tds[0])
            rank = int(rank_text) if rank_text.isdigit() else None

            # game name + url
            name_td = tds[2]
            name_a = name_td.find("a")
            if not name_a:
                raise ValueError("Missing game link a tag")
            game_name = name_a.get_text(strip=True)
            game_href = name_a.get("href", "")
            game_url = urljoin(BASE_DOMAIN, game_href)

            # console
            console_td = tds[3]
            console_img = console_td.find("img")
            if console_img and console_img.get("alt"):
                console = console_img["alt"].strip()
            else:
                console = _safe_text(console_td)

            # publisher
            publisher = _safe_text(tds[4])

            # scores
            vgchartz_score = _safe_text(tds[5]) or "N/A"
            critic_score = _safe_text(tds[6]) or "N/A"
            user_score = _safe_text(tds[7]) or "N/A"

            # total shipped
            total_shipped_raw = _safe_text(tds[8])
            total_shipped_units = parse_total_shipped(total_shipped_raw)

            # dates
            release_date = _safe_text(tds[9]) or "N/A"
            last_update = _safe_text(tds[10]) or "N/A"

            row = {
                "rank": rank,
                "name": game_name,
                "console": console,
                "publisher": publisher,
                "vgchartz_score": vgchartz_score,
                "critic_score": critic_score,
                "user_score": user_score,
                "total_shipped_raw": total_shipped_raw,
                "total_shipped_units": total_shipped_units,
                "release_date": release_date,
                "last_update": last_update,
                "game_url": game_url,
            }
            rows.append(row)

        except Exception as e:
            # Keep a short snippet of the row text for debugging.
            snippet = tr.get_text(" ", strip=True)
            if len(snippet) > 200:
                snippet = snippet[:200] + "..."
            log_error(
                f"Game analysis encountered an error: page={page}, rank_raw='{rank_text}', "
                f"error={repr(e)}, snippet='{snippet}'",
                error_log_file=error_log_file,
            )
            # Skip this row.
            continue

    return rows


def save_to_csv(rows: List[Dict], filename: str = DEFAULT_CSV_FILENAME) -> None:
    """
    Write the crawled results to a CSV file.

    Each call overwrites the same file name with the current full progress.
    """
    if not rows:
        print("[WARN] No data, no documentation.")
        return

    fieldnames = [
        "rank",
        "name",
        "console",
        "publisher",
        "vgchartz_score",
        "critic_score",
        "user_score",
        "total_shipped_raw",
        "total_shipped_units",
        "release_date",
        "last_update",
        "game_url",
    ]

    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"[INFO] Has been written to the CSV file: {filename} (当前累计 {len(rows)} 条)")


def crawl_vgchartz_total_shipped(
    max_pages: Optional[int] = None,
    sleep_sec: float = 3.0,
    csv_filename: str = DEFAULT_CSV_FILENAME,
    error_log_file: str = ERROR_LOG_FILE,
) -> List[Dict]:
    """
    Crawl the VGChartz list pages and extract the visible list information for each game.

    - max_pages: Maximum number of pages to crawl. None means crawl until no results are found.
    - sleep_sec: Seconds to sleep between pages.
    - csv_filename: After each page, overwrite the CSV with the cumulative results so far.
    - error_log_file: TXT file used to record per-row/page errors.
    """
    # Clear the previous error log on startup.
    with open(error_log_file, "w", encoding="utf-8") as f:
        f.write("")

    all_rows: List[Dict] = []
    page = 1

    while True:
        if max_pages is not None and page > max_pages:
            print(f"[INFO] has been achieved max_pages={max_pages}，Stop crawling。")
            break

        url = BASE_LIST_URL.format(page=page)
        print(f"[INFO] Capture the {page} page: {url}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
        except requests.RequestException as e:
            log_error(f"Request for page {page} failed: {repr(e)}", error_log_file=error_log_file)
            break

        if resp.status_code != 200:
            log_error(
                f"Request for page {page} failed: status={resp.status_code}",
                error_log_file=error_log_file,
            )
            break

        rows = parse_game_rows(resp.text, page=page, error_log_file=error_log_file)

        if not rows:
            print(f"[INFO] Page {page} has not resolved any games; it is assumed the end has been reached, and processing is halted.。")
            break

        print(f"[INFO] Page {page} has parsed {len(rows)} records.")
        all_rows.extend(rows)

        # Key behavior: after each page, save the cumulative results once.
        save_to_csv(all_rows, filename=csv_filename)

        page += 1
        time.sleep(sleep_sec)

    print(f"[INFO] Total crawled {len(all_rows)} Game log.")
    print(f"[INFO] The final data is stored in: {csv_filename}")
    print(f"[INFO] Error logs are stored in: {error_log_file}")
    return all_rows


if __name__ == "__main__":
    # Tip: you can set max_pages=1 for a quick smoke test.
    data = crawl_vgchartz_total_shipped(
        max_pages=None,
        sleep_sec=1.0,
        csv_filename=DEFAULT_CSV_FILENAME,
        error_log_file=ERROR_LOG_FILE,
    )
    print(f"[INFO] Operation completed, total number of records: {len(data)}")
