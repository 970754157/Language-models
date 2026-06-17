from bs4 import BeautifulSoup
import urllib.request
import time
import glob
import re
import os
import pandas as pd
import numpy as np

# ================= Configuration =================
# Check backup files to determine the starting page index.
startfiles = glob.glob('./vgsales_backup_*.csv')
startpage = 0
for file in startfiles:
    # Extract the page number from the filename.
    pagenum = int(re.findall(r'[0-9]+', file)[0])
    if pagenum > startpage:
        startpage = pagenum
startpage += 1
# =========================================

def fetch_data_from_vgchartz(pages=65, max_retries=5, retry_delay=5):
    rec_count = 0
    records = []
    
    # Base URL configuration
    urlhead = 'http://www.vgchartz.com/gamedb/?page='
    urltail = '&console=&region=All&developer=&publisher=&genre=&boxart=Both&ownership=Both'
    urltail += '&results=1000&order=Sales&showtotalsales=0&showtotalsales=1&showpublisher=0'
    urltail += '&showpublisher=1&showvgchartzscore=0&shownasales=1&showdeveloper=1&showcriticscore=1'
    urltail += '&showpalsales=0&showpalsales=1&showreleasedate=1&showuserscore=1&showjapansales=1'
    urltail += '&showlastupdate=0&showothersales=1&showgenre=1&sort=GL'

    for page in range(startpage, pages):
        try:
            surl = urlhead + str(page) + urltail
            
            # Add a User-Agent header to reduce the chance of 403 Forbidden.
            req = urllib.request.Request(
                surl, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
            )
            r = urllib.request.urlopen(req).read()
            soup = BeautifulSoup(r, features="lxml")
            print(f"------------------ Processing Page: {page} ------------------")

            # Extract game links from the list page.
            # Note: slicing [10:] follows the original logic to avoid navigation links.
            game_tags = list(filter(
                lambda x: 'href' in x.attrs and x.attrs['href'].startswith('https://www.vgchartz.com/game/'),
                soup.find_all("a")[10:]
            ))
            
            for tag in game_tags:
                retries = 0
                while retries < max_retries:
                    try:
                        # Fetch data for a single game.
                        game_data = fetch_game_data(tag)
                        if game_data: # Ensure the record is not empty.
                            records.append(game_data)
                            rec_count += 1
                            print(f"Record {rec_count}: {game_data['Name']}")
                        
                        time.sleep(0.6)  # Avoid sending requests too fast.
                        break
                    except Exception as e:
                        print(f"Error fetching data for game {tag.string}: {str(e)}")
                        print(f"Retrying game {tag.string}...")
                        retries += 1
                        time.sleep(retry_delay)

                if retries == max_retries:
                    print(f"Max retries exceeded for game {tag.string}. Skipping...")

            # Save a backup CSV for each page.
            df = pd.DataFrame(records)
            df.to_csv(f"vgsales_backup_page_{page}.csv", sep=",", encoding='utf-8', index=False)
            print(f"Page {page} saved.")
            df = None
            records = [] # Clear in-memory buffer.

        except Exception as e:
            print(f"Error while scraping page {page}: {e}")
            continue

    print(f"Total records processed: {rec_count}")
    return records


def fetch_game_data(tag):
    # 1) Parse basic information from the list page (Rank, Name, Platform, Publisher, Developer, Sales...)
    data = tag.parent.parent.find_all('td')
    platform_finder = data[3].find('img').attrs['alt']
    url_to_game = tag.attrs['href']
    
    # Initialize the record dict.
    record = {
        'Rank': np.int32(data[0].string),
        'Name': " ".join(tag.string.split()),
        'Platform': platform_finder,
        'Publisher': data[4].string,
        'Developer': data[5].string,
        'Critic_Score': float(data[6].string) if not data[6].string.startswith("N/A") else np.nan,
        'User_Score': float(data[7].string) if not data[7].string.startswith("N/A") else np.nan,
        'Global_Sales': float(data[8].string[:-1]) if not data[8].string.startswith("N/A") else np.nan,
        'NA_Sales': float(data[9].string[:-1]) if not data[9].string.startswith("N/A") else np.nan,
        'PAL_Sales': float(data[10].string[:-1]) if not data[10].string.startswith("N/A") else np.nan,
        'JP_Sales': float(data[11].string[:-1]) if not data[11].string.startswith("N/A") else np.nan,
        'Other_Sales': float(data[12].string[:-1]) if not data[12].string.startswith("N/A") else np.nan,
    }

    # Parse release year.
    release_year = data[13].string.split()[-1]
    if release_year.startswith('N/A'):
        record['Year'] = 'N/A'
    else:
        if int(release_year) >= 70:
            year_to_add = np.int32("19" + release_year)
        else:
            year_to_add = np.int32("20" + release_year)
        record['Year'] = year_to_add

    # 2) Request the detail page (only once!).
    try:
        req = urllib.request.Request(
            url_to_game, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        )
        site_raw = urllib.request.urlopen(req).read()
        detail_soup = BeautifulSoup(site_raw, "html.parser")
    except Exception as e:
        print(f"Failed to load detail page: {url_to_game} Error: {e}")
        # If the detail page fails to load, fill defaults and return.
        record['All_Platforms'] = ''
        record['All_Games'] = ''
        record['Genre'] = 'N/A'
        record['Summary'] = 'N/A'
        return record

    # === A) Parse Genre ===
    genre_tag = detail_soup.find("div", {"id": "gameGenInfoBox"}).find('h2', string='Genre')
    record['Genre'] = genre_tag.next_sibling.string if genre_tag else "N/A"

    # === B) Parse Summary (new) ===
    summary_div = detail_soup.find("div", {"id": "gameBody"})
    if summary_div:
        # Use separator=' ' to keep spaces between paragraphs.
        record['Summary'] = summary_div.get_text(separator=' ', strip=True)
    else:
        record['Summary'] = "N/A"

    # === C) Parse detailed platform info (keep original logic) ===
    platforms = None
    gamesinseries = None
    all_platforms = ''
    all_games = ''

    if platform_finder == 'All':
        summary_info_box = detail_soup.find('div', {'id': 'gameBody'})
        if summary_info_box:
            # Try extracting from the summary text.
            # Note: since we already extracted text above, we re-fetch here for simpler regex matching,
            # keeping the original structure intact.
            summary_info_tag = summary_info_box.find_next('p')
            sumstr = summary_info_tag.get_text(strip=True) if summary_info_tag else ""
            consoles = re.findall(r'.+released on (.*)\.', sumstr)
            
            if not consoles: # If not found in Summary, look under Other Versions.
                console_info_box = detail_soup.find('div', {'id': 'gameGenInfoBox'})
                if console_info_box:
                    console_info_heading = console_info_box.find('h2', string='Other Versions')
                    if console_info_heading:
                        console_info_tags = console_info_heading.find_next('p').find_all('a')
                        for console in console_info_tags:
                            c_text = console.get_text(strip=True)
                            if platforms is None:
                                platforms = c_text
                            else:
                                platforms = platforms + '|' + c_text
                        all_platforms = platforms
            else:
                consoles = consoles[0].replace(' and', '').replace(', ', '|')
                all_platforms = consoles
    
    elif platform_finder == 'Series':
        summary_info_box = detail_soup.find('div', {'id': 'gameBody'})
        if summary_info_box:
            series_game_tags = summary_info_box.find_all('li')
            for game in series_game_tags:
                gametag = game.find_all('a')
                if not gametag:
                    game_name = game.get_text(strip=True)
                else:
                    game_name = gametag[0].get_text(strip=True)
                
                if gamesinseries is None:
                    gamesinseries = game_name
                else:
                    gamesinseries = gamesinseries + '|' + game_name
            all_games = gamesinseries

    record['All_Platforms'] = all_platforms if all_platforms else ''
    record['All_Games'] = all_games if all_games else ''

    return record

def main():
    # 1) Crawl data
    print("Starting scraping...")
    fetch_data_from_vgchartz() 
    
    # 2) Merge backup files
    print("Merging files...")
    files = glob.glob('./vgsales_backup_*.csv')
    # Sort by the numeric part in the filename.
    files.sort(key=lambda fname: int(''.join(filter(str.isdigit, fname))))
    
    dframe_lst = []
    for file in files:
        try:
            dframe = pd.read_csv(file)
            dframe_lst.append(dframe)
        except Exception as e:
            print(f"Error reading backup file {file}: {e}")
    
    # Remove the old consolidated output file if it exists.
    if os.path.exists('VG_Sales_All.csv'):
        os.remove('VG_Sales_All.csv')
    
    if dframe_lst:
        full_dframe = pd.concat(dframe_lst, ignore_index=True)
        full_dframe.to_csv('VG_Sales_All.csv', sep=',', encoding='utf-8', index=False)
        print("Done! Saved to VG_Sales_All.csv")
    else:
        print("No data found to merge.")

if __name__ == "__main__":
    main()
