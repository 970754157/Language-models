# VGChartz Data Crawling / Cleaning / Text Analysis

This project consists of four main script modules:

- `Crawling_data/`: Crawl game list details from VGChartz (including Total Shipped) and generate `VG_Sales_All.csv` / `games_total_shipped_full.csv`
- `Data_cleansing/`: Merge `Total Shipped` into `VG_Sales_All.csv` and generate `VG_Sales_All_with_shipped.csv`
- `Text_analysis/`: Platform keyword stats (frequency/distinctiveness) and LDA topic analysis based on `Summary` + `Platform`
- `Sales_Volume_Word_Cloud_Distribution/`: Bucket by high/low shipped and generate “distinctive word clouds” + word frequency tables


## Requirements

- Windows + PowerShell
- Python 3.10+

## Create a virtual environment

```powershell
python -m venv .venv
```

## Activate the virtual environment

### Windows
```powershell
.\.venv\Scripts\activate
```

### macOS / Linux
```bash
source .venv/bin/activate
```

## Install dependencies
```powershell
python -m pip install -U pip
python -m pip install pandas numpy matplotlib scikit-learn requests beautifulsoup4 lxml wordcloud
```


## End-to-end workflow

### 1) Crawl the VGChartz game database (with Summary)

Script: `Crawling_data/vgchartzfull.py`

- Crawls page by page and writes per-page backups in the same folder: `vgsales_backup_page_*.csv`
- Merges backups into: `Crawling_data/VG_Sales_All.csv`
- Supports resume by scanning existing backup files (`startpage`)

Run:

```powershell
.\Crawling_data\vgchartzfull.py
```

Notes / common issues:

- This script requires network access. The target site may rate-limit/block scraping; the script already uses `User-Agent` and `sleep`, but failures can still happen.
- To start from scratch, delete `Crawling_data/vgsales_backup_page_*.csv` and run again.

### 2) Crawl the Total Shipped list

Script: `Crawling_data/total_shipped.py`

Outputs (under `Crawling_data/`):

- `games_total_shipped_full.csv`
- `vgchartz_errors.txt`

Run:

```powershell
.\Crawling_data\total_shipped.py
```

### 3) Merge shipped data (data cleaning)

Script: `Data_cleansing/process_data.py`

Inputs (expected in the same folder by default):

- `Data_cleansing/VG_Sales_All.csv`
- `Data_cleansing/games_total_shipped_full.csv`

Output (same folder):

- `Data_cleansing/VG_Sales_All_with_shipped.csv`

Run:

```powershell
.\Data_cleansing\process_data.py
```


### 4) Platform keyword statistics (frequency / distinctiveness)

Scripts:

- `Text_analysis/platform_keyword_frequency_counts.py`: top unigrams/bigrams per platform by raw frequency
- `Text_analysis/platform_keyword_frequency.py`: more “distinctive” terms per platform (log-odds vs others)

Input: `data/VG_Sales_All.csv` (must include `Summary` and `Platform` columns)

Outputs (written to `Text_analysis/`):

- `platform_keyword_top_counts.csv` / `platform_keyword_top_counts.png`
- `platform_keyword_top_distinct.csv` / `platform_keyword_top_distinct.png`

Run:

```powershell
.\Text_analysis\platform_keyword_frequency_counts.py
.\Text_analysis\platform_keyword_frequency.py
```

### 5) LDA topic analysis (global topics + platform distribution/correlation)

Script: `Text_analysis/LDA/platform_LDA_ana.py`

Input: `data/VG_Sales_All.csv`

Outputs (written to `Text_analysis/LDA/`, including CSV and PDF/PNG figures):

- `lda_topic_top_words.csv`
- `lda_topic_auto_labels.csv`
- `platform_topic_distribution.csv`
- `platform_top_topics.csv`
- `platform_platform_correlation.csv`
- multiple `fig_*.pdf` / `fig_*.png`

Run:

```powershell
.\Text_analysis\LDA\platform_LDA_ana.py
```


### 6) High/low shipped word clouds (distinctive words)

Script: `Sales_Volume_Word_Cloud_Distribution/total_shipped_keywords_ana.py`

Input: `data/VG_Sales_All_with_shipped.csv`

Outputs (written to `Sales_Volume_Word_Cloud_Distribution/`):

- `total_shipped_wordfreq.csv` (includes high/low term frequencies, relative-frequency deltas, and “common top words” flags)
- `wordcloud_total_shipped_high.png`
- `wordcloud_total_shipped_low.png`
- `wordcloud_total_shipped_compare.png`

Run:

```powershell
.\Sales_Volume_Word_Cloud_Distribution\total_shipped_keywords_ana.py
```
