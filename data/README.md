# Data

The data in this project was scraped from two Colombian vehicle marketplaces, Carroya and Vendetunave, on October 1, 2026. None of it is included in the repository.

## Why the data isn't published

- **Terms of use.** Carroya allows its content to be used for personal, non-commercial purposes and forbids distributing it. Publishing the scraped listings here would go against that.
- **Privacy.** Seller names, contacts and ids were removed before anything was saved, but listing descriptions are free text written by private sellers. Keeping that text off a public repository is the safer choice.

The code to regenerate everything is in the notebooks.

## How to regenerate it

Run the notebooks in order from the `notebooks/` folder, with the environment from `requirements.txt` installed:

| Notebook | Creates | First run |
|---|---|---|
| `01_data_acquisition` | everything in `data/raw/` | about an hour and a half |
| `02_eda_and_cleaning` | `cars_clean.parquet`, `motorcycles_clean.parquet` | under a minute |
| `03_feature_engineering` | the train/test splits and `feature_spec.json` | a few seconds |

Notebook 01 waits between 1.5 and 3 seconds between requests to each site, which is why the first run is slow. Every response is cached, so later runs read from disk and take a couple of minutes. Before collecting anything, the notebook checks each site's `robots.txt`, wildcard rules included (RFC 9309), and stops if a page isn't allowed.

Marketplace inventories change every day, so a new scrape will produce a different dataset from the one behind the results in the main README. The numbers should be close, not identical.

## What ends up in this folder

```
data/
├── raw/
│   ├── api/                              # Carroya API responses, one JSON per page (personal data removed)
│   ├── vendetunave/                      # Vendetunave results pages, one JSON per page (personal data removed)
│   ├── html/                             # cached pages: sitemaps and Carroya's results page
│   ├── fetch_log.jsonl                   # every page downloaded into the cache: URL, status and timestamp (also lists the pages fetched from the two dropped sources, whose content was deleted)
│   ├── carroya_cars_raw.csv              # one table per source and vehicle type, original field names
│   ├── carroya_motorcycles_raw.csv
│   ├── vendetunave_cars_raw.csv
│   ├── vendetunave_motorcycles_raw.csv
│   ├── cars_all_sources.csv              # both sources on one schema, English column names
│   └── motorcycles_all_sources.csv
└── processed/
    ├── cars_clean.parquet                # after cleaning and deduplication (notebook 02)
    ├── motorcycles_clean.parquet
    ├── cars_train.parquet                # 80/20 split stratified by price (notebook 03)
    ├── cars_test.parquet
    ├── motorcycles_train.parquet
    ├── motorcycles_test.parquet
    └── feature_spec.json                 # feature groups and target used by notebooks 04 and 05
```

Each CSV in `raw/` also has a `.jsonl` copy with the same content. The raw tables keep each site's original field names, in Spanish; the combined tables use the schema below.

## Schema of the combined tables

`cars_all_sources.csv` and `motorcycles_all_sources.csv`, one row per listing:

| Column | Description |
|---|---|
| `source` | `carroya` or `vendetunave` |
| `vehicle` | `car` or `motorcycle` |
| `listing_id` | the listing's id on its source site |
| `title` | listing title |
| `brand`, `model` | as written by the source |
| `version` | trim or version (Carroya only) |
| `year` | model year |
| `price` | asking price in Colombian pesos |
| `mileage_km` | mileage in kilometers |
| `engine_cc` | engine displacement in cc |
| `transmission`, `fuel`, `color` | as written by the source (`color` is Carroya only) |
| `city`, `department` | location of the listing |
| `body_type` | body type (Carroya only) |
| `seller_type` | dealer or private seller (Carroya only) |
| `condition` | new or used, as declared by the seller |
| `armored` | True if the vehicle is armored |
| `description` | free-text description, with emails and phone numbers masked |
| `snapshot_date` | date the results page holding the listing was downloaded (UTC), from `fetch_log.jsonl` |

Labels are normalized, and impossible values removed, in notebook 02.

## Sizes from the October 2026 run

| Table | Cars | Motorcycles |
|---|---|---|
| Combined raw tables | 35,263 | 2,636 |
| After cleaning | 32,802 | 2,429 |
| Train / test | 26,241 / 6,561 | 1,943 / 486 |
