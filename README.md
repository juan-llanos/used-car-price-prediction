# Used Vehicle Price Prediction (Colombia)

**[Try the live app](https://used-car-price-colombia.streamlit.app)**: estimate the asking price of a used car or motorcycle in Colombia (interface in Spanish).

What is a used car or motorcycle worth in Colombia, and what drives that price? This project answers both questions with data I collected myself by scraping two of the country's largest vehicle marketplaces, then cleaning it, modeling it and explaining the models.

## Summary

- **Data:** 37,899 listings scraped from Carroya and Vendetunave on October 1, 2026. After cleaning, 32,802 cars and 2,429 motorcycles.
- **Model:** LightGBM on the log of the price, chosen over a median baseline, Ridge, Lasso and Random Forest through 5-fold cross-validation.
- **Accuracy on the test set:** for cars, a typical error of 10.0% of the price, and half the predictions within 6.6%. For motorcycles, 17.0% and 11.3%.
- **What drives price:** for cars, brand and model weigh about as much as age and mileage combined. A car loses about 12% of its value by its fifth year and 31% by its tenth. For motorcycles, engine size alone accounts for half of what the model uses.

## The questions

1. Can a model predict the asking price of a used vehicle in Colombia from what a listing says about it?
2. Which factors raise or lower that price, and by how much?
3. Do cars and motorcycles follow the same logic?

## Data

I built the dataset by scraping. There was no recent, complete public dataset for the Colombian market, and collecting the data was part of the point.

| Source | Cars | Motorcycles | How the data was collected |
|---|---|---|---|
| Carroya | 19,054 | 1,684 | The site's internal listings API, found through the browser's developer tools |
| Vendetunave | 16,209 | 952 | JSON embedded in each results page (`__NEXT_DATA__`) |

The target is the **asking price**, the price a seller publishes, which isn't necessarily the price a vehicle sells for.

### How the scraping was done

- **robots.txt first.** I checked nine candidate sites (13 site and vehicle-type combinations) against their `robots.txt`, following the current standard (RFC 9309), wildcard rules included. A first version of that check ignored wildcards and let me crawl catalog pages that Usados Renting's `robots.txt` disallows; notebook 01 documents the mistake and the fix.
- **Terms of use.** I read the terms of every site I collected data from. Two of them, Autocosmos and Usados Renting Colombia, prohibit reproducing or extracting their content, so I dropped them and deleted the data already collected from them. The full screening is documented in notebook 01.
- **A polite crawler.** A randomized pause between requests to each site, longer where `robots.txt` asks for it, backoff when a server signals overload, and a local cache so no page is requested twice.
- **No personal data.** Seller names, phone numbers, emails, addresses and seller ids are removed before anything is written to disk, in line with Colombia's data protection law (Ley 1581 de 2012).
- **No redistribution.** The scraped data isn't published in this repository. [`data/README.md`](data/README.md) explains how to regenerate it.

## Approach

| Notebook | What it does |
|---|---|
| [`01_data_acquisition`](notebooks/01_data_acquisition.ipynb) | Screens the sources, scrapes Carroya and Vendetunave, and maps both onto one schema with English column names |
| [`02_eda_and_cleaning`](notebooks/02_eda_and_cleaning.ipynb) | Normalizes labels, removes new vehicles, off-road quads and impossible values with documented limits, deduplicates listings across sources and explores the clean data |
| [`03_feature_engineering`](notebooks/03_feature_engineering.ipynb) | Builds row-level features (age, mileage per year, flags read from the descriptions) and splits each table 80/20, stratified by price |
| [`04_modeling_and_evaluation`](notebooks/04_modeling_and_evaluation.ipynb) | Compares five models with cross-validation, tunes LightGBM, evaluates once on the test set and analyzes the residuals |
| [`05_interpretability_shap`](notebooks/05_interpretability_shap.ipynb) | Explains the models with permutation importance and SHAP values, and turns them into business answers |

A few decisions shaped the results:

- **Log of the price as the target.** Car prices are heavily skewed (skewness of 6.4, down to 0.4 after the log), and depreciation works in percentages: a year of age takes a similar share off a cheap car and an expensive one.
- **No leakage.** Everything that learns from the data (imputation, encoding, scaling) lives inside a scikit-learn pipeline that is refit on each training fold. The 972 brand-model combinations get target encoding with internal cross-fitting, so a listing's own price never enters its encoding.
- **One test set, used once.** Model selection and tuning happen with cross-validation on the training set. The test set only appears at the end.
- **Checking numbers that look wrong.** During cleaning, 4,734 car engine sizes first looked unusable. Looking at them showed two unit errors (2.0 liters written as "20", and 3,000 cc written as "3,000,000"), and correcting them recovered 3,005 values.

## Results

### Model comparison (5-fold cross-validation, MAPE)

| Model | Cars | Motorcycles |
|---|---|---|
| Median baseline | 59.8% | 71.0% |
| Ridge | 16.6% | 29.0% |
| Lasso | 16.7% | 28.8% |
| Random Forest | 10.8% | 17.5% |
| LightGBM | 10.4% | 18.6% |
| **LightGBM (tuned)** | **10.2%** | **17.4%** |

The tree models beat the linear ones by a wide margin, a sign that interactions matter: a kilometer costs more on a luxury SUV than on a city car.

### Test set

| | MAPE | Median error | MAE | R² (log) |
|---|---|---|---|---|
| Cars | 10.0% | 6.6% | 10.4 M COP | 0.956 |
| Motorcycles | 17.0% | 11.3% | 4.1 M COP | 0.937 |

The test results match the cross-validated ones, so the model selection didn't overfit. For cars, the median error stays between 5.8% and 8.3% across all price deciles.

![Predicted vs actual price for cars](outputs/figures/04_cars_residuals.png)

## What drives the price

![SHAP summary for cars](outputs/figures/05_cars_shap_summary.png)

**Age and mileage.** Relative to a one-year-old car with everything else equal, a car is worth 12% less at five years, 31% less at ten and 53% less at fifteen or more. Mileage adds its own discount on top: 16% for 50,000 to 80,000 km and 36% above 200,000 km, compared with a car under 20,000 km. Most of that discount happens in the first 100,000 km.

![How age, mileage and engine size affect car prices](outputs/figures/05_cars_dependence.png)

**Brand and model.** Together they separate the car market more than any other feature. Toyota sits 84% above the average listing, mostly through the Prado, Land Cruiser and Hilux, followed by Mercedes-Benz (+57%) and BMW (+50%). Chevrolet and Renault sit about 30% below.

**Other features.** Diesel cars are priced about 16% above average, which partly reflects the 4x4 pickups and SUVs that use it. An automatic gearbox is worth about 6 points over a manual. Armored cars carry a 9% premium in the model, probably an underestimate: Carroya almost never fills in the armored flag, so nearly every armored car the model learned from is a Vendetunave listing, and Carroya's armored cars count as not armored. Dealers ask only 1.4% more than private sellers.

**Source.** Vendetunave's listings are 29% to 63% more expensive than Carroya's for cars of similar model year. Once the model accounts for what each car is, the site shifts the price by about 1.5 points, counting `source` together with the seller type and body type that Vendetunave leaves blank (which also stand for the site). Most of the gap comes from what each site lists, though that is an association: the model can't say what the same car would fetch on the other site.

**Cars and motorcycles price different things.**

![Share of SHAP importance, cars vs motorcycles](outputs/figures/05_shap_share_cars_vs_motorcycles.png)

For cars, brand and model (39% of the SHAP importance) and age and mileage (34%) carry most of the weight. For motorcycles, engine size alone takes 51%: a 100 cc commuter and a 1,000 cc touring bike are different products. Once engine size is accounted for, motorcycles depreciate with age much like cars, losing about 14% by year five and 25% by year ten, on a noisier curve than the one for cars given the smaller sample.

## Interactive app

The final models are served in a [small Streamlit app](https://used-car-price-colombia.streamlit.app): pick a car or motorcycle, fill in its details and get the estimated asking price, a typical error range taken from the test set and a chart of what pushes that particular price up or down (LightGBM's own SHAP values, summed back to the 17 input features). The interface is in Spanish, for the Colombian buyers and sellers it is meant for.

![App screenshot](outputs/figures/app_screenshot.png)

The app rebuilds the features with the same rules as notebook 03 (`app/predictor.py`), and `tests/test_predictor.py` checks those rules and a few sanity properties of the trained models, such as an older, more driven car never coming out more expensive than a newer one with everything else equal. Locally, where `data/processed/` exists, they also check that the constants copied from the notebooks (reported test metrics, snapshot year, feature order) still match the saved models and data, so retraining can't leave the app showing stale numbers. GitHub Actions runs the tests on every push and skips those local checks.

## Limitations

- **Asking prices, not transaction prices.** The models predict what sellers ask, which can differ from what buyers pay.
- **One snapshot.** All the data was downloaded on a single day, October 1, 2026. Prices and inventories change, and rerunning the scraper will give a slightly different dataset.
- **Two marketplaces.** The data reflects who publishes on these sites. Some fields (seller type, version, color, body type) are only published by Carroya.
- **A small motorcycle sample.** 2,429 listings are enough for a useful model but leave the motorcycle results noisier than the car ones.
- **A few impossible mileages left in.** Cleaning drops vehicles with too few kilometers for their age but not with too many: nine cars and one motorcycle imply more than 100,000 km a year (one is a 2026 car listed with 600,000 km). They are 0.03% of the cars and were kept; notebook 03 discusses them.
- **Associations, not causes.** SHAP values describe what the models learned. A feature can carry the price of something correlated with it, as diesel does with 4x4 vehicles.
- **Near-duplicates between train and test.** Exact duplicates were removed, but a vehicle republished with a slightly different price can still appear in both sets. I measured it on the test set: 7.9% of the cars (3.5% of the motorcycles) have a twin in the training set, meaning the same brand-model, age and mileage with a price within 10%. The error on those cars is 5.8%, against 10.4% on the rest, so without them the car MAPE would be about 10.4% instead of 10.0%. For motorcycles the effect is smaller, about 17.3% instead of 17.0%. The test scores are slightly optimistic, by roughly that much.

## Possible next steps

- Widen the LightGBM search toward more trees and stronger regularization, which both searches preferred.
- Predict a price range with quantile regression, more useful to a seller than a single number.
- Scrape again every few months to see how prices move over time.
- Extract features from the free-text version field (trim levels, 4x4, turbo).

## Project structure

```
├── data/
│   ├── raw/              # scraped data and cache (not versioned)
│   ├── processed/        # clean tables and train/test splits (not versioned)
│   └── README.md         # how to regenerate the data
├── .github/workflows/     # runs the tests on every push
├── app/
│   ├── streamlit_app.py  # interface
│   ├── predictor.py      # feature rules, prediction and explanation
│   └── requirements.txt  # pinned versions for the deployed app
├── models/               # final pipelines used by the app (other models are not versioned)
├── notebooks/
│   ├── 01_data_acquisition.ipynb
│   ├── 02_eda_and_cleaning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling_and_evaluation.ipynb
│   └── 05_interpretability_shap.ipynb
├── outputs/
│   ├── figures/          # all figures from notebooks 02, 04 and 05
│   ├── cv_results.csv
│   └── shap_category_effects.csv
├── tests/
│   └── test_predictor.py
├── .gitignore
├── LICENSE
├── README.md
├── packages.txt          # system library LightGBM needs on Streamlit Community Cloud
├── pyproject.toml        # pytest settings
└── requirements.txt      # pinned versions for the notebooks, the app and the tests
```

## How to reproduce

```bash
conda create -n used_car_env python=3.12 -y
conda activate used_car_env
pip install -r requirements.txt
```

Then run the notebooks in order from the `notebooks/` folder. Notebook 01 scrapes the data and takes about an hour and a half the first time, since it waits between requests; every page is cached, so later runs take a couple of minutes. The other notebooks take from a few seconds (03) to about five minutes (04).

Since the listings change constantly, a new scrape will produce a slightly different dataset and slightly different numbers from the ones reported here.

If the figures saved in `outputs/figures` come out with a black background and unreadable text, VS Code is applying its editor theme to matplotlib. Open the settings (`Ctrl + ,`), search for `jupyter.themeMatplotlibPlots`, turn it off and restart the kernel.

To run the app locally, from the project root:

```bash
streamlit run app/streamlit_app.py
```

And the tests with `pytest`.

## License

Code under the MIT License (see `LICENSE`). The listings were collected from Carroya and Vendetunave after reviewing their terms of use. They belong to those sites and to the people who published them, so neither the raw nor the processed data is included in this repository; notebook 01 collects them again.

## Author

**Juan Llanos** · [GitHub](https://github.com/juan-llanos)
