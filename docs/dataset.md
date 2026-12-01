# Dataset

## Source

**Walmart M5** (Kaggle, 2020): daily unit sales for 3,049 products in 10 US stores, from
2011 to 2016, with calendar events, SNAP (food-benefit) days and weekly prices.

This project uses **one store (CA_1)** and **one category (FOODS)**: 1,437 products. The
database keeps the full history; the agents use the last two years up to the forecast date.
The real sales after that date are kept aside for evaluation only.

**Dates are moved to 2026.** On loading, every M5 date is shifted forward by 522 whole weeks
(`data.date_shift_weeks` in `config/settings.yaml`), so the history ends on **2026-05-24**
(originally 2016-05-22) and the forecast covers 25-31 May 2026. Whole weeks keep weekdays,
weekly patterns and SNAP days correct; holidays land within a day or two of their real
dates. Set it to `0` for the original dates. The shift is applied when the database is
loaded, so after changing it run `python scripts/init_db.py --rebuild`.

| What is loaded | When |
|---|---|
| Full FOODS category from `data/raw/` | After `python scripts/init_db.py --download --source raw` |
| 12-product sample from `data/processed/` | Fresh clone, no download needed |

## Demo products

"Run all" uses 20 demo products (12 with the sample): 12 hand-picked ones with readable names (Bananas, Eggs,
Ground Beef, ...) chosen to cover steady, seasonal, slow and erratic sellers, plus 8 more
picked by sales profile.

M5 hides real product names (e.g. `FOODS_3_090`), so `data/reference/product_catalog.csv`
gives each code an **illustrative** name that fits its sales pattern. These names are made
up for readability.

## Cleaning

* Missing days are filled with zero sales and flagged.
* **Empty shelves vs no demand:** a run of 7+ zero-sales days on a product that usually
  sells 3+ units on the days it sells is treated as a likely stockout and left out of model training, because zero sales there
  doesn't mean zero demand.
* Each product gets a **data-quality score** (0-1); below 0.8 the Critic warns about it.

What the models use: ARIMA uses past daily sales with a weekly seasonal term. Prophet adds
yearly seasonality, M5 events as holidays, and SNAP days and price changes as extra inputs.

## How data is split

| Purpose | Data |
|---|---|
| Choosing a model | Rolling backtest over the last 4 weeks of history |
| Forecast evaluation | Real sales after each forecast date, never used for training |
| Inventory simulation | The last 56 days of history, replayed; the agents' settings come only from earlier data |

## Simulated inventory

M5 has no stock data, so `data/simulated/inventory_params.csv` holds **simulated,
reproducible** values for every product: on-hand stock, open orders, lead time (2-10 days),
pack size, minimum order and unit cost. They are labelled as simulated everywhere in the
app. Real values can be entered with `PUT /items/{id}/inventory`.
