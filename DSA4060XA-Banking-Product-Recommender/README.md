# Banking Product Recommender

**DSA4060XA Individual Recommender Systems Project · Claire Mwarari**

This project ranks five banking products that a customer may add in the next month. It uses real monthly customer records from the Santander Product Recommendation dataset and compares a popularity baseline, item-based collaborative filtering, customer-feature models, and a hybrid approach.

The repository includes a memory-safe Colab notebook, reusable Python code, saved results, unit tests, and an interactive Streamlit dashboard.

![Banking Product Recommender dashboard](images/prototype_dashboard.png)

## Contents

- [Quick start](#quick-start)
- [Dashboard guide](#dashboard-guide)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Run the Colab notebook](#run-the-colab-notebook)
- [Presentation](#presentation)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [References](#references)

## Quick start

The dashboard uses saved scores for 10,000 customers. The raw dataset is not needed to run it.

```bash
git clone <your-repository-url>
cd DSA4060XA-Banking-Product-Recommender
python -m pip install -r requirements.txt
streamlit run app/app.py
```

Open the local address printed by Streamlit, normally `http://localhost:8501`.

## Dashboard guide

### Recommendations

- Searches 10,000 saved customer profiles.
- Shows age, tenure, segment, current holdings, and the number of products held.
- Produces five ranked products with product codes and short explanations.
- Displays relative score bars. These bars compare each item with the top eligible score and are **not probabilities**.
- Exports the current recommendation list as CSV.

### Model comparison

- Plots a selectable ranking or beyond-accuracy metric.
- Shows the complete May 2016 test results table.
- Compares all four models for the selected customer, including the number of items shared with the Hybrid list.

### Data and model card

- Summarises the source data, modelling sample, and temporal evaluation.
- Separates historical association from product eligibility and financial suitability.
- Lists the privacy, fairness, consent, and review requirements for any real deployment.

The app reads precomputed arrays and does not download data or retrain models. Association examples in its explanations come from the 10,000 prototype profiles, not from a live customer database.

## Dataset

**Source:** [Santander Product Recommendation, Kaggle](https://www.kaggle.com/competitions/santander-product-recommendation/data)

The raw `train_ver2.csv` file covers January 2015 to May 2016. A free Kaggle account and acceptance of the competition rules are required. The data is pseudonymised, but it is not redistributed in this repository.

| Item | Value |
|---|---:|
| Raw monthly rows | 13,647,309 |
| Raw columns | 48 |
| Observation period | 17 months |
| Cleaned monthly rows | 5,048,060 |
| Cleaned customers | 297,190 |
| Retained or derived columns | 30 |
| Usable products | 16 |
| Customer-product sparsity | 84.01% |
| Modelling sample | 50,000 customers |
| Modelling seed | 42 |

### Cleaning steps

1. Remove duplicate customer-month keys, keeping the last record.
2. Keep active customers resident in Spain.
3. Retain customers with a complete 17-month history before the final age filter.
4. Remove rows missing sex, joining channel, customer segment, or province.
5. Fill product-flag gaps with zero and other remaining gaps with the column mode.
6. Keep customers aged 18 to 100.
7. Remove eight products with no owners in the filtered sample.
8. Create next-month product-addition labels from consecutive monthly snapshots.

EDA uses all cleaned rows. Modelling uses a fixed customer sample to control memory use. The catalogue contains 16 usable products, which is suitable for a small banking catalogue but below the project brief's general aim of 500 items.

## Method

### Prediction task

For customer `u` and product `i`, the target is whether the product is present in month `t` but absent in month `t-1`. Customer features and ownership from the earlier month are used for prediction. Products already owned are masked before ranking.

The customer-product matrix is represented by monthly binary ownership flags. Sparsity is the share of customer-month-product cells with no ownership:

```text
1 - 12,916,926 ownership interactions / 80,768,960 ownership cells = 84.01%
```

### Temporal evaluation

| Partition | Target months | Purpose |
|---|---|---|
| Training | Before April 2016 | Fit the initial models |
| Validation | April 2016 | Select the Hybrid weight |
| Final development | Through April 2016 | Refit the selected models |
| Test | May 2016 | Evaluate once on unseen future outcomes |

This order prevents future customer records from entering model fitting or weight selection. The final test contains 3,006 sampled customers with at least one product addition.

### Models

| Model | Scoring approach |
|---|---|
| Popularity | Ranks products by their share of additions in the development data |
| Item-based CF | Uses cosine similarity between product ownership vectors and the customer's current holdings |
| Customer-feature model | Fits one logistic regression per product using customer attributes and current ownership |
| Hybrid | Blends customer-feature and collaborative scores after row-wise min-max scaling |

The selected Hybrid score is:

```text
0.25 × normalised customer-feature score
+ 0.75 × normalised collaborative score
```

The weight was selected using validation NDCG@5. Customers with no history receive popularity scores. Rating error measures such as MAE and RMSE are not used because this is a binary top-five ranking task, not a rating-prediction task.

## Results

### May 2016 held-out test

| Model | Precision@5 | Recall@5 | NDCG@5 | MAP@5 | Coverage | Diversity | Novelty | Popularity share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity | **0.2412** | **0.9359** | **0.7762** | 0.7131 | 1.000 | 0.5669 | 3.3608 | 0.1275 |
| Item-based CF | 0.2253 | 0.8870 | 0.7169 | 0.6561 | 1.000 | 0.6744 | 4.4041 | 0.0928 |
| Customer-feature model | 0.2245 | 0.8938 | 0.6456 | 0.5580 | 1.000 | **0.7483** | **4.9140** | **0.0795** |
| Hybrid | 0.2331 | 0.9258 | 0.7727 | **0.7179** | 1.000 | 0.6903 | 4.4358 | 0.0906 |

**Reading the results:** Popularity leads Precision@5, Recall@5, and NDCG@5. Hybrid has the highest MAP@5 and gives better diversity and novelty than Popularity. The Customer-feature model has the widest product mix, but its ranking metrics are weaker. The Hybrid is retained as a balance between ranking quality and catalogue exposure, not as the best model on every measure.

### Metric meanings

- **Precision@5:** average share of the five recommendations that were added.
- **Recall@5:** average share of a customer's additions recovered in the list.
- **NDCG@5:** ranking quality with more credit for relevant products near the top.
- **MAP@5:** mean average precision across the ranked lists.
- **Coverage:** share of the 16 products recommended to at least one evaluated customer.
- **Diversity:** average `1 - cosine similarity` between products within each list.
- **Novelty:** average `-log2(product addition share)`, so less common products score higher.
- **Popularity share:** average development-period addition share among recommended products. Lower values indicate less dependence on common products.

The saved tables are in `outputs/model_comparison.csv` and `outputs/validation_metrics.csv`. Five-customer sample lists are in `outputs/sample_recommendations.csv`.

## Run the Colab notebook

Open [`notebooks/Banking_Product_Recommender_Colab.ipynb`](notebooks/Banking_Product_Recommender_Colab.ipynb) in Google Colab.

1. Download `train_ver2.csv.zip` from the official Kaggle competition page.
2. Select **Runtime → Run all**.
3. Upload the ZIP file when the data-access cell prompts for it. Extraction is not required.
4. Run the parts in order because later cells reuse functions and constants defined earlier.

No Kaggle API token is needed. The notebook reads the raw CSV in chunks, removes unused columns early, and compacts data types before combining the chunks. This avoids loading all 13.6 million wide rows into memory at once. The cleaning order and 50,000-customer modelling sample are unchanged.

For local Jupyter use, place the ZIP in `data/raw/` and change `DATA_FILE` in the data-access cell to that local path. For example, use `../data/raw/train_ver2.csv.zip` when Jupyter is running from the `notebooks/` directory.

## Presentation

The ten-slide deck covers the task, data preparation, models, EDA, ranking results, beyond-accuracy measures, dashboard, and responsible use. Its source is [`presentation/Banking_Product_Recommender_Presentation.pptd`](presentation/Banking_Product_Recommender_Presentation.pptd). Keep the accompanying `pages/` and `media/` folders with the main file when copying it.

## Project structure

```text
DSA4060XA-Banking-Product-Recommender/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── app.py
│   ├── demo_utils.py
│   ├── products.json
│   ├── prototype_customers.csv
│   └── prototype_scores.npz
├── data/
│   ├── raw/
│   └── cleaned/
├── images/
│   ├── prototype_dashboard.png
│   ├── prototype_model_comparison.png
│   └── analysis charts
├── notebooks/
│   └── Banking_Product_Recommender_Colab.ipynb
├── outputs/
│   ├── data_summary.json
│   ├── model_comparison.csv
│   ├── validation_metrics.csv
│   ├── sample_recommendations.csv
│   └── EDA tables
├── presentation/
│   ├── Banking_Product_Recommender_Presentation.pptd
│   ├── pages/
│   └── media/
├── src/
│   └── recommender.py
├── tests/
│   ├── test_prototype.py
│   └── test_recommender.py
├── .gitignore
├── requirements.txt
└── README.md
```

The empty `data/` folders are placeholders only. Raw data, cleaned data, credentials, caches, and local secrets are excluded by `.gitignore`.

## Testing

Install the dependencies, then run:

```bash
python -m pytest -q
```

The tests cover duplicate handling, temporal splitting, owned-product masking, score scaling, association-based explanations, cold-start recommendations, and customer-level model comparison.

The dashboard was also checked in Chromium at desktop and mobile sizes. The checks covered model switching, the new-customer fallback, CSV download, sidebar access, horizontal overflow, and browser console messages.

## Limitations and responsible use

- The records end in May 2016. Current products and customer behaviour may differ.
- The cleaned catalogue has only 16 products.
- The modelling results come from a fixed sample, not every cleaned customer.
- Historical associations do not establish eligibility, affordability, or financial suitability.
- Age, sex, income, province, and customer segment require privacy and fairness review.
- A real service would need customer consent, eligibility rules, group-level outcome testing, monitoring, and a way to question or reject offers.
- Pseudonymised customer records must not be used for re-identification.

This prototype is for education and demonstration. It is not financial advice.

## References

- Kaggle. (2016). [Santander Product Recommendation](https://www.kaggle.com/competitions/santander-product-recommendation).
- Pedregosa et al. (2011). [Scikit-learn: Machine learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). *Journal of Machine Learning Research, 12*, 2825–2830.
- McKinney, W. (2010). [Data structures for statistical computing in Python](https://doi.org/10.25080/Majora-92bf1922-00a). *Proceedings of the 9th Python in Science Conference*, 56–61.
- Hunter, J. D. (2007). [Matplotlib: A 2D graphics environment](https://doi.org/10.1109/MCSE.2007.55). *Computing in Science & Engineering, 9*(3), 90–95.
- Streamlit. [Streamlit documentation](https://docs.streamlit.io/).

External libraries and the Santander dataset are acknowledged above. All project modelling and demonstration code is included for review and reproduction.
