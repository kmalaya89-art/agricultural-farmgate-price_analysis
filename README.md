# Agricultural Commodity Farmgate Price Pattern Analysis

A six-module Streamlit dashboard prototype for exploring historical farmgate-price records for Agusan del Sur.

## Modules
1. Data Exploration
2. Data Mining Analysis (descriptive time-series measures, K-Means, Isolation Forest)
3. Interactive Visualization
4. Interpretation and Insights
5. Decision Support
6. Reporting

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload all contents of this project folder (not the ZIP file itself).
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Dataset
The included CSV is the supplied PSA OpenSTAT commercial-crops farmgate-price export. The loader skips the title and blank rows, uses semicolon delimiters, converts `..` to missing values, and reshapes monthly columns into long format. Annual summary columns are excluded from monthly analysis.

## Important scope note
The current application implements the methods described in the farmgate-price proposal: time-series descriptive analysis, K-Means clustering, and Isolation Forest anomaly detection. It does not claim to forecast future prices. Decision-support labels are screening suggestions and should be validated by relevant agricultural stakeholders.
