# NIA Equipment Maintenance & Utilization Dashboard

Capstone 1 project: *Discovering Equipment Maintenance Patterns and Utilization in the National Irrigation Administration (NIA), Libertad del Sur Using Data Mining*.

A Streamlit decision support dashboard with six modules: Data Exploration, Data Mining Analysis (Apriori, K-means, Random Forest / Logistic Regression), Interactive Visualization, Interpretation, Decision Support, and Reporting.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Data
- Default: synthetic demo data (`data_utils.py`). It is NOT real NIA data.
- To use real records, choose **Upload CSV** in the sidebar. Required columns: `equipment_id, equipment_type, age_years, date, maintenance_type, component, operating_hours, fuel_liters, downtime_days, cost_php, site, days_since_last_service`.
- Do not commit real or personal data to GitHub (Data Privacy Act of 2012).

## Deploy (Streamlit Community Cloud)
Push to GitHub, then create a new app at share.streamlit.io pointing to `app.py`.
