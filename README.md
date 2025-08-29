# Customer Segmentation — Streamlit App

I built this Streamlit app to reproduce my notebook’s RFM-based segmentation on the Olist dataset. It applies the exact scaling pipeline and runs K-Means and DBSCAN on the scaled features..

## Run locally
```
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Cloud
1. Create a GitHub repo and add:
   - `streamlit_app.py`
   - `requirements.txt`
   - `.streamlit/config.toml` (optional theme)

2. In Streamlit Cloud: New app → pick repo → set **Main file path** to `streamlit_app.py` → Deploy.

3. In the app, upload the four CSVs: Orders, Order Items, Customers, Payments.
