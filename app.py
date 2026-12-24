"""Streamlit app. Run `python -m churn run` first, then `streamlit run app.py`."""

import streamlit as st

st.set_page_config(page_title="Churn Analytica", layout="wide")

pages = [
    st.Page("app_pages/customer.py", title="Customer risk", default=True),
    st.Page("app_pages/threshold.py", title="Threshold and cost"),
]
st.navigation(pages).run()
