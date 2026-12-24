import pandas as pd
import streamlit as st

from app_pages.common import load_or_stop

svc = load_or_stop()

st.title("Customer risk")
st.caption(
    f"Model: {svc.model_name.replace('_', ' ')}, threshold {svc.threshold:.2f}. "
    f"Customers from the test set only ({len(svc.test)}), which the model never saw in training."
)

ranked = svc.test.sort_values("proba", ascending=False)
labels = {r.CustomerID: f"{r.CustomerID}  ·  risk {r.proba:.0%}" for r in ranked.itertuples()}
cid = st.selectbox(
    "Customer, riskiest first", ranked["CustomerID"], format_func=lambda c: labels[c]
)
res = svc.score(cid)

c1, c2, c3 = st.columns(3)
c1.metric("Churn risk", f"{res['risk']:.0%}")
c2.metric("Decision", "Contact" if res["flagged"] else "No contact")
c3.metric("Left in the data", "Yes" if res["churned"] else "No")

left, right = st.columns([3, 2])
with left:
    st.subheader("Main reasons")
    st.caption("SHAP values in log-odds. Positive raises the risk, negative lowers it.")
    r = res["reasons"].copy()
    r["Effect"] = ["raises risk" if v > 0 else "lowers risk" for v in r["shap"]]
    r["value"] = r["value"].astype(str)
    st.dataframe(
        r.rename(columns={"feature": "Feature", "value": "Value", "shap": "SHAP"}).style.format(
            {"SHAP": "{:+.2f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.bar_chart(pd.Series(r["shap"].values, index=r["feature"]), horizontal=True)
with right:
    st.subheader(f"Segment {res['segment']}: {res['segment_name']}")
    st.write(res["segment_description"])
    st.write(f"Churn rate in this segment (training set): {res['segment_churn_rate']:.0%}")
    st.subheader("Suggested action")
    st.write(res["action"] if res["flagged"] else "Below the threshold: no offer. " + res["action"])
