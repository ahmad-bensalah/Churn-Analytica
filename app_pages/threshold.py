import streamlit as st

from app_pages.common import load_or_stop
from churn import evaluate

svc = load_or_stop()
test = svc.test

st.title("Threshold and cost")
st.caption(
    f"Test set, {len(test)} customers, {int(test['churn'].sum())} churners. "
    "The costs start at the values in config.yaml; they are assumptions."
)

c1, c2, c3 = st.columns(3)
offer = c1.number_input("Cost of one offer (USD)", 0.0, 1000.0, float(svc.costs["offer_cost"]))
value = c2.number_input(
    "Value lost per churner (USD)", 0.0, 10000.0, float(svc.costs["value_lost"])
)
save = c3.slider("Share of contacted churners kept", 0.0, 1.0, float(svc.costs["save_rate"]))
costs = {"offer_cost": offer, "value_lost": value, "save_rate": save}

t = st.slider("Decision threshold", 0.01, 0.99, float(svc.threshold), 0.01)
m = evaluate.threshold_metrics(test["churn"], test["proba"], t)
flag = test["proba"] >= t
tp = int((flag & (test["churn"] == 1)).sum())
fp = int((flag & (test["churn"] == 0)).sum())
fn = int((~flag & (test["churn"] == 1)).sum())
net = evaluate.profit(test["churn"], test["proba"], t, costs) * len(test)

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Customers contacted ({m['contacted_share']:.0%})", f"{int(flag.sum())}")
k2.metric(f"Churners caught (recall {m['recall']:.0%})", f"{tp}")
k3.metric(f"Wasted offers (precision {m['precision']:.0%})", f"{fp}")
k4.metric(f"Net value ({fn} churners missed)", f"{net:,.0f} USD")

st.write(
    f"Offers cost {offer * flag.sum():,.0f} USD. Kept churners are worth "
    f"{tp * save * value:,.0f} USD. Net: {net:,.0f} USD, against 0 for doing nothing."
)

curve = evaluate.profit_curve(test["churn"], test["proba"], costs)
curve["net value (USD)"] = curve["profit"] * len(test)
best = curve.loc[curve["profit"].idxmax()]
st.subheader("Net value by threshold")
st.line_chart(curve.set_index("threshold")["net value (USD)"])
st.caption(
    f"With these costs the best threshold on the test set is {best['threshold']:.2f} "
    f"({best['net value (USD)']:,.0f} USD). The pipeline chose {svc.threshold:.2f} on the "
    "training folds, before looking at the test set."
)
