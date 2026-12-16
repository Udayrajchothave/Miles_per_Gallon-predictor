import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from model import train

st.set_page_config(page_title="Car mileage predictor", page_icon="⛽")


@st.cache_resource
def load():
    return train()


r = load()
df, model = r["data"], r["model"]
low, high = int(df["horsepower"].min()), int(df["horsepower"].max())

st.title("Car mileage predictor")
st.write("Estimate the fuel efficiency of a 1970s or 80s car from its engine power.")

hp = st.slider("Engine power (horsepower)", low, high, 100)
mpg = float(model.predict(pd.DataFrame({"horsepower": [hp]}))[0])

a, b = st.columns(2)
a.metric("Miles per gallon", f"{mpg:.1f}")
b.metric("Kilometres per litre", f"{mpg * 0.425144:.1f}")

x = pd.DataFrame({"horsepower": np.linspace(low, high, 300)})
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(df["horsepower"], df["mpg"], alpha=0.35, color="#7a8a99", label="Cars in the data")
ax.plot(x["horsepower"], model.predict(x), color="#0f766e", linewidth=2.5, label="Model")
ax.scatter([hp], [mpg], s=140, color="#d97706", zorder=3, label="Your car")
ax.set_xlabel("Horsepower")
ax.set_ylabel("Miles per gallon")
ax.legend()
st.pyplot(fig)
plt.close(fig)

with st.expander("How good is the model?"):
    st.write(
        f"GridSearchCV chose a degree {r['degree']} polynomial. "
        f"On unseen test data, R² is {r['r2']:.3f} and RMSE is {r['rmse']:.2f} mpg."
    )
    st.line_chart(r["cv"], x="Degree", y="CV RMSE")
