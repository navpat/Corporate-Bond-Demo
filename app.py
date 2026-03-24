import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from engine import BondQuantEngine

# Page Config
st.set_page_config(page_title="Hybrid Bond Pricing Engine", layout="wide")
st.title("🏗️ Hybrid Quant-DL Corporate Bond Pricing")
st.markdown("""
This dashboard demonstrates a **Residual Learning** framework for credit pricing. 
It combines a **Reduced-Form Intensity Model** with a **Neural Network** that adjusts for real-time RFQ/TRACE liquidity signals.
""")

# Sidebar for Quant Parameters
st.sidebar.header("Traditional Model Inputs")
r = st.sidebar.slider("Risk-Free Rate (SOFR)", 0.0, 0.10, 0.04)
h = st.sidebar.slider("Hazard Rate (λ)", 0.0, 0.20, 0.02)
recovery = st.sidebar.slider("Recovery Rate (R)", 0.0, 1.0, 0.4)
T = st.sidebar.number_input("Maturity (Years)", value=5.0)

# Initialize Engine
engine = BondQuantEngine(recovery_rate=recovery)

# Generate Live Market Data
steps, rfq_spreads, rfq_counts = engine.generate_synthetic_data()
trad_prices = [engine.traditional_price(r, h, T) for _ in steps]
hybrid_prices = [
    engine.predict_hybrid_price(r, h, T, rfq_spreads[i], rfq_counts[i], i*0.1) 
    for i in range(len(steps))
]

# Metrics Row
col1, col2, col3 = st.columns(3)
col1.metric("Traditional Price", f"${trad_prices[0]:.2f}")
col2.metric("Hybrid Price (Last)", f"${hybrid_prices[-1]:.2f}", f"{hybrid_prices[-1]-trad_prices[0]:.4f}")
col3.metric("Implied Spread", f"{(h*(1-recovery)*10000):.0f} bps")

# Visualization
fig = go.Figure()
fig.add_trace(go.Scatter(x=steps, y=trad_prices, name="Traditional Intensity Model", line=dict(dash='dash')))
fig.add_trace(go.Scatter(x=steps, y=hybrid_prices, name="Hybrid DL Price (TRACE/RFQ Informed)", line=dict(color='orange')))

fig.update_layout(
    title="Real-Time Pricing Dynamics",
    xaxis_title="Time Steps (Simulated Trading Session)",
    yaxis_title="Bond Price ($)",
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

st.info("**Quant Note:** The orange line represents the DL model capturing 'microstructure alpha' from RFQ density and bid/ask pressure that a static intensity model ignores.")