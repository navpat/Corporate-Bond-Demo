# Hybrid Bond Pricing Engine 📈

### Fusing Credit Theory with Deep Learning
This project implements a **Physics-Informed Neural Network (PINN)** approach to price illiquid corporate bonds, solving the "stale price" problem in TRACE data using RFQ signals.

---

## 🚀 [Live Demo Link](https://corporate-bond-demo-xdr2fdxoln4mpjg7sr9wp6.streamlit.app/)

---

## 🧠 The Logic
Traditional models are too slow for real-time liquidity shocks. This engine uses **Residual Learning**:

1.  **The Base (Math):** A reduced-form intensity model ($P = F \cdot e^{-(r + s)T}$) provides the theoretical "no-arbitrage" price.
2.  **The Alpha (ML):** A Neural Network ingests **RFQ density** and **Bid/Ask spreads** to predict the immediate price deviation (liquidity noise).
3.  **The Result:** A price that respects stochastic calculus but reacts with the speed of a high-frequency trader.

---

## 🛠️ Tech Stack
* **Modeling:** Python, PyTorch, NumPy, SciPy.
* **Frontend:** Streamlit & Plotly.

---

## 📂 Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py