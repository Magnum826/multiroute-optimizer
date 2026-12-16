# SupplyShield Planner

A small Streamlit research prototype that combines supplier offer evaluation with inventory planning under disruptions. It is inspired by research on LLM-supported procurement analysis and human–AI inventory optimization. The prototype itself uses a transparent linear program and Monte Carlo simulation; it does not call an LLM.

## Run locally

From this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For a presentation without installing Python packages, open `dashboard.html` directly in a browser. It is a self-contained interactive demo with scenario controls, editable supplier offers, per-supplier results, a **Run / Update Dashboard** button, and a print-to-PDF button. Add, remove, or change company offers; edits are saved in that browser on that computer when local storage is available. It approximates the optimizer with a transparent weighted supplier ranking; use `app.py` for the full linear-programming prototype.

## Features

- Guided “How it works” dashboard showing the order-target calculation, supplier eligibility, optimization priorities, supplier allocation chart, and simulation results.
- Compare supplier price, lead time, delivery probability, capacity, and quality qualification.
- Recommend order quantities using a linear program and adjustable cost, speed, and reliability priorities.
- Compare plans under normal demand, a demand spike, a supplier disruption, and a combined disruption.
- Run a 400-trial Monte Carlo stress test for stockout probability, fill rate, and shortage size.
- Compare the automated plan with user-entered quantities and download the recommendation as CSV.

## Inputs and scope

`data/suppliers.csv` contains fictional example offers for demonstration. Replace it with verified records using the same column names. Upload daily demand history or fit a suitable demand model before using the prototype for research. Supplier values and simulated outcomes are not live or observed data.

The model uses a single product, one planning horizon, and one order lot per supplier. It assumes independent supplier delivery outcomes and normally distributed daily demand. It excludes minimum order quantities, supplier fixed costs, multi-period order timing, price breaks, perishability, and live LLM integration. The tool is decision support; a human should validate the scenario and approve any actual purchase.

## Evaluation ideas

Compare automated and human-specified plans using total purchase spend, expected receipts, simulated fill rate, stockout probability, and 95th-percentile shortage. Repeat the comparison across demand volatility, disruption severity, and objective weights. Report the illustrative assumptions separately from any measured data.
