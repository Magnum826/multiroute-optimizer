# SupplyShield Planner

A Streamlit research prototype combining supplier bid analysis and inventory planning under disruptions. It includes an offline rule-based parser, optional LLM extraction, evidence checks, multi-period inventory policies, and simulation-based research comparisons.

## Run locally

From this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For a presentation without installing Python packages, open `dashboard.html` directly in a browser. It is a self-contained interactive demo with scenario controls, editable supplier offers, per-supplier results, a **Run / Update Dashboard** button, and a print-to-PDF button. Add, remove, or change company offers; edits are saved in that browser on that computer when local storage is available. The HTML demo uses a transparent weighted ranking. The Streamlit app contains the document-analysis and research-policy labs described below.

## Features

- Guided “How it works” dashboard showing the order-target calculation, supplier eligibility, optimization priorities, supplier allocation chart, and simulation results.
- Compare supplier price, lead time, delivery probability, capacity, and quality qualification.
- Recommend order quantities using a linear program and adjustable cost, speed, and reliability priorities.
- Compare plans under normal demand, a demand spike, a supplier disruption, and a combined disruption.
- Run a 400-trial Monte Carlo stress test for stockout probability, fill rate, and shortage size.
- Compare the automated plan with user-entered quantities and download the recommendation as CSV.
- **Three-stage procurement workflow:** formal offer checks, extraction and cost analysis, and supplier comparison including one-time tooling and freight allocated over the requested quantity.
- **Offer documents:** upload PDF, TXT, MD, or CSV files. PDF pages are extracted with `pypdf`; the offline parser is available without credentials.
- **Optional LLM extraction:** send offer text to an OpenAI Responses endpoint or an OpenAI-compatible Chat Completions endpoint only after pressing the LLM action. API keys are session-only. Source quotations are checked against extracted page text and marked when unverified.
- **Research benchmark:** score extraction against the built-in synthetic answer key, time human task responses, and report extraction latency and field-level accuracy.
- **Multi-period inventory policy lab:** simulate regular `(sᵣ,Sᵣ)` and emergency `(sₑ,Sₑ)` ordering with warning periods, lead times, disruptions that halt and postpone regular receipts, capacity, revenue, holding/lost-sales penalties, and fixed order costs.
- Compare FADO-style grid search, TASO-style genetic search, and human-specified SHSO-style policy selection. Report cumulative-profit confidence intervals and a bootstrap PCS estimate.

## Inputs and scope

`data/suppliers.csv` and `data/offers/` contain fictional example records for demonstration. Replace them with sourced records before drawing conclusions. When using an LLM, only press the analysis action after deciding that the selected endpoint may receive the uploaded offer text. API keys entered in the app are not written to project files.

The default procurement recommendation still uses a single product and a simplified supplier-allocation model. The offer parser is not a substitute for a human contract review; PDF text extraction may miss scanned pages, tables, or layout-dependent meaning. LLM output can be wrong; evidence quotes are validated against extracted text, but values and formal checks still need human review.

The inventory lab is a simplified one-item lost-sales model with at most one active disruption at a time. FADO is a coarse direct grid search; TASO uses a small educational genetic search; SHSO uses nearby user-defined policies with a fixed-precision ranking-and-selection approximation. The selector is **not the exact published APUV procedure**, the high-precision reference is not a mathematical optimum, and the reported PCS is a bootstrap estimate against the best evaluated method. Results depend on the illustrative demand/disruption assumptions and replication settings.

These are research prototypes, not validated purchasing recommendations. Confirm all source data, policy assumptions, and statistical methods before using results in a paper or operational decision.

Read [Research methods and limits](docs/research_methods.md) for the equations, benchmark scope, and what is or is not an exact reproduction of the cited methods.

## Evaluation ideas

Compare human and LLM offer-analysis time and accuracy on held-out documents with an independently reviewed answer key. For inventory, repeat policy comparisons under demand volatility, disruption frequency/duration, fixed-cost levels, and random seeds. Increase replications and report confidence intervals, PCS settings, and the limitations above. Report synthetic assumptions separately from measured data.
