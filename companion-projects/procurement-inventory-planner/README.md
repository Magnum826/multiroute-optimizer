# SupplyShield Planner

A Streamlit prototype for supplier bid evaluation and inventory planning under disruption. The included offers and scenarios are fictional.

## Run the dashboard

On Windows, double-click \`Start-SupplyShield.bat\` for the full Streamlit dashboard. On first use it creates a local environment and installs dependencies. Python and internet access for installation are required.

Open \`dashboard.html\` for the standalone presentation dashboard. It includes editable offer text, landed-cost results, a local inventory policy comparison, and benchmark recording. The full Streamlit dashboard supports PDF uploads, optional OCR, live LLM calls, and additional research controls.

From this folder in PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens the dashboard. **How it works**, **Recommended orders**, **Disruption scenarios**, and **Human vs optimizer** use the one-time allocation model. **Inventory policy lab** simulates repeated regular and emergency orders. Their results answer different questions and are not interchangeable.

**Bid document lab** accepts PDF and text offers. Offline extraction works without credentials. The optional LLM actions send the selected text to the endpoint you configure. Choose direct extraction or a checklist of field checks. The comparison action calls both modes and records latency and fields. Review quotations and editable values before making a decision.

For local OCR of scanned pages, install `requirements-ocr.txt` and the Tesseract executable, then enable OCR in the bid lab. Text extraction and OCR can lose table structure. The optional scenario builder sends your description to the configured endpoint and accepts only validated parameters. It does not execute generated code.

## Benchmark and sensitivity runs

The **Research benchmark** tab records timed tasks and extraction scores. Import or export CSV rows with `participant,run,task,method,seconds,accuracy`. Accuracy is between 0 and 1. The time score is the fastest time for the same task divided by the run time. The weighted scores use 0.3 time and 0.7 accuracy, or 0.1 time and 0.9 accuracy. Compare equivalent tasks and scopes.

Run the requested unit tests from the project folder

```powershell
python -m unittest discover -s tests -v
```

Run sensitivity experiments outside Streamlit

```powershell
python benchmarks/run_sensitivity.py --gamma 200,400 --sigma2 100,400 --alpha 10,20 --beta 3,7 --output benchmark_results
```

Here γ is the grid step, σ² is demand variance, α is mean normal duration, and β is mean disrupted duration. The runner writes a CSV, settings JSON, and four HTML charts. Increase `--search-reps`, `--eval-reps`, and `--max-candidates` for larger experiments. Runtime grows with the number of combinations.

## Paper Alignment vs. Prototype Approximations

| Paper and topic | Prototype implementation | Scope and limits |
| --- | --- | --- |
| Brandtner and Hofer, formal checks and bid comparison | Three stages, source quotes, missing terms, fixed tooling and freight allocation | Rule patterns and optional model extraction need human review. Multiple matches are shown for review. |
| Brandtner and Hofer, human and LLM evaluation | Timed tasks, prompt comparison, CSV summaries, weighted efficiency | Synthetic answer key and a chosen time normalization. A controlled professional study requires independent participants and labels. |
| Wu, semantic modeling | Optional LLM proposes scenario parameters, validated with a short simulation | Fixed simulator and supported parameters only. The paper also considers LLM generated simulation code. |
| Wu, FADO and TASO | Bounded grid search and a genetic algorithm with tournament selection and crossover | These are local algorithm analogues. Grid subsets and finite simulation budgets can miss good policies. |
| Wu, SHSO and APUV | Human policy candidates with sequential indifference-zone inspired screening | Uses approximate intervals and geometric alpha spending. It is not the published APUV procedure or a certified selection guarantee. |
| Wu, PCS and sensitivity | Bootstrap win-rate within the evaluated portfolio, profit intervals, offline parameter sweeps | No exhaustive oracle is computed. The bootstrap reference is the highest estimated portfolio mean. |

## References

- [Brandtner and Hofer, Enhancing Procurement Processes in Supply Chain Management with Large Language Models](https://doi.org/10.1016/j.procs.2026.02.467)
- [Wu, Inventory optimization under supply chain disruptions](https://doi.org/10.1007/s44443-025-00458-9)

See [Research methods](docs/research_methods.md) for timing, assumptions, and statistical limits. The standalone `dashboard.html` remains a simplified presentation demo. Use Streamlit for the research labs.
