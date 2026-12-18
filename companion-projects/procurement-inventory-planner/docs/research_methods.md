# Research methods and limits

## Procurement

The bid lab checks formal requirements, extracts offer fields, and compares costs. Landed unit cost equals quoted unit price plus tooling and freight divided by the required quantity. Unknown numeric fields use zero in the prototype, so a missing fee can understate cost. Review the source and missing fields before comparing offers.

The offline parser shows matching lines and warns about multiple matches. It uses the first numeric match provisionally. OCR runs locally when enabled and when a page has little extracted text. It can misread tables. The optional LLM modes request either direct extraction or a checklist of field checks and final evidence. The checklist does not collect private reasoning. Exact quote matching checks text presence, which does not establish that a claim is correct.

The benchmark records task time and accuracy. Time score equals the fastest recorded time for the same task divided by each run time. Efficiency is the weighted sum of time score and accuracy using 0.3 and 0.7, or 0.1 and 0.9. The normalization is a prototype choice. Group equivalent tasks and scopes before comparing. The included governance cases use simple pattern checks for contradictions, missing certificates, extra fees, and subjective framing. They need human review.

## Inventory

The main order tabs allocate one lot per supplier with linear programming and simulate uncertain arrivals. The policy lab makes repeated decisions using regular and emergency reorder points and order-up-to levels. Profit includes revenue, procurement, holding, lost sales, and fixed ordering costs.

The hazard mode samples a warning while supply is normal and applies a capacity limit per order. The alternating mode draws positive rounded durations from normal distributions truncated at zero, with input means α and β and adjustable standard deviations. It also limits inventory plus outstanding orders to warehouse capacity. Rounding and truncation can change the realized means. A warning occurs one period before disruption. Receipts due during disruption are postponed. Regular and emergency lead times can be zero or enter the delayed receipt pipeline. Demand is independent normal demand clipped at zero. The model has one product and lost sales.

FADO style search evaluates a grid over [0, C] with step γ. When the portfolio exceeds the candidate cap, it samples a subset. TASO style search uses a genetic algorithm with tournament selection, crossover, mutation and elitism. SHSO style selection screens user supplied policies using approximate pairwise intervals, a tolerance δ, error budget α and geometric spending factor λ. Selection can stop at the budget limit. This is not the published APUV algorithm and provides no certified PCS guarantee.

The LLM scenario builder proposes parameters for the fixed simulator. It checks JSON fields, bounds and a short simulation for nonnegative inventory, order capacity and no receipts during disruption. It does not generate or execute a new simulator. LLM calls require an endpoint and credentials and are only made on request.

Profit intervals use a normal approximation. Bootstrap win-rate measures within-portfolio selection stability against the highest estimated portfolio mean. The dashboard and runner use paired resampling of aligned common-random-number paths. It does not establish global PCS or an exhaustive 100,000-replication oracle. The Wilson interval describes the bootstrap win count. Results depend on candidate coverage, replication counts, and assumptions.

The offline runner sweeps γ, demand variance σ², mean normal duration α and mean disruption duration β. Charts average profit over the other settings. Each CSV row retains the scenario and seed. For a study, use independent replications, more extensive policy coverage and independently validated inputs.
