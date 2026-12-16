# Research methods and limits

SupplyShield now contains two linked research labs. They are intended for teaching and prototype evaluation. Synthetic examples are not observations or purchasing recommendations.

## Procurement offer workflow

1. **Formal offer check:** compare required certification and terms with detected offer content; flag missing prices, quantities, payment terms, and delivery terms.
2. **Offer analysis:** extract unit price, quantity basis, one-time tooling, freight, lead time, payment/delivery terms, certification, and source evidence.
3. **Offer comparison:** allocate tooling and freight over the required quantity, calculate landed unit and total cost, and show formal-check status.

The offline parser uses explicit text patterns. For an optional LLM extraction, the user chooses an OpenAI Responses endpoint or an OpenAI-compatible Chat Completions endpoint and explicitly presses the send button. The prompt treats document contents as untrusted data and asks the model to ignore embedded instructions. Returned evidence quotes are checked against extracted page text. A mismatch is labeled unverified. Page-based extraction can miss scanned PDFs, tables, or layout context. Human review remains required.

The benchmark tab includes five small human tasks and a field-level answer-key comparison for three synthetic offers. It records one local operator's task time and accuracy. This is not a controlled study with procurement professionals, and the answer key is bundled with the prototype.

## Multi-period inventory simulation

The inventory lab models regular `(s_r, S_r)` and emergency `(s_e, S_e)` policy thresholds for one product. It simulates normally distributed demand, a one-period early warning, regular-order lead time, supply interruption with regular receipts postponed, order capacity, sales revenue, procurement, holding cost, lost-sales penalty, and separate regular/emergency fixed costs.

The objective is mean cumulative simulated profit:

`sales revenue − procurement cost − holding cost − lost-sales penalty − fixed order costs`.

The simulation reports profit confidence intervals, service level, stockout probability, and order counts. It is a simplified lost-sales model and only generates one active disruption at a time.

## Collaboration modes

- **FADO-style:** directly search a coarse grid of policy thresholds using the simulator.
- **TASO-style:** use a small genetic algorithm to search after the simulation model is specified.
- **SHSO-style:** start from user-entered policy parameters and compare nearby candidates with an adaptive fixed-precision ranking-and-selection approximation.

The SHSO selector is APUV-inspired, not an implementation of the exact published APUV procedure. The grid winner evaluated at high replication count is a simulation reference, not a global optimum proof. PCS is estimated by bootstrap macro-replications against the best mean among the evaluated modes; it does not establish a theoretical guarantee. Increase candidate coverage and replications for research use, keep seeds and settings, and report confidence intervals.

## Evidence to collect for a defensible study

- Offers with permission to analyze, independently checked labels, source-page references, and explicit currencies/units.
- Multiple human participants, preregistered tasks, a reviewed answer key, and separate timing/accuracy records.
- Demand and disruption distributions justified by observed data or clearly labeled assumptions.
- Replication settings, random seeds, candidate-policy ranges, oracle method, confidence-interval method, and sensitivity analysis.
- A review of provider terms and data handling before sending supplier documents to any hosted model.
