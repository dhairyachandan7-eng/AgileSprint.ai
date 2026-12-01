# AgileSprint.ai - Monte Carlo Sprint Forecasting Prototype

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-green?logo=flask&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?logo=chartdotjs&logoColor=white)
![Deployed on Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render&logoColor=white)

**Live Prototype:** https://agilesprint-ai.onrender.com/ *(Hosted on Render free tier; initial wake-up takes ~30 seconds)*

A statistical sprint forecasting prototype built for project managers, scrum masters, and product leads. Instead of relying on single-point historical averages during sprint planning, it runs a 5,000-trial Monte Carlo simulation in NumPy to estimate delivery odds, capacity percentiles, and the exact scope that fits a chosen confidence target.

![AgileSprint.ai Dashboard](screenshots/dashboard.png)

## Features

### Monte Carlo Delivery Forecasting
- Runs 5,000 randomized sprint trials per request using NumPy normal distributions bounded at zero.
- Calculates exact completion probability (`%` of simulated sprints meeting or exceeding planned story points, showing `<1%` when odds fall below 1%).
- Computes **P10 (Conservative)**, **P50 (Median)**, and **P90 (Optimistic)** throughput benchmarks alongside the exact story point ceiling that satisfies a chosen confidence threshold (`70%`, `80%`, or `90%`).

### Sprint-Level CSV Import & Sample Dataset
- Parses sprint-level CSV exports directly in server memory through Python's `csv` and `io.StringIO` modules.
- Validates sprint-level structure (flagging ticket-level exports) and imports `Completed Points`, `Carryover Points`, and `Dependencies` together to compute sample mean velocity and sample standard deviation (`ddof=1`).
- Includes a one-click **Load Sample Data** option to test the simulator immediately.

### Capacity & Risk Diagnostics
- Scales baseline velocity proportionally against sprint length and contributor count (`10 days x 5 contributors` baseline).
- Deducts carryover debt directly from available capacity and applies configurable dependency drag (`3.5%` per dependency by default).
- Evaluates contributor-day workload density (`1.2` points per person-day guideline) and flags when planned scope exceeds target confidence capacity.

## Product Case Study

### Target User & Core Decision
- **User:** Scrum Masters, Project Managers, and Product Owners preparing sprint commitments.
- **Decision Supported:** *"How many story points can we safely commit to for the upcoming sprint to reach an 80% completion confidence target, given our completed velocity history, team capacity, carryover debt, and external dependencies?"*

### Modeling Approach & Trade-Offs
- **Statistical Simulation vs. Generative AI:** Uses deterministic formulas and NumPy Monte Carlo sampling rather than an LLM so every percentile, risk score, and scope ceiling is reproducible and auditable.
- **Editable Assumptions:** Dependency drag (`3.5%` per external dependency) and carryover impact (`50%` net capacity drag) are exposed as editable parameters in the UI. Teams whose historical velocity already reflects recurring delays can set these assumptions to `0%` to avoid double-counting.
- **Scope Boundary:** Models external dependency count at the sprint level rather than tracking individual ticket blockers, owners, or due dates.

## Core Simulation Logic

```python
# Scale historical completed velocity by team capacity ratio
current_person_days = max(float(sprint_days * team_size), 1.0)
capacity_multiplier = current_person_days / 50.0
capacity_adjusted_velocity = historical_velocity * capacity_multiplier

# Deduct carryover drag directly and apply dependency multiplier
carryover_drag_pts = carryover_points * (carryover_factor_pct / 100.0)
dependency_multiplier = max(0.5, 1.0 - (dependencies * (dep_penalty_pct / 100.0)))
effective_mean = max(1.0, (capacity_adjusted_velocity - carryover_drag_pts) * dependency_multiplier)

# 5,000-trial Monte Carlo simulation
simulated_points = np.clip(
    rng.normal(loc=effective_mean, scale=max(velocity_std_dev * np.sqrt(capacity_multiplier), 1.0), size=5000),
    0.0,
    None,
)
recommended_scope = int(np.floor(np.percentile(simulated_points, 100.0 - target_confidence)))
```
## Practical Use Cases

### Scrum Masters
- *Sprint Commitment Sizing: "Our team completed an average of 34.5 points (±2.4) over the last 6 sprints. How many points can we commit to for an 80% completion probability?".
- *Carryover Planning: "We have 5 unfinished points rolling over from last sprint. How much new scope fits safely?".
- *Workload Sanity Check: "Are 5 engineers over-allocated across a 10-day sprint?"

### Engineering Managers
- *Delivery Variance: "Our completed velocity fluctuates between 31 and 38 points. What is our P10 to P90 range?"
- *Capacity Changes: "How does our safe scope ceiling shift if sprint duration drops from 10 days to 8 days?"
- *Release Forecasting: "What is our conservative P10 output per sprint across the next three sprints?"

### Product Owners
- *Stakeholder Trade-Offs: "How do I show leadership with probability data why committing to 44 points drops our completion odds below 5%?"
- *Blocker Prioritization: "If we resolve 2 external dependencies before kickoff, how much does completion confidence improve?"
- *Scope Negotiation: "What story point target can we defend at an 80% confidence level?"

## Performance & Privacy

- **Simulation Latency:** Under 35ms for 5,000 NumPy iterations.
- **Zero-Storage Privacy:** Uploaded CSVs and sprint parameters exist strictly in active request memory and are discarded immediately after the response is sent.

## Render Free Tier Optimizations

Computational Limitations & Solutions:
- **Memory (512MB):** Single-request NumPy vectorization (`size=5000`) uses under 1MB per call with immediate garbage collection
- **CPU:** Vectorized normal sampling completes in under 35ms without multi-threading overhead
- **Sleep Mode:** Lightweight Flask + Gunicorn worker boots in under 15 seconds after inactivity
- **No Persistence:** CSV parsing (`io.StringIO`) and sprint calculations run strictly in active memory without a database.

## Installation

### Local Setup

```bash
git clone https://github.com/dhairyachandan7-eng/AgileSprint.ai.git
cd AgileSprint.ai
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://localhost:5000 in your browser.

## API Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the interactive Tailwind + Chart.js dashboard |
| `/api/sample-data` | `GET` | Loads a 6-sprint sample dataset directly into the simulator |
| `/sample-csv` | `GET` | Downloads a sample sprint-level CSV (Sprint,Completed Points,Carryover Points,Dependencies) |
| `/api/upload-csv` | `POST` | Validates and parses a sprint-level CSV in memory |
| `/api/analyze` | `POST` | Runs the 5,000-trial simulation and returns KPIs, numeric histogram bins, and scope recommendations |
