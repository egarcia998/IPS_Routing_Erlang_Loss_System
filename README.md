# ECQT 2026 — Loss-Network Routing with IPS-NPG

Reinforcement-learning experiments on routing in a loss network of parallel
M/M/∞/K queues. The notebook compares several policy-gradient variants against
a **Natural Policy Gradient with an Interacting Particle System (IPS-NPG)**
using two Moran-selection potentials.

## System

- **M parallel M/M/∞/K queues** with global Poisson arrival rate λ.
- Learned quantity: routing policy `p ∈ Δ^{M-1}`.
- Objective (blocking probability):

  $$J(\mathbf{p}) = \sum_{i=1}^{M} p_i \cdot B\!\left(\frac{\lambda p_i}{\mu_i}, K_i\right)$$

  where `B(ρ, K)` is the Erlang B formula.

## Methods compared

| Variant | Fisher | Batch size | Baseline | LR decay |
|---|---|---|---|---|
| REINFORCE | ✗ | 1 | EMA | ✗ |
| Vanilla NPG | ✓ | 1 | EMA | ✗ |
| NPG + LR decay | ✓ | 1 | EMA | ✓ |
| NPG + Erlang B baseline | ✓ | 1 | Erlang B | ✓ |
| Batch NPG | ✓ | 2 000 | Erlang B | ✓ |
| **IPS-NPG P1** (raw occupancy potential) | ✓ | 2 000 | Erlang B | ✓ |
| **IPS-NPG P2** (normalised + convex potential) | ✓ | 2 000 | Erlang B | ✓ |

Two system sizes:

- **Small**: M = 5 queues, λ = 10, K ∈ {3, 2, 5, 5, 5}.
- **Large**: M = 20 queues, λ = 30 (harder estimation regime).

## Notation

| Symbol | Meaning |
|---|---|
| M | Number of queues (servers) |
| N | Number of particles (IPS-NPG) |
| λ | Global Poisson arrival rate |
| μᵢ | Service rate of queue i |
| Kᵢ | Capacity of queue i |

## Repo layout

```
.
├── IPS_Routing_Erlang-Loss-System.ipynb   # main notebook
├── requirements.txt    # pinned Python deps
├── README.md
├── .gitignore
└── images/             # populated by the notebook on first run
```

## Setup

Requires Python 3.10+ (tested with 3.10, 3.11, 3.12).

```bash
git clone https://github.com/<your-username>/<repo>.git
cd <repo>

python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate     # Windows PowerShell

pip install -r requirements.txt
```

## Running in VS Codium (or VS Code)

1. Install the extensions:
   - **Python** (`ms-python.python`)
   - **Jupyter** (`ms-toolsai.jupyter`)
2. Open the repo folder in VS Codium.
3. Open `IPS_Routing_Erlang-Loss-System.ipynb`.
4. Top-right of the notebook: click **Select Kernel** → **Python Environments** →
   the `.venv` you just created.
5. **Run All** (or step through with Shift+Enter).

Figures render inline in the notebook and are also saved to `images/`.

## Approximate runtime

- Small system: ~1–2 min.
- Large system: ~10–20 min (dominated by IPS-NPG at 40 particles × 2 M
  arrivals × 5 trials).

## License

No license file is included by default. If you plan to distribute this
publicly, add a `LICENSE` file (e.g. MIT, BSD-3-Clause, Apache-2.0) that
matches your intent.
