# EquiLearn

**Federated Learning for Student Risk Prediction**

EquiLearn is a privacy-preserving machine learning framework that enables educational institutions to collaboratively train student risk prediction models without sharing raw student data. By leveraging federated learning, EquiLearn ensures FERPA compliance while producing fairer, more generalizable models across diverse student populations.

---

## Overview

Traditional centralized ML approaches require institutions to share sensitive student data, raising serious privacy and compliance concerns. EquiLearn solves this by training models locally at each institution and aggregating only model updates (gradients/weights) at a central server — keeping raw data on-premises at all times.

### Key Features

- **Privacy-preserving**: Raw student data never leaves the institution
- **Equity-focused**: Bias detection and fairness metrics across demographic groups
- **Flexible aggregation**: FedAvg, FedProx, and weighted aggregation strategies
- **Differential privacy**: Optional DP noise injection for stronger privacy guarantees
- **Explainability**: SHAP-based feature importance for interpretable risk scores
- **FERPA compliant**: Designed with educational data privacy regulations in mind

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    EquiLearn Platform                       │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  Institution │    │  Institution │    │  Institution │  │
│  │      A       │    │      B       │    │      C       │  │
│  │              │    │              │    │              │  │
│  │ Local Data   │    │ Local Data   │    │ Local Data   │  │
│  │ Local Model  │    │ Local Model  │    │ Local Model  │  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘  │
│         │                   │                   │          │
│         └───────────────────┼───────────────────┘          │
│                             │ (model updates only)         │
│                    ┌────────▼────────┐                     │
│                    │  Federal Server │                     │
│                    │  (Aggregator)   │                     │
│                    └────────┬────────┘                     │
│                             │                              │
│                    ┌────────▼────────┐                     │
│                    │  Global Model   │                     │
│                    │  + Fairness     │                     │
│                    │    Reports      │                     │
│                    └─────────────────┘                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
EquiLearn/
├── equilearn/
│   ├── server/          # Federated aggregation server
│   ├── client/          # Institution-side FL client
│   ├── models/          # Risk prediction model architectures
│   ├── aggregation/     # Aggregation strategies (FedAvg, FedProx)
│   ├── privacy/         # Differential privacy utilities
│   ├── fairness/        # Equity metrics and bias detection
│   └── utils/           # Data preprocessing, logging
├── configs/             # Experiment configuration files
├── scripts/             # Training and evaluation scripts
├── tests/               # Unit and integration tests
├── notebooks/           # Exploratory analysis and demos
├── data/                # Sample/synthetic data (not real student data)
└── docs/                # Extended documentation
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- pip or conda

### Installation

```bash
git clone https://github.com/your-org/EquiLearn.git
cd EquiLearn
pip install -e ".[dev]"
```

### Simulate a Federated Run

```bash
# Start the aggregation server
python scripts/run_server.py --config configs/default.yaml

# In separate terminals, launch institution clients
python scripts/run_client.py --institution inst_a --config configs/default.yaml
python scripts/run_client.py --institution inst_b --config configs/default.yaml
```

### Run with Synthetic Data

```bash
python scripts/generate_synthetic_data.py --n-institutions 3 --n-students 500
python scripts/simulate_federation.py --config configs/default.yaml
```

---

## Risk Prediction Features

Student risk scores are computed from the following feature categories:

| Category | Features |
|---|---|
| Academic | GPA, grade trends, course completion rate, failed courses |
| Engagement | LMS login frequency, assignment submission rate, attendance |
| Socioeconomic | Pell grant status, first-gen status, employment hours |
| Demographic | Age, transfer status, enrollment type (full/part-time) |
| Support | Advising visits, tutoring usage, financial aid holds |

> **Note**: Demographic features are used for fairness monitoring only — not as direct predictors.

---

## Fairness & Equity

EquiLearn tracks equity metrics across demographic groups at every round:

- **Equal Opportunity Difference**: gap in true positive rates across groups
- **Demographic Parity Difference**: gap in positive prediction rates
- **Calibration**: whether predicted probabilities are accurate per group
- **Disparate Impact Ratio**: ratio of favorable outcomes across groups

Fairness reports are generated after each aggregation round.

---

## Privacy Guarantees

- **No raw data sharing**: Only gradient updates or model weights are transmitted
- **Differential Privacy (optional)**: Gaussian noise mechanism with configurable ε budget
- **Secure Aggregation**: Support for cryptographic aggregation to prevent server-side inference
- **Audit logging**: All federation rounds are logged for compliance review

---

## Configuration

See `configs/default.yaml` for all options. Key parameters:

```yaml
federation:
  rounds: 20
  clients_per_round: 3
  local_epochs: 5
  aggregation: fedavg  # fedavg | fedprox | weighted

privacy:
  differential_privacy: false
  epsilon: 1.0
  delta: 1e-5
  clip_norm: 1.0

fairness:
  protected_attributes: [gender, race_ethnicity, first_gen]
  fairness_threshold: 0.1
```

---

## Contributing

Contributions welcome. Please open an issue first for substantial changes.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Run tests (`pytest tests/`)
4. Submit a pull request

---

## License

MIT License. See [LICENSE](LICENSE).

---

## Citation

If you use EquiLearn in research, please cite:

```bibtex
@software{equilearn2026,
  title  = {EquiLearn: Federated Learning for Student Risk Prediction},
  year   = {2026},
  url    = {https://github.com/your-org/EquiLearn}
}
```
