# 🔋 BatteryFM — A Foundation Model for Li-Ion Battery Prognostics

Lithium-ion batteries power everything from consumer electronics to electric vehicles and grid-scale storage, yet predicting how they degrade remains one of the hardest problems in energy storage. Performance decays in complex, non-linear ways that depend on chemistry, materials, cell design, manufacturing, and operating conditions — and today's prognostic models are typically bespoke, single-dataset efforts that do not generalize across this diversity.

**BatteryFM** is a proto-foundation model for cross-chemistry Li-ion battery prognostics. It is implemented as a **Hybrid Transformer** that fuses a *TabTransformer* encoder for static build metadata with a *sequence-to-sequence Timeseries Transformer* for dynamic advanced state-of-health (aSOH) trajectories. The model forecasts six aSOH indicators — charge capacity, discharge capacity, charge energy, discharge energy, and ohmic resistance at 0% and 100% SoC — with calibrated uncertainty bounds.

Trained via a **Mix-Masked self-supervised strategy** on 164 cells spanning six cathode chemistries and 34 builds from Argonne's CAMP facility, BatteryFM achieves MAPEs of 1–2% for capacity and 1.1–5.6% for resistance, and multi-chemistry pre-training further reduces MAE by 17–31% on external NMC532 and previously unseen LFP datasets.

## 📌 Table of Contents
- [Introduction](#-introduction)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Future Work](#-future-work)
- [Cite This Work](#-cite-this-work)
- [License](#-license)

## 👋 Introduction

Traditional battery state-of-health (SOH) tracking relies on a single univariate signal — usually capacity — which is insufficient for modern large-scale applications where recharge rates, power delivery under variable loads, and lifetime scheduling all matter. BatteryFM moves beyond univariate SOH toward a **multivariate advanced state-of-health (aSOH)** representation and learns from hierarchically diverse data spanning chemistry, cell design, and operating protocols.

The six aSOH indicators forecasted by the model are:

- **Qc** — Charge capacity
- **Qd** — Discharge capacity
- **Ec** — Charge energy
- **Ed** — Discharge energy
- **R|SoC=0** — Ohmic resistance at 0% state of charge
- **R|SoC=100** — Ohmic resistance at 100% state of charge



## 📊 Dataset

BatteryFM is trained on the **CAMP dataset**, generated at Argonne National Laboratory's Cell Analysis, Modeling, and Prototyping facility. After filtering for builds with at least two cells and a minimum of 200 cycles, the training corpus consists of:

- **164 cells**
- **6 cathode chemistries** — NMC111, NMC532, NMC622, NMC811, HE5050, 5V-Spinel
- **34 distinct builds** capturing variations in electrolyte, additives, coatings, cycling rates, and formation protocols
- **Capacity range** — 0.2 Ah to >3 Ah

The dataset is organized hierarchically:

| Level | Description | Example |
|-------|-------------|---------|
| **L1 — Chemistry** | Primary cathode material family | NMC622, HE5050, 5V-Spinel |
| **L2 — Build** | Experimental intervention (coating, additive, particle size) | NMC111 + Al₂O₃ coating |
| **L3 — Cell** | Individual pouch cell instance | Cell-to-cell manufacturing variability |

Raw current–voltage–time (IVT) measurements are standardized with the [`battery-data-toolkit`](https://github.com/ROVI-org/battery-data-toolkit) and aSOH indicators are extracted with the [`Moirae`](https://github.com/ROVI-org/moirae) offline diagnostics tool. A rolling-IQR filter (multiplier 1.5) followed by a Savitzky–Golay smoother is applied to correct protocol deviations.

Data is available from the Materials Data Facility:
```
https://www.materialsdatafacility.org/detail/spacetimeformer_battery_v1.2
```

Download via:
```bash
python data.py
```

## 🏗️ Model Architecture

BatteryFM is a **Hybrid Transformer** with four main components:

1. **TabTransformer encoder** — encodes static categorical metadata (chemistry, build ID, manufacturing attributes) using self-attention over categorical variables rather than naive one-hot encoding.
2. **Input embeddings** — map dynamic aSOH trajectories into a shared latent space.
3. **Positional embeddings** — preserve cycle order; fused with static features so every temporal step is conditioned on cell identity.
4. **Multi-head self-attention encoder** — processes the fused representation to produce contextual embeddings.

Training follows a **two-stage protocol**:

### Stage 1 — Self-Supervised Pre-Training (Mix-Masked Modeling)
The encoder is trained with two joint objectives:
- **Masked Feature Reconstruction** — a full temporal trajectory of a randomly chosen aSOH feature is replaced with a `[MASK]` token; the model reconstructs it under an MSE loss.
- **Static Attribute Classification** — a randomly masked categorical attribute is predicted under a cross-entropy loss.

### Stage 2 — Supervised Fine-Tuning (Quantile Regression)
A dedicated decoder is attached and trained with the encoder frozen. Forecasting is formulated as **quantile regression** over multiple quantile levels (e.g., τ = 0.1, 0.5, 0.9), yielding calibrated 80% prediction intervals alongside point forecasts.

| Backbone Component | Purpose | Options |
|--------------------|---------|---------|
| TabTransformer | Static metadata encoder | `small` `base` `large` |
| Timeseries Transformer | Seq2seq aSOH encoder–decoder | `2-layer` `4-layer` `6-layer` |
| Head | Output layer | `point` `quantile` |

## ✨ Features

- ✅ **Multi-chemistry pre-training** across six Li-ion cathode chemistries
- ✅ **Six aSOH indicators** forecasted jointly (capacity, energy, resistance)
- ✅ **Hierarchical metadata fusion** via TabTransformer
- ✅ **Calibrated uncertainty** via quantile regression (PICP, MIW reported)
- ✅ **Cross-chemistry transfer** — demonstrated on unseen LFP fast-charging cells
- ✅ **End-of-life prediction** via trajectory forecasting (41% lower MAE than CatBoost)

## 🛠️ Installation

1. Create a virtual environment (recommended):
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Windows use `env\Scripts\activate`
   ```

2. Clone the repository and install:
   ```bash
   git clone https://github.com/vigsam-coder/BatteryFM.git
   cd BatteryFM
   pip install .
   ```

## 🚀 Usage

1. Download the CAMP dataset:
   ```bash
   python data.py
   ```

2. Configure the model, pre-training, and fine-tuning settings in:
   ```bash
   ./configs/config.yaml
   ./configs/pretrain_config.yaml
   ./configs/finetune_config.yaml
   ```

3. Pre-train the Hybrid Transformer with Mix-Masked self-supervision:
   ```bash
   python pretrain.py --config ./configs/pretrain_config.yaml
   ```

4. Fine-tune on the target dataset with quantile regression:
   ```bash
   python finetune.py --config ./configs/finetune_config.yaml
   ```

5. Forecast aSOH trajectories and generate prediction intervals:
   ```bash
   python forecast.py --checkpoint ./checkpoints/best.pt --cell_id <CELL_ID>
   ```

## 🔭 Future Work

- **Scaling pre-training** using the [Battery Dataset Catalog](https://catalog.astrolabe-analytics.com) — 52 datasets, 5,000+ cells, 453.7 GB spanning LCO, LFP, NCA, and NMC
- **Unified diagnostics + prognostics** in a single FM
- **Scenario-based stressor conditioning** for future operating-profile planning
- **Bayesian and conformal UQ** for tighter, better-calibrated prediction intervals
- **Few-shot / zero-shot adaptation** to new chemistries (Na-ion, ZnMnO₂)

## 📖 Cite This Work

If you use this codebase or the released weights, please cite:

```bibtex
@article{Sampath2026FM,
  author  = {Sampath, Vignesh and Paulson, Noah H. and Babinec, Susan J.},
  title   = {Toward a Foundation Model for Cross-Chemistry Lithium-Ion Battery Prognostics},
  year    = {2026},
  note    = {Argonne National Laboratory}
}
```



## 📄 License

See the `LICENSE` file for details.