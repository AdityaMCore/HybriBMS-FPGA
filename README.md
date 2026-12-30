# HybriBMS-FPGA

**Neural-adapted Unscented Kalman Filter with a quantized 1D-CNN accelerator on FPGA for real-time Li-ion State-of-Charge estimation**

![Status](https://img.shields.io/badge/status-in%20development-orange)
![Board](https://img.shields.io/badge/board-Pynq--Z2%20(Zynq--7020)-blue)
![CNN](https://img.shields.io/badge/CNN-INT8-green)

A small CNN does **not** predict SoC. It tells a physics-based filter how much to trust its battery model and its voltage sensor, within hard limits, with a fallback if it gets this wrong.

> **Status:** work in progress. No results are reported yet. Numbers marked *target* are design goals.

[Why](#why) · [Architecture](#architecture) · [Method](#method) · [Data](#datasets-and-splits) · [Evaluation](#evaluation) · [Roadmap](#roadmap) · [Layout](#repository-layout)

---

## Why

| Approach | Strength | Weakness |
|---|---|---|
| Coulomb counting | Very cheap | Drifts, and never corrects a wrong initial SoC |
| Fixed-noise UKF | Physics-based, recovers from bad initial states | Degrades as temperature, load and aging shift the model |
| Data-only network | Learns nonlinear behavior | No physical structure, may fail on unseen conditions |
| **CNN-adapted UKF** (this project) | Keeps the UKF loop, adapts its noise covariances | To be measured |

## Architecture

```mermaid
flowchart LR
    D["Dataset replay<br/>PC / Pynq ARM"] -->|"V, I, T"| B["Input buffer +<br/>normalization"]
    subgraph PL["Zynq-7020 programmable logic"]
        B -->|"every K samples"| C["1D systolic MAC array<br/>8/16 PE, INT8 CNN"]
        B -->|"every sample"| U["Fixed-point UKF<br/>3-state 2-RC + OCV LUT"]
        C -->|"bounded Q/R multipliers"| U
        U -->|"innovation, S"| N["NIS monitor"]
        N -->|"fallback to Q0, R0"| U
    end
    U --> O["SoC estimate"]
    O --> J["Jupyter dashboard"]
```

- **Two separate cores.** Cholesky and division do not map well to a MAC array, and a 3-state UKF is small.
- **Two rates.** The UKF runs every sample. The CNN runs every `K` samples, and `K` is swept to trade accuracy against energy.
- **Weight-stationary array.** One PE array runs every Conv1D layer using a per-layer descriptor.

## Method

### Battery model

State $x = [\mathrm{SoC},\ V_1,\ V_2]^T$, input current $I$ (positive = discharge), measured terminal voltage $V_t$.

$$x_k = \mathrm{diag}(1, a_1, a_2)\,x_{k-1} + \begin{bmatrix} -\eta\,\Delta t / (3600\,C_n) \\ R_1(1-a_1) \\ R_2(1-a_2) \end{bmatrix} I_{k-1} + w_{k-1}, \qquad a_i = e^{-\Delta t/(R_i C_i)}$$

$$V_{t,k} = \mathrm{OCV}(\mathrm{SoC}_k) - V_{1,k} - V_{2,k} - R_0 I_k + v_k$$

### Bounded adaptation

The CNN reads a causal $128 \times 3$ window of $(V, I, T)$ and outputs $z \in \mathbb{R}^2$:

$$(m_Q, m_R) = \exp\big(g_{\max}\tanh z\big), \qquad Q_k = m_Q Q_0, \quad R_k = m_R R_0$$

With $g_{\max} = \ln 10$ (initial choice), both multipliers stay within $[0.1,\ 10]$.

### Fallback

The Normalized Innovation Squared, $\epsilon_k = \nu_k^2 / S_k$, is averaged over a window. If it leaves a two-sided band calibrated on validation data, the filter returns to $(Q_0, R_0)$, with hysteresis to avoid chattering. The state and covariance are not reset.

### Verification chain

FP64 MATLAB → FP32 PyTorch → bit-accurate fixed-point model → HLS/RTL simulation → board, compared sample by sample.

## Datasets and splits

| Dataset | Cell | Role |
|---|---|---|
| [CALCE A123](https://calce.umd.edu/battery-data) | LFP | Primary: OCV, ECM, UKF, CNN training |
| [McMaster LG 18650HG2](https://doi.org/10.17632/cp3473x7xv.3) | NMC, 3.0 Ah | Cross-chemistry and temperature (−20 to 40 °C) |
| [Wheeler et al. 2025](https://doi.org/10.57745/olbxkt) | LFP, 1.1 Ah | Aging and unseen cells (3–6 cells) |

| Dataset | Train | Validation | Test |
|---|---|---|---|
| CALCE A123 | DST, FUDS (nominal temps) | BJDST | US06 + held-out cold temperature |
| McMaster | UDDS, HWFET, LA92 | Mixed 1–2 | US06, Mixed 3–8 (all temps) |
| Wheeler | 70% of cells | 15% of cells | 15% of cells, unseen |

**Leakage rules**
- Split by cycle, temperature or physical cell **before** windowing.
- Compute normalization constants from training data only.
- McMaster is a single fresh cell, so it supports no aging or unseen-cell claims.
- "Cross-chemistry" means the same architecture with separate weights and OCV tables for each chemistry.

Raw data is not committed. See `data/` for split manifests and checksums.

## Evaluation

**Stress cases:** wrong initial SoC, cold, aged cells, noisy sensors.

**Baselines**
1. UKF with fixed Q/R
2. CNN-only SoC estimator
3. Fixed hybrid (averaged outputs)
4. Innovation-adaptive UKF
5. MLE-adaptive UKF
6. BP-assisted adaptive Kalman filter

| Metric | Target |
|---|---|
| SoC RMSE | < 2% |
| SoC MAE | < 1.5% |
| SoC max error | < 5% |
| Compute latency per estimate | < 1 ms |
| Clock frequency | ≥ 100 MHz |

Also reported: error near LFP plateau edges, convergence time, measured energy per estimate (physical meter, idle ARM power subtracted), and LUT/FF/DSP/BRAM use.

**Studies**
- Accuracy versus energy as `K` varies
- Fixed-point UKF accuracy and failure rate across INT16/24/32 and Cholesky strategies

## Roadmap

- [ ] Literature gap check (go / no-go)
- [ ] Preprocessing, OCV LUT, 2-RC ECM, MATLAB UKF
- [ ] FP32 1D CNN baseline
- [ ] Bounded Q/R adaptation and ablation (go / no-go)
- [ ] INT8 quantization-aware training and UKF bit-width sweep
- [ ] 1D systolic MAC array (HLS or RTL)
- [ ] Fixed-point UKF and Pynq-Z2 integration
- [ ] Energy measurement, live demo, paper draft

## Repository layout

Planned structure:

```text
HybriBMS-FPGA/
├── data/        # download scripts, split manifests, checksums
├── matlab/      # OCV LUT, ECM fitting, reference UKF
├── ml/          # windowing, CNN, differentiable UKF, QAT, baselines
├── hardware/    # systolic CNN and fixed-point UKF, with testbenches
├── vivado/      # block design, constraints, reports
├── pynq/        # overlay, notebooks, power logger
└── docs/        # project brief, study manual, literature table
```

## Tech stack

MATLAB/Simulink · Python · PyTorch · Vitis HLS / SystemVerilog · Vivado · PYNQ · Jupyter

## Scope

Not covered: SoH estimation as a contribution, thermal prediction, fault detection, cell balancing, cloud or CAN. A shared CNN/UKF MAC engine is a stretch goal.
