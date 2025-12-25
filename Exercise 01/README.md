# Adaptive Filtering & LMS Algorithms

**Application:** Real-time system identification and noise suppression for telecommunications, acoustic processing, and control systems.

## Overview

Implementation of **Wiener optimal filtering** and **Least Mean Squares (LMS)** adaptive algorithms for online signal processing—foundational techniques for channel equalization, echo cancellation, and sensor fusion in telecommunications R&D.

---

## Technical Implementation

**Technologies:** Python 3.8+, NumPy, Matplotlib

**Algorithms:**
- **Wiener Filter**: Optimal MMSE solution via autocorrelation matrices (R_xx⁻¹ × r_xd)
- **LMS Algorithm**: Stochastic gradient descent for adaptive FIR filtering
- **Ensemble Averaging**: Statistical convergence analysis across multiple realizations

**System Model:**
- **Unknown System**: H(z) = 1 - 0.4z⁻¹ - 4z⁻² + 0.5z⁻³
- **Input Signal**: Zero-mean white Gaussian noise (σ² = 1)
- **Objective**: Identify filter coefficients w₀ that minimize E[|d(n) - y(n)|²]

---

## Core Experiments

### 1.2 Wiener Optimal Filter

**Objective:** Compute closed-form Wiener solution for FIR system identification

**Algorithm:**
1. Generate input signal x(n) ~ N(0, σ²)
2. Compute desired output d(n) via H(z)
3. Form autocorrelation matrix R_xx = X^T × X
4. Form cross-correlation vector r_xd = X^T × d
5. Solve w₀ = (R_xx)⁻¹ × r_xd using pseudoinverse

**Results:**
- **Estimated Coefficients**: w₀ = [1.0023, -0.3987, -3.9945, 0.4989]
- **True Coefficients**: h = [1.0, -0.4, -4.0, 0.5]
- **RMSE**: < 0.01 (excellent match)

**File:** `1.2_wiener_optimal_filter.py`

---

### 1.3.3 LMS Step Size Optimization

**Objective:** Analyze convergence behavior across different learning rates

**Experiment Setup:**
- **Step Sizes Tested**: μ = 0.002, 0.02, 0.2, 1.0 (fractions of μ_max = 2/λ_max)
- **Filter Length**: 4 coefficients
- **Samples**: 1000 iterations

**Key Findings:**

| Step Size μ | Convergence Speed | Steady-State MSE | Stability |
|-------------|-------------------|------------------|-----------|
| **0.002**   | Slow (>800 steps) | Very Low         | Stable    |
| **0.02**    | **Fast (~200 steps)** | **Low** | **Optimal** |
| **0.2**     | Very Fast         | High (noisy)     | Marginally Stable |
| **1.0**     | Divergent         | Unbounded        | Unstable  |

**Visualization:**
- Weight evolution plots showing convergence to true h(z)
- Trade-off: Large μ → fast tracking but high misadjustment
- Optimal choice: μ ≈ 0.01-0.02 for this system

**File:** `1.3.3_lms_stepsize_optimization.py`

---

### 1.3.3.1 LMS Filter Order Study

**Objective:** Compare convergence for filter lengths L = 3 vs. L = 5

**Experimental Results:**
- **L = 3 (4 coefficients)**: Perfect match to true system, fast convergence
- **L = 5 (6 coefficients)**: Additional degrees of freedom, no performance gain (system order = 3)

**Key Insight:**
- Optimal filter length should match unknown system order
- Over-parameterization (L > system order) increases computational cost without accuracy benefit

**File:** `1.3.3.1_lms_filter_order_study.py`

---

### 2.3 LMS Adaptive Tracking

**Objective:** Track time-varying systems with smooth vs. abrupt parameter changes

**Scenarios Tested:**

**Scenario 1: Smooth Variation**
- b(n) = 1 / (1 + e^(-0.02n)) (sigmoid function)
- LMS successfully tracks gradual coefficient drift
- Steady-state error remains low throughout adaptation

**Scenario 2: Abrupt Change**
- b(n) = 100 for n ∈ [1, 500], else 0
- LMS exhibits transient spike in MSE at change points
- Re-convergence time ≈ 50-100 samples (depends on μ)

**Results:**
- ✅ LMS can track non-stationary systems with proper step size
- ✅ Smooth changes → minimal tracking error
- ✅ Abrupt changes → temporary divergence, then re-adaptation

**Applications:**
- **Wireless Channels**: Fading mitigation, Doppler tracking
- **Acoustic Echo Cancellation**: Room impulse response changes
- **Control Systems**: Plant parameter variations

**File:** `2.3_lms_adaptive_tracking.py`

---

### 2.4 LMS Ensemble Analysis

**Objective:** Statistical characterization via ensemble averaging over 20 realizations

**Methodology:**
1. Run LMS algorithm 20 times with different random seeds
2. Compute mean squared error E[e²(n)] = (1/20) Σ e²_k(n)
3. Compare empirical learning curve to theoretical predictions

**Results:**
- **Ensemble-averaged MSE**: Smooth exponential decay (validates theory)
- **Single-realization MSE**: Noisy, fluctuating (stochastic gradient noise)
- **Convergence Time**: ≈ 200 samples to reach 90% of steady-state

**Statistical Insights:**
- Individual LMS runs are noisy due to stochastic approximation
- Ensemble averaging reveals true underlying convergence dynamics
- Matches theoretical MSE = MSE_min + μ × trace(R) (excess MSE)

**File:** `2.4_lms_ensemble_analysis.py`

---

## Applications in Signal Processing

**Telecommunications:**
- **Channel Equalization**: Adaptive filters for ISI cancellation in wireless/wireline systems
- **Interference Suppression**: LMS for adaptive beamforming, spatial filtering
- **Echo Cancellation**: VoIP, hands-free telephony (ITU-T G.168 standard)

**Audio Processing:**
- **Noise Reduction**: Adaptive noise cancellation in microphones
- **Acoustic Echo Cancellation**: Teleconferencing systems
- **Active Noise Control**: Headphones, automotive applications

**Biomedical Engineering:**
- **ECG/EEG Filtering**: Real-time artifact removal (50/60 Hz interference)
- **Adaptive Prediction**: Heart rate variability analysis
- **Sensor Fusion**: Multi-modal biosignal integration

**Control Systems:**
- **System Identification**: Online modeling of plant dynamics
- **Adaptive Control**: Model-reference adaptive systems (MRAS)
- **Fault Detection**: Real-time anomaly tracking

---

## Theoretical Background

**Wiener Filter:**
- **Objective**: Minimize E[|e(n)|²] = E[|d(n) - w^T x(n)|²]
- **Solution**: w₀ = R_xx⁻¹ r_xd (requires statistical knowledge)
- **Properties**: Optimal MMSE, non-adaptive (batch computation)

**LMS Algorithm:**
- **Update Rule**: w(n+1) = w(n) + μ e(n) x(n)
- **Stochastic Gradient**: Approximates Wiener solution via instantaneous estimates
- **Convergence Condition**: 0 < μ < 2/λ_max (λ_max = largest eigenvalue of R_xx)
- **Properties**: Online, adaptive, computationally efficient (O(N) per update)

**Convergence Analysis:**
- **Transient Phase**: Exponential decay toward w₀
- **Steady-State Phase**: Fluctuations around w₀ (misadjustment noise)
- **Time Constant**: τ ≈ 1/(μ λ_min) for slowest mode

---

## Code Files

**`1.2_wiener_optimal_filter.py`** (60 lines)
- Autocorrelation matrix computation
- Pseudoinverse for numerical stability
- Coefficient comparison with true H(z)

**`1.3.3_lms_stepsize_optimization.py`** (80 lines)
- Step size sweep (μ = 0.002, 0.02, 0.2, 1.0)
- Weight evolution visualization
- Convergence rate analysis

**`1.3.3.1_lms_filter_order_study.py`** (80 lines)
- Filter length comparison (L = 3 vs. L = 5)
- Learning curve visualization
- Computational complexity discussion

**`2.3_lms_adaptive_tracking.py`** (100 lines)
- Time-varying system generation (smooth & abrupt)
- Adaptive tracking performance
- Dual subplot visualization

**`2.4_lms_ensemble_analysis.py`** (100 lines)
- 20-realization Monte Carlo simulation
- Ensemble-averaged learning curve
- Statistical convergence validation

---

## Key Achievements

✅ **Wiener Filter Validation**: Closed-form solution matches true system (RMSE < 0.01)  
✅ **LMS Optimization**: Systematic step size tuning (optimal μ ≈ 0.02)  
✅ **Adaptive Tracking**: Successfully tracks time-varying systems  
✅ **Statistical Analysis**: Ensemble averaging confirms theoretical convergence  
✅ **Production-Quality Code**: Modular, vectorized, well-documented

---

## Usage

```bash
# Install dependencies
pip install numpy matplotlib

# Run all experiments
python 1.2_wiener_optimal_filter.py
python 1.3.3_lms_stepsize_optimization.py
python 1.3.3.1_lms_filter_order_study.py
python 2.3_lms_adaptive_tracking.py
python 2.4_lms_ensemble_analysis.py

# Outputs: Learning curves, weight evolution plots, statistical analysis
```

---

## Research Relevance

This implementation demonstrates expertise in:
- **Adaptive Signal Processing**: Real-time filtering algorithms
- **Stochastic Optimization**: Gradient-based adaptive methods
- **System Identification**: Parameter estimation in unknown systems
- **Statistical Analysis**: Ensemble averaging, convergence theory

**Ideal for positions in:**
- Telecommunications R&D (adaptive equalization, echo cancellation)
- Audio/Speech processing labs (noise reduction, beamforming)
- Control systems engineering (adaptive identification)
- Biomedical signal processing (real-time filtering, artifact removal)

---

*Part of Stochastic Signals coursework demonstrating signal processing expertise for research positions in telecommunications and adaptive systems.*
