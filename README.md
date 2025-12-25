# Stochastic Signals & Machine Learning

Advanced implementations of **adaptive filtering**, **federated learning**, and **distributed machine learning**—critical expertise for telecommunications R&D, edge computing, and privacy-preserving AI systems.

## Overview

This repository demonstrates proficiency in **stochastic signal processing**, **adaptive algorithms**, and **decentralized learning**—foundational skills for positions in signal processing labs, telecommunications research, IoT systems, and collaborative AI platforms.

**Key Focus Areas:**
- **Adaptive Filtering**: Wiener optimal filters, LMS algorithm for system identification
- **Federated Learning**: Privacy-preserving distributed training (IID & non-IID)
- **Convergence Analysis**: Ensemble averaging, learning curves, parameter optimization
- **Edge Intelligence**: Decentralized model aggregation (FedAvg)

---

## Projects

### Exercise 1: Adaptive Filtering & LMS Algorithms (Python)
**Technologies:** NumPy, Matplotlib, Adaptive Signal Processing  
**Application:** Channel equalization, noise cancellation, system identification

Implementation of classical and modern adaptive filtering techniques for real-time signal processing—essential for telecommunications, acoustic echo cancellation, and sensor fusion.

**Core Implementations:**
1. **Wiener Optimal Filter** (1.2): Closed-form solution for FIR system identification
2. **LMS Step Size Optimization** (1.3.3): Convergence analysis across μ = 0.001-0.5
3. **LMS Filter Order Study** (1.3.3.1): Performance vs. complexity tradeoffs (3-5 coefficients)
4. **LMS Adaptive Tracking** (2.3): Time-varying system identification (smooth vs. abrupt changes)
5. **LMS Ensemble Analysis** (2.4): Statistical convergence via 20-realization averaging

---

### Exercise 2: Federated Learning & Distributed Training (Python)
**Technologies:** PyTorch, Federated Averaging (FedAvg), CNN (LeNet-style)  
**Task:** MNIST classification with decentralized training across 10 clients

Comprehensive implementation of **Federated Learning** (McMahan et al., 2017)—demonstrating expertise in privacy-preserving machine learning, distributed optimization, and edge AI systems.

**Core Experiments:**
1. **Centralized Baseline** (1.0): Traditional single-server training (98%+ accuracy)
2. **Federated IID** (2.0): FedAvg with balanced data distribution (convergence analysis)
3. **Federated non-IID** (3.0): Heterogeneous clients (2 classes per client)—realistic edge scenario

**Federated Learning Pipeline:**
- **Client-Side**: Local SGD training on private data (E local epochs)
- **Server-Side**: Model aggregation via weighted averaging (FedAvg)
- **Communication**: Model parameter exchange (no raw data sharing)
- **Privacy**: Data remains on-device (privacy-by-design)

**Architecture:**
- **Model**: Simple CNN (Conv2D → MaxPool → Conv2D → MaxPool → FC → Softmax)
- **Clients**: 10 federated users with TensorDataset loaders
- **Aggregation**: FedAvg (weighted by local dataset size)
- **Optimization**: Local SGD with adaptive learning rate


---
---

## Installation & Usage

**Exercise 1 (Adaptive Filtering):**
```bash
pip install numpy matplotlib

# Run experiments
python 1.2_wiener_optimal_filter.py
python 1.3.3_lms_stepsize_optimization.py
python 1.3.3.1_lms_filter_order_study.py
python 2.3_lms_adaptive_tracking.py
python 2.4_lms_ensemble_analysis.py
```

**Exercise 2 (Federated Learning):**
```bash
pip install torch torchvision pandas matplotlib

# Centralized baseline
python 1.0_centralized_mnist_baseline.py

# Federated IID (10 clients, balanced data)
python 2.0_federated_learning_iid.py

# Federated non-IID (2 classes per client)
python 3.0_federated_learning_noniid.py
```

**Data Requirements:**
- MNIST CSV files: `mnist_train.csv`, `mnist_test.csv` (785 columns: label + 784 pixels)

---


## Institution

**University of Patras**  
**Department of Electrical and Computer Engineering**  
**Student ID:** 1084522  
**Course:** Stochastic Signals & Machine Learning

---

*Demonstrating expertise in adaptive filtering and federated learning for research positions in telecommunications, edge AI, and privacy-preserving machine learning systems.*
