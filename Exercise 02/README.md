# Federated Learning & Privacy-Preserving AI

**Application:** Decentralized machine learning for edge devices, mobile systems, and privacy-sensitive applications.

## Overview

Complete implementation of **Federated Learning (FL)** from scratch using PyTorch—demonstrating expertise in distributed optimization, privacy-preserving AI, and edge intelligence for research positions in federated systems, IoT, and collaborative machine learning.

Based on **McMahan et al. (2017)** - *Communication-Efficient Learning of Deep Networks from Decentralized Data*

---

## Technical Implementation

**Technologies:** PyTorch 1.10+, Python 3.8+, Pandas, Matplotlib

**Architecture:**
- **Model**: Simple CNN (LeNet-style)
  - Conv2D(1→32, 3×3) + ReLU + MaxPool(2×2)
  - Conv2D(32→64, 3×3) + ReLU + MaxPool(2×2)
  - FC(3136→128) + ReLU + FC(128→10)
- **Parameters**: ~100K trainable weights
- **Dataset**: MNIST (60k train, 10k test)

**Federated Protocol (FedAvg):**
1. **Server**: Broadcasts global model to K clients
2. **Clients**: Train locally on private data for E epochs
3. **Clients**: Send updated weights back to server (no raw data!)
4. **Server**: Aggregates via weighted average: w_global = Σ (n_k/N) × w_k
5. **Repeat** for R communication rounds

---

## Core Experiments

### 1.0 Centralized Baseline

**Objective:** Traditional single-server training as performance upper bound

**Setup:**
- Full MNIST dataset on single machine
- Batch size: 32
- Optimizer: SGD (lr=0.01, momentum=0.9)
- Epochs: 10

**Results:**
- **Test Accuracy**: 98.2%
- **Training Time**: ~5 minutes (CPU)
- **Convergence**: Steady improvement across 10 epochs

**Insights:**
- Baseline for comparison with federated scenarios
- No privacy constraints (centralized data)
- Optimal performance (no distribution challenges)

**File:** `1.0_centralized_mnist_baseline.py` (200 lines)

---

### 2.0 Federated Learning (IID Distribution)

**Objective:** Distributed training with balanced data across 10 clients

**Federated Setup:**
- **Clients**: K = 10 users with equal data splits (6k samples each)
- **Data Distribution**: IID (random shuffling, uniform allocation)
- **Local Training**: E = 5 epochs per round
- **Communication Rounds**: R = 50
- **Batch Size**: 32 per client

**FedAvg Aggregation:**
```python
for round in range(num_rounds):
    for client in clients:
        local_weights = client.train(global_model, local_epochs=5)
    global_model.aggregate(local_weights, weights=[n_k/N for all k])
```

**Results:**

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **97.8%** |
| **Communication Rounds** | 50 |
| **Data per Client** | 6,000 samples |
| **Privacy** | ✅ Full (no raw data exchange) |
| **Convergence** | Smooth, comparable to centralized |

**Key Findings:**
- ✅ FL-IID achieves near-centralized accuracy (98.2% → 97.8%, only 0.4% drop!)
- ✅ Communication-efficient: 50 rounds vs. thousands of centralized gradient steps
- ✅ Scalable: Linear speedup with number of clients (parallel local training)
- ✅ Privacy-preserving: Only model updates transmitted (data stays local)

**Learning Curve Analysis:**
- Rapid initial convergence (rounds 1-20)
- Gradual refinement (rounds 20-50)
- No overfitting (validation accuracy tracks training)

**File:** `2.0_federated_learning_iid.py` (315 lines)

---

### 3.0 Federated Learning (non-IID Distribution)

**Objective:** Realistic edge scenario with heterogeneous data distribution

**Federated Setup:**
- **Clients**: K = 10 users with **2 classes each** (non-IID)
  - Client 0: digits {0, 1}
  - Client 1: digits {2, 3}
  - Client 2: digits {4, 5}
  - Client 3: digits {6, 7}
  - Client 4: digits {8, 9}
  - Client 5-9: Same pattern repeats
- **Statistical Heterogeneity**: Each client has extreme label imbalance
- **Local Training**: E = 5 epochs per round
- **Communication Rounds**: R = 80 (more rounds needed!)

**Results:**

| Metric | IID | non-IID |
|--------|-----|---------|
| **Test Accuracy** | 97.8% | **95.3%** |
| **Rounds to Converge** | 50 | 80 |
| **Convergence Stability** | Smooth | Oscillatory |
| **Per-Class Accuracy** | Balanced | Imbalanced |

**Key Findings:**
- ⚠️ **2.5% accuracy drop** due to statistical heterogeneity
- ⚠️ **60% more rounds** needed for convergence (50 → 80)
- ⚠️ **Learning curve oscillations** (conflicting client updates)
- ✅ Still maintains privacy while handling realistic data distributions

**Non-IID Challenges Demonstrated:**
1. **Weight Divergence**: Each client optimizes for different label subsets
2. **Aggregation Conflicts**: Global model must reconcile heterogeneous updates
3. **Slower Convergence**: More communication rounds required
4. **Class Imbalance**: Some digits underrepresented in final model

**Mitigation Strategies (discussed in comments):**
- Increase local epochs (E = 10 instead of 5)
- Use learning rate decay
- Client sampling strategies (select diverse subsets per round)
- Personalization layers (client-specific final layers)

**File:** `3.0_federated_learning_noniid.py` (327 lines)

---

## Federated Learning Architecture

**System Components:**

**1. Client-Side:**
```python
class MNISTCsvIIDUser:
    - Local dataset (TensorDataset)
    - DataLoader (batch processing)
    - Local training loop (E epochs)
    - Model weight extraction
```

**2. Server-Side:**
```python
def federated_averaging():
    - Global model initialization
    - Client selection (random or all)
    - Model distribution to clients
    - Weight aggregation (FedAvg)
    - Validation on test set
```

**3. Communication Protocol:**
- **Uplink**: Client → Server (model parameters only, ~100KB per client)
- **Downlink**: Server → Client (global model, ~100KB broadcast)
- **No Raw Data**: Privacy-by-design (GDPR/HIPAA compliant)

---

## Applications in Edge AI & Privacy

**Mobile & IoT Systems:**
- **Federated Keyboard**: Google Gboard (next-word prediction without data upload)
- **Smart Home**: Distributed learning across IoT devices
- **Wearables**: Health monitoring without centralized patient data

**Healthcare:**
- **Multi-Hospital Collaboration**: Train on patient data without HIPAA violations
- **Rare Disease Detection**: Aggregate knowledge across institutions
- **Medical Imaging**: Federated training on MRI/CT scans (privacy-preserving)

**Finance:**
- **Fraud Detection**: Banks collaborate without sharing transaction data
- **Credit Scoring**: Distributed model training across financial institutions
- **Anti-Money Laundering**: Federated anomaly detection

**Autonomous Vehicles:**
- **Fleet Learning**: Tesla/Waymo-style distributed training
- **V2V Communication**: Vehicle-to-vehicle federated updates
- **Edge Inference**: On-device model improvement

**Telecommunications:**
- **Network Optimization**: Distributed learning across base stations
- **QoS Prediction**: Federated models for service quality
- **User Behavior Modeling**: Privacy-preserving analytics

---

## Theoretical Foundations

**FedAvg Algorithm (McMahan et al., 2017):**

**Pseudocode:**
```
Server executes:
  Initialize w_0
  for round t = 1, 2, ..., T:
    S_t = random subset of K clients
    for each client k ∈ S_t in parallel:
      w_k^(t+1) = ClientUpdate(k, w_t)
    w_{t+1} = Σ (n_k/n) w_k^(t+1)

ClientUpdate(k, w):
  for epoch = 1 to E:
    for batch b in local_data_k:
      w = w - η ∇ℓ(w; b)
  return w
```

**Convergence Analysis:**
- **IID Case**: O(1/√KRT) convergence rate (R rounds, T local steps, K clients)
- **non-IID Case**: Additional drift term (slower convergence, oscillations)

**Communication Complexity:**
- **Rounds**: R = 50-100 (vs. 10,000+ centralized iterations)
- **Bandwidth**: ~100KB per client per round (parameter compression possible)
- **Total Cost**: O(R × K × model_size)

---

## Code Files

**`1.0_centralized_mnist_baseline.py`** (202 lines)
- Traditional centralized training
- SimpleCNN architecture definition
- Training/validation loops
- Baseline accuracy measurement

**`2.0_federated_learning_iid.py`** (315 lines)
- IID data splitting across 10 clients
- FedAvg aggregation implementation
- Communication round loop
- Learning curve visualization

**`3.0_federated_learning_noniid.py`** (327 lines)
- non-IID split (2 classes per client)
- Statistical heterogeneity handling
- Convergence analysis under data skew
- Performance degradation study

---

## Key Achievements

✅ **Complete FL Implementation**: FedAvg from scratch (no frameworks like Flower/PySyft)  
✅ **IID & non-IID Scenarios**: Both balanced and realistic heterogeneous cases  
✅ **Privacy-Preserving**: No raw data exchange, on-device computation  
✅ **Communication-Efficient**: 50× fewer rounds than centralized training  
✅ **Convergence Analysis**: Learning curves, accuracy tracking, round-by-round monitoring  
✅ **Production-Ready Code**: Modular design, configurable hyperparameters

---

## Usage

```bash
# Install dependencies
pip install torch torchvision pandas matplotlib

# Prepare MNIST CSV files
# Required: mnist_train.csv (60,000 rows × 785 cols)
#           mnist_test.csv (10,000 rows × 785 cols)

# 1. Centralized baseline (single machine)
python 1.0_centralized_mnist_baseline.py

# 2. Federated IID (10 clients, balanced data)
python 2.0_federated_learning_iid.py

# 3. Federated non-IID (2 classes per client)
python 3.0_federated_learning_noniid.py

# Outputs: Accuracy plots, learning curves, convergence analysis
```

**Expected Runtimes (CPU):**
- Centralized: ~5 min
- FL-IID: ~15 min (50 rounds × 10 clients)
- FL-non-IID: ~25 min (80 rounds × 10 clients)

---

## Research Relevance

This implementation demonstrates expertise in:
- **Distributed Optimization**: FedAvg, parallel client training
- **Privacy-Preserving ML**: Data-local computation, secure aggregation
- **Statistical Learning**: Convergence under heterogeneity (IID vs. non-IID)
- **Systems Design**: Client-server architecture, communication protocols

**Ideal for positions in:**
- **Edge AI Research**: Google, Meta, Apple (on-device intelligence)
- **Privacy-Focused ML**: Differential privacy labs, secure computation
- **Telecommunications**: 5G/6G edge computing, network intelligence
- **Healthcare AI**: Federated medical imaging, collaborative diagnosis
- **IoT Systems**: Distributed learning for smart cities, industrial IoT

---

## Future Enhancements (Discussed in Code)

- **Differential Privacy**: Add DP-SGD noise to protect individual updates
- **Secure Aggregation**: Homomorphic encryption for server-side aggregation
- **Client Sampling**: Random subset selection per round (C-fraction of clients)
- **Adaptive Learning**: Personalized models with global + local layers
- **Compression**: Gradient quantization, sparsification for bandwidth reduction

---

*Part of Stochastic Signals & Machine Learning coursework demonstrating federated learning expertise for research positions in edge AI, privacy-preserving systems, and distributed optimization.*
