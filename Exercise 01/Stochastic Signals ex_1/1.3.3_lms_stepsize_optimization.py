import numpy as np
import matplotlib.pyplot as plt
# === 1. Παράμετροι Προσομοίωσης ===
NUM_SAMPLES = 1000
np.random.seed(0)
NOISE_VARIANCE = 1.0
SYSTEM_ORDER = 3
FILTER_LENGTH = SYSTEM_ORDER + 1
INITIAL_WEIGHTS = np.zeros(FILTER_LENGTH)

# Καθορισμός βήματος μάθησης
MU_MAX = 2.0  # Θεωρητικό άνω όριο για λευκό θόρυβο
mu_values = [0.001 * MU_MAX, 0.01 * MU_MAX, 0.1 * MU_MAX, 0.5 * MU_MAX]


# === 2. Δημιουργία Σήματος Εισόδου και Εξόδου ===
input_signal = np.random.normal(0, np.sqrt(NOISE_VARIANCE), NUM_SAMPLES)
# Συντελεστές του "αγνώστου" συστήματος H(z)
h_true = np.array([1.0, -0.4, -4.0, 0.5])
# Υπολογισμός εξόδου d(n) μέσω του H(z)
desired_output = np.zeros(NUM_SAMPLES)
for n in range(NUM_SAMPLES):
    for k in range(FILTER_LENGTH):
        if n - k >= 0:
            desired_output[n] += h_true[k] * input_signal[n - k]


# === 3. Εκτέλεση Αλγορίθμου LMS για Κάθε Τιμή Βήματος ===
results = {}
for mu in mu_values:
    weights = INITIAL_WEIGHTS.copy()  # Αρχικοποίηση συντελεστών
    weights_evolution = np.zeros((NUM_SAMPLES, FILTER_LENGTH))  # Καταγραφή εξέλιξης
    for n in range(NUM_SAMPLES):
        x_vector = np.array([input_signal[n - k] if n - k >= 0 else 0.0 for k in range(FILTER_LENGTH)])
        y_pred = np.dot(weights, x_vector)
        error = desired_output[n] - y_pred
        weights += mu * error * x_vector
        weights_evolution[n] = weights
    results[mu] = weights_evolution


# === 4. Σύγκριση και Οπτικοποίηση Αποτελεσμάτων ===
# Εκτύπωση τελικών συντελεστών για κάθε μ
print("=== Τελικοί Συντελεστές LMS για Διάφορες Τιμές Βήματος ===\n")
for mu, evolution in results.items():
    final_weights = evolution[-1]
    print(f"Μέγεθος βήματος μ = {mu:.4f}")
    for idx, coef in enumerate(final_weights):
        print(f"  w_lms[{idx}] = {coef:.4f}")
    print()


# Οπτικοποίηση εξέλιξης συντελεστών
fig, axes = plt.subplots(len(mu_values), 1, figsize=(12, 10), sharex=True)
for idx, mu in enumerate(mu_values):
    ax = axes[idx]
    for coef_idx in range(FILTER_LENGTH):
        ax.plot(results[mu][:, coef_idx], label=f'w[{coef_idx}]')
    ax.hlines(h_true, 0, NUM_SAMPLES, colors='r', linestyles='dashed', label='h_true')
    ax.set_title(f'Εξέλιξη Συντελεστών για μ = {mu:.4f}')
    ax.set_ylabel('Τιμή Συντελεστή')
    ax.legend(loc='upper right')
    ax.grid(True)
axes[-1].set_xlabel('Δείγματα')
plt.tight_layout()
plt.show()
