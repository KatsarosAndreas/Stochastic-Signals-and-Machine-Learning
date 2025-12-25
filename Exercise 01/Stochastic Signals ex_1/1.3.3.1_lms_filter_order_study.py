import numpy as np
import matplotlib.pyplot as plt

# === 1. Παράμετροι Προσομοίωσης ===
NUM_SAMPLES = 1000
np.random.seed(0)
MU = 0.01  # Σταθερό βήμα μάθησης
NOISE_VARIANCE = 1.0

# === 2. Δημιουργία Σήματος Εισόδου και Εξόδου Αγνώστου Συστήματος ===
input_signal = np.random.normal(0, np.sqrt(NOISE_VARIANCE), NUM_SAMPLES)
# Συντελεστές του άγνωστου συστήματος H(z) = 1 - 0.4z^-1 - 4z^-2 + 0.5z^-3
h_true = np.array([1.0, -0.4, -4.0, 0.5])
# Υπολογισμός εξόδου d(n) μέσω του H(z)
desired_output = np.zeros(NUM_SAMPLES)
for n in range(NUM_SAMPLES):
    for k in range(len(h_true)):
        if n - k >= 0:
            desired_output[n] += h_true[k] * input_signal[n - k]

# === 3. Συνάρτηση Εκτέλεσης Αλγορίθμου LMS ===
def execute_lms(x, d, mu, filter_length):
    N = len(x)
    weights = np.zeros(filter_length)
    e_squared = np.zeros(N)
    for n in range(N):
        x_vector = np.array([x[n - k] if n - k >= 0 else 0.0 for k in range(filter_length)])
        y_pred = np.dot(weights, x_vector)
        error = d[n] - y_pred
        e_squared[n] = error ** 2
        weights += mu * error * x_vector
    return e_squared

# === 4. Εκτέλεση LMS για Διαφορετικά Μήκη Φίλτρου ===
filter_lengths = [3, 5]
# Αποθήκευση των αποτελεσμάτων
learning_curves = {}
for fl in filter_lengths:
    mse = execute_lms(input_signal, desired_output, MU, fl)
    learning_curves[fl] = mse

# === 5. Σχεδίαση Καμπύλης Μάθησης ===
plt.figure(figsize=(10, 6))
for fl, mse in learning_curves.items():
    plt.plot(mse, label=f'Φίλτρο με {fl} Συντελεστές')
plt.title('Καμπύλη Μάθησης LMS με μ = 0.01')
plt.xlabel('Δείγμα (n)')
plt.ylabel('Στιγμιαίο Τετραγωνικό Σφάλμα e²(n)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
