import numpy as np
import matplotlib.pyplot as plt

# === 1. Παράμετροι Προσομοίωσης ===
NUM_SAMPLES = 1000
MU = 0.01
FILTER_ORDER = 3  # Τάξη φίλτρου (4 συντελεστές)
np.random.seed(42)  # Αναπαραγωγιμότητα

# === 2. Δημιουργία Σήματος Εισόδου ===
input_signal = np.random.normal(0, 1, NUM_SAMPLES)

# === 3. Δημιουργία Χρονικά Μεταβαλλόμενου Συστηματος ===
def compute_desired_output(x, scenario="smooth"):
    N = len(x)
    d = np.zeros(N)
    h_coefficients = [1.0, -0.4, -4.0, 0.5]
    for n in range(N):
        # Καθορισμός του b(n) βάσει σεναρίου
        if scenario == "smooth":
            b_n = 1.0 / (1.0 + np.exp(-0.02 * (n + 1)))
        elif scenario == "abrupt":
            b_n = 100.0 if 1 <= (n + 1) <= 500 else 0.0
        else:
            b_n = 1.0
        d_n = b_n * x[n]
        for k in range(1, len(h_coefficients)):
            if n - k >= 0:
                d_n += h_coefficients[k] * x[n - k]
        d[n] = d_n
    return d

# === 4. Συνάρτηση Εκτέλεσης Αλγορίθμου LMS ===
def run_lms_algorithm(x, d, mu, filter_length):

# Εκτελεί τον αλγόριθμο LMS για την ταυτοποίηση ενός χρονικά μεταβαλλόμενου συστήματος.

    N = len(x)
    weights = np.zeros(filter_length)
    e_squared = np.zeros(N)
    weights_evolution = np.zeros((N, filter_length))
    for n in range(N):
        x_vector = np.array([x[n - k] if n - k >= 0 else 0.0 for k in range(filter_length)])
        y_pred = np.dot(weights, x_vector)
        error = d[n] - y_pred
        e_squared[n] = error ** 2
        weights += mu * error * x_vector
        weights_evolution[n] = weights
    return e_squared, weights_evolution

# === 5. Εκτέλεση LMS για Διαφορετικά Σενάρια ===
# Σενάριο 2.1: Ομαλή Μεταβολή
desired_output_smooth = compute_desired_output(input_signal, scenario="smooth")
e_squared_smooth, _ = run_lms_algorithm(input_signal, desired_output_smooth, MU, FILTER_ORDER + 1)
# Σενάριο 2.2: Ακαριαία Μεταβολή
desired_output_abrupt = compute_desired_output(input_signal, scenario="abrupt")
e_squared_abrupt, _ = run_lms_algorithm(input_signal, desired_output_abrupt, MU, FILTER_ORDER + 1)

# === 6. Σχεδίαση Καμπύλης Μάθησης ===
plt.figure(figsize=(14, 6))
# Καμπύλη για Ομαλή Μεταβολή
plt.subplot(1, 2, 1)
plt.plot(e_squared_smooth, color='brown', label='Ομαλή Μεταβολή')
plt.title('Καμπύλη Μάθησης LMS - Ομαλή Μεταβολή')
plt.xlabel('Δείγμα (n)')
plt.ylabel('Στιγμιαίο Τετραγωνικό Σφάλμα e²(n)')
plt.legend()
plt.grid(True)
# Καμπύλη για Ακαριαία Μεταβολή
plt.subplot(1, 2, 2)
plt.plot(e_squared_abrupt, color='purple', label='Ακαριαία Μεταβολή')
plt.title('Καμπύλη Μάθησης LMS - Ακαριαία Μεταβολή')
plt.xlabel('Δείγμα (n)')
plt.ylabel('Στιγμιαίο Τετραγωνικό Σφάλμα e²(n)')
plt.legend()
plt.grid(True)
plt.suptitle('Καμπύλες Μάθησης LMS για Ομαλή και Ακαριαία Μεταβολή του Συστήματος (μ = 0.01)', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()
