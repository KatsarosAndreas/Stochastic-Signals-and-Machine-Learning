import numpy as np
import matplotlib.pyplot as plt

# === 1. Ορισμός Βασικών Παραμέτρων ===
NUM_SAMPLES = 1000  # Αριθμός δειγμάτων
FILTER_ORDER = 3    # Τάξη φίλτρου => 4 συντελεστές (w0, w1, w2, w3)
MU = 0.01           # Μέγεθος βήματος LMS
NUM_REALIZATIONS = 20  # Αριθμός υλοποιήσεων
seeds = np.random.randint(0, 10000, size=NUM_REALIZATIONS)  # Διαφορετικοί seeds για κάθε υλοποίηση

# === 2. Δημιουργία Χρονικά Μεταβαλλόμενου Συστηματος ===
def compute_desired_output(x, scenario="smooth"):

    N = len(x)
    d = np.zeros(N)
    h_coefficients = [1.0, -0.4, -4.0, 0.5]
    for n in range(N):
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

# === 3. Συνάρτηση Εκτέλεσης Αλγορίθμου LMS ===
def run_lms(x, d, mu, filter_length):

    N = len(x)
    weights = np.zeros(filter_length)
    e_squared = np.zeros(N)
    for n in range(N):
        x_vector = np.array([x[n - k] if (n - k) >= 0 else 0.0 for k in range(filter_length)])
        y_pred = np.dot(weights, x_vector)
        error = d[n] - y_pred
        e_squared[n] = error ** 2
        weights += mu * error * x_vector
    return e_squared

# === 4. Εκτέλεση Πειράματος για 20 Υλοποιήσεις ===
scenario = "smooth"  # Επιλογή σεναρίου μεταβολής (μπορεί να αλλάξει σε "abrupt")
all_e2 = np.zeros((NUM_REALIZATIONS, NUM_SAMPLES))
for r in range(NUM_REALIZATIONS):
    np.random.seed(seeds[r])
    x = np.random.normal(0, 1, NUM_SAMPLES)
    d = compute_desired_output(x, scenario=scenario)
    e_squared = run_lms(x, d, MU, FILTER_ORDER + 1)
    all_e2[r, :] = e_squared

# === 5. Υπολογισμός Μέσου Όρου των e^2(n) ===
mean_e2 = np.mean(all_e2, axis=0)

# === 6. Σχεδίαση Καμπύλης Μάθησης ===
plt.figure(figsize=(14, 7))

plt.plot(mean_e2, color='red', linewidth=2, label='Μέσος Όρος e²(n)')
plt.title(f'Καμπύλη Μάθησης LMS: Μέσος Όρος σε {NUM_REALIZATIONS} Υλοποιήσεις\n'
          f'Σενάριο: {"Ομαλή" if scenario == "smooth" else "Ακαριαία"} Μεταβολή, μ = {MU}, L = {FILTER_ORDER + 1}')
plt.xlabel('Δείγμα (n)')
plt.ylabel('Στιγμιαίο Τετραγωνικό Σφάλμα e²(n)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
