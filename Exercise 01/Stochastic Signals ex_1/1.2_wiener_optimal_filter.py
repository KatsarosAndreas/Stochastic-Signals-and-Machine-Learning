import numpy as np

# --- 1. Αρχικοποίηση παραμέτρων ---
N = 1000
np.random.seed(0)
sigma_x = 1             # Διασπορά λευκού θορύβου
L = 3
filter_length = L + 1   # Αριθμός συντελεστών του FIR φίλτρου

# --- 2. Δημιουργία του σήματος εισόδου x(n) ---
x = np.random.normal(0, np.sqrt(sigma_x), N)

# --- 3. Υπολογισμός της εξόδου του "αγνώστου" συστήματος d(n) ---
# H(z) = 1 - 0.4z^-1 - 4z^-2 + 0.5z^-3
# d(n) = x(n) - 0.4x(n-1) - 4x(n-2) + 0.5x(n-3)

d = np.zeros(N)
for n in range(N):
    d[n] = x[n]
    if n - 1 >= 0:
        d[n] -= 0.4 * x[n - 1]
    if n - 2 >= 0:
        d[n] -= 4.0 * x[n - 2]
    if n - 3 >= 0:
        d[n] += 0.5 * x[n - 3]

# --- 4. Δημιουργία του πίνακα X (επαναληπτική αναπαράσταση του x) ---
X = np.zeros((N, filter_length))
for n in range(N):
    for k in range(filter_length):
        if n - k >= 0:
            X[n, k] = x[n - k]
        else:
            X[n, k] = 0.0

# --- 5. Υπολογισμός του βέλτιστου Wiener φίλτρου w0 ---
X_trans = X.T
R_xx = X_trans @ X
r_xd = X_trans @ d

# np.linalg.pinv για αντίστροφο
w0 = np.linalg.pinv(R_xx) @ r_xd

# --- 6. Εμφάνιση αποτελεσμάτων ---
print("Εκτιμηθέντες συντελεστές Wiener w0:")
for i, coef in enumerate(w0):
    print(f"w0[{i}] = {coef:.4f}")

# (Προαιρετικό) σύγκριση με πραγματικούς H(z)
true_coeffs = [1.0, -0.4, -4.0, 0.5]
print("\nΠραγματικοί συντελεστές του H(z):")
for i, coef in enumerate(true_coeffs):
    print(f"h[{i}] = {coef}")
