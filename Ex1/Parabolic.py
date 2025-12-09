import matplotlib.pyplot as plt
import numpy as np

" Eισαγωγή δεδομένων αρχείου σε πίνακα "
data = np.loadtxt('sea_level_trend_boston.txt')
x = data[:, 0] # τιμές x
y = data[:, 1] # τιμές y
n = len(x) # πλήθος μετρήσεων

" Μαθηματικό μοντέλο παραβολής: y = a0 + a1 * x + a2 * x^2 "
m = 3 # ανεξάρτητες καθοριστικές παράμετροι
r = n - m # βαθμοί ελευθερίας

" Υπολογισμός του πίνακα σχεδιασμού Α "
A = np.zeros((n, m), dtype = np.float64) # αρχικοποίηση πίνακα Α

A[:, 0] = np.array(np.ones(n)) # υπολογισμός της πρώτης στήλης του Α
A[:, 1] = np.array([x]) # υπολογισμός της δεύτερης στήλης του Α
A[:, 2] = np.array([x**2]) # υπολογισμός της τρίτης στήλης του Α
np.set_printoptions(formatter = {'float':'{: 0.3f}'.format})
print("\n\tΠίνακας Α:")
print(A, A.shape, A.dtype)

At = np.zeros((m, n), dtype = np.float64) # αρχικοποίηση ανάστροφου πίνακα Α
At = A.T # ανάστροφος πίνακας Α
print("\n\tΠίνακας Α^Τ:")
print(At, At.shape, At.dtype)

" Υπολογισμός του διανύσματος l "
l = y.reshape(n, 1) # διάνυσμα μετρήσεων
print("\n\tΔιάνυσμα l:")
print(l, l.shape, l.dtype)

" Υπολογισμός της λύσης Χ "
N = np.matmul(At, A) # υπολογισμός του πίνακα Ν
print("\n\tΠίνακας N:")
print(N, N.shape, N.dtype)

Ninv = np.linalg.inv(N) # αντιστροφή του πίνακα Ν
print("\n\tΠίνακας N^-1:")
print(Ninv, Ninv.shape, Ninv.dtype)

u = np.matmul(At, l) # υπολογισμός του διανύσματος u
print("\n\tΔιάνυσμα u:")
print(u, u.shape, u.dtype)

X = np.matmul(Ninv, u)
print("\n\tΛύση X:")
print(X, X.shape, X.dtype)

" Υπολογισμός του a-posteriori τυπικού σφάλματος της μονάδας βάρους "
v = np.matmul(A, X) - l # υπολογισμός υπολοίπων
print("\n\tΔιάνυσμα v:")
print(v, v.shape, v.dtype)

s0 = np.sqrt(np.matmul(v.T, v) / r).squeeze()
print('\n\tσ0 = \u00b1 %.4f' % s0)

" Υπολογισμός του πίνακα μεταβλητοτήτων-συμμεταβλητοτήτων "
Vx = s0 * s0 * Ninv
np.set_printoptions(precision = 6)
print("\n\tΠίνακας Vx:")
print(Vx, Vx.shape, Vx.dtype)

# υπολογισμός των σφαλμάτων των παραμέτρων
sa0 = np.sqrt(Vx[0][0])
sa1 = np.sqrt(Vx[1][1])
sa2 = np.sqrt(Vx[2][2])
print('\n\tσ_a0 = \u00b1 %.4f\n\tσ_a1 = \u00b1 %.4f\n\tσ_a2 = \u00b1 %.4f' % (sa0, sa1, sa2))

" Υπολογισμός βέλτιστης παραβολής "
x_opt = np.linspace(min(x), max(x), num = 200)
y_opt = X[0] + X[1] * x_opt + X[2] * x_opt**2

" Γράφημα "
plt.scatter(x, y, marker = '.', label = 'points')
plt.plot(x_opt, y_opt, c = 'Red', ls = '-', lw = '1', label = 'best-fit parabola')
plt.grid(c = 'Gray', ls = '--', lw = 0.4)
plt.title('Parabola fitting')
plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.show()
