"""Independent check in 40-digit arithmetic (needs mpmath). Usage: python3 verify.py rules/degree33_376.txt

Addition theorem: a rule is exact up to degree d if and only if
sum_ij w_i w_j P_l(x_i . x_j) = 0 for l = 1..d, and sum_i w_i = 1.
"""
import re, sys
from mpmath import mp, mpf, sqrt
mp.dps = 40
f = sys.argv[1]
d = int(re.search(r"degree(\d+)_", f).group(1))
P = []
for line in open(f):
    x, y, z, w = map(mpf, line.split())
    n = sqrt(x*x + y*y + z*z)
    P.append((x/n, y/n, z/n, w))
S = [mpf(0)] * (d + 2)
tmax = mpf(-1)
c = [(mpf(2*l - 1)/l, mpf(l - 1)/l) for l in range(1, d + 2)]
for i, p in enumerate(P):
    for j in range(i + 1):
        q = P[j]
        t = p[0]*q[0] + p[1]*q[1] + p[2]*q[2]
        k = p[3]*q[3]*(1 if i == j else 2)
        if i != j and t > tmax: tmax = t
        a, b = mpf(1), t
        S[0] += k; S[1] += k*t
        for l in range(2, d + 2):
            u, v = c[l - 1]
            a, b = b, u*t*b - v*a
            S[l] += k*b
r = [sqrt(abs(s)*(2*l + 1)) for l, s in enumerate(S)]
print(f"{f}: {len(P)} points, degree {d}")
print("  sum of weights - 1   %.1e" % float(sum(p[3] for p in P) - 1))
print("  smallest weight * N  %.4f" % float(min(p[3] for p in P)*len(P)))
print("  smallest distance    %.4f" % float(sqrt(2 - 2*tmax)))
print("  max residual l=1..%d %.1e" % (d, float(max(r[1:d + 1]))))
print("  residual at l=%d     %.1e  (not zero: the degree is exactly %d)" % (d + 1, float(r[d + 1]), d))
