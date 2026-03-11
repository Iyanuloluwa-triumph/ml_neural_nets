import scipy
import scipy.optimize as op

result = op.linprog(
    [50, 80],
    A_ub= [[5, 2], [-10, -12]],
    b_ub = [-20, -90]
)

print(result)