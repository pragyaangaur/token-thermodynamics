"""Independent symbolic checks for the analytic steps in the temperature ratio."""

import sympy as sp

x, m = sp.symbols("x m", positive=True)


def equal(lhs, rhs):
    err = sp.simplify(sp.expand(lhs - rhs))
    assert err == 0, err


q = m / (m + sp.exp(x))
C = x * x * q * (1 - q)
equal(-x * C.diff(x) / C, x * (sp.exp(x) - m) / (sp.exp(x) + m) - 2)
for number in [1, 2, 10, 1024, 10**8]:
    roots = [
        sp.nsolve(x * sp.tanh((x - sp.log(number)) / 2) - j, float(sp.log(number)) + 1)
        for j in [2, 3]
    ]
    assert roots[1] > roots[0] > sp.log(number)
    print("Token multiplicity, ratio", number, round(float(roots[1] / roots[0]), 6))
