"""Names for combinational functions."""
from __future__ import annotations

from .switch import truth


def sop(cubes, neg=False):
    t = ["&".join(("" if w else "~") + f"n{v}" for v, w in sorted(c)) or "1" for c in sorted(cubes, key=sorted)]
    s = "|".join(f"({x})" if "&" in x and len(t) > 1 else x for x in t) or "0"
    return f"~({s})" if neg else s


def classify(dr, k):
    v = dr.inputs
    n = len(v)
    if k == "tristate":
        data = [x for x in v if all(any(x == a for a, _ in c) for c in dr.on1) and all(any(x == a for a, _ in c) for c in dr.on0)]
        return "TRI_INV" if len(dr.on1) == len(dr.on0) == 1 and data else "TRISTATE"
    f = truth(dr.on1, v)
    size, full = 1 << n, (1 << (1 << n)) - 1
    if n == 1:
        return "INV" if f == 1 else "BUF"
    allhi, alllo = 1 << (size - 1), 1
    named = {full ^ allhi: "NAND", alllo: "NOR", allhi: "AND", full ^ alllo: "OR"}
    if f in named:
        return f"{named[f]}{n}"
    par = sum(1 << i for i in range(size) if bin(i).count("1") % 2)
    if f == par:
        return f"XOR{n}"
    if f == full ^ par:
        return f"XNOR{n}"
    pd = sorted((len(c) for c in dr.on0), reverse=True)
    pu = sorted((len(c) for c in dr.on1), reverse=True)
    if all(w == 1 for c in dr.on0 for _, w in c) and sum(pd) == n:
        return "AOI" + "".join(map(str, pd))
    if all(w == 0 for c in dr.on1 for _, w in c) and sum(pu) == n:
        return "OAI" + "".join(map(str, pu))
    return f"COMPLEX{n}"
