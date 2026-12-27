"""Small test circuits as diffusion strips.

A strip is (type, [node, gate, node, gate, node ...]): the diffusion runs through all
nodes, each gate is a channel between two of them. "*" is a node without a contact.
"""
from __future__ import annotations


class Circuit:
    def __init__(self, name):
        self.name, self.strips, self.inputs, self.outputs = name, [], [], []

    def inv(self, a, y):
        self.strips += [("pmos", ["vdd", a, y]), ("nmos", ["gnd", a, y])]

    def nand(self, a, b, y):
        self.strips += [("pmos", ["vdd", a, y]), ("pmos", ["vdd", b, y]), ("nmos", ["gnd", b, "*", a, y])]

    def nor(self, a, b, y):
        self.strips += [("nmos", ["gnd", a, y]), ("nmos", ["gnd", b, y]), ("pmos", ["vdd", b, "*", a, y])]

    def tgate(self, a, b, on, off):
        self.strips += [("nmos", [a, on, b]), ("pmos", [a, off, b])]

    def cinv(self, a, y, on, off):
        """Inverter that lets go of its output unless ``on`` is 1."""
        self.strips += [("pmos", ["vdd", a, "*", off, y]), ("nmos", ["gnd", a, "*", on, y])]

    def dff(self, d, q, clk, clkb, tag):
        m, mb, s = f"{tag}m", f"{tag}mb", f"{tag}s"
        self.tgate(d, m, clkb, clk)
        self.inv(m, mb)
        self.cinv(mb, m, clk, clkb)
        self.tgate(mb, s, clk, clkb)
        self.inv(s, q)
        self.cinv(q, s, clkb, clk)

    def transistors(self):
        """Ground truth: (type, gate, source, drain) with unique names for inner nodes."""
        out, k = [], 0
        for typ, p in self.strips:
            nodes = []
            for n in p[::2]:
                k += n == "*"
                nodes.append(f"_x{k}" if n == "*" else n)
            out += [(typ, p[2 * i + 1], nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]
        return out


def gates():
    c = Circuit("gates")
    c.inputs, c.outputs = ["a", "b", "c"], ["y"]
    c.nand("a", "b", "n1")
    c.nor("n1", "c", "n2")
    c.inv("n2", "y")
    return c


def shift(bits=2):
    c = Circuit(f"shift{bits}")
    c.inputs, c.outputs = ["d", "clk"], [f"q{bits - 1}"]
    c.inv("clk", "clkb")
    for i in range(bits):
        c.dff("d" if i == 0 else f"q{i - 1}", f"q{i}", "clk", "clkb", f"f{i}")
    return c


def counter(bits=2):
    """Ripple counter from toggle flip-flops."""
    c = Circuit(f"counter{bits}")
    c.inputs, c.outputs = ["clk"], [f"q{i}" for i in range(bits)]
    clk = "clk"
    for i in range(bits):
        c.inv(clk, f"cb{i}")
        c.inv(f"q{i}", f"qb{i}")
        c.dff(f"qb{i}", f"q{i}", clk, f"cb{i}", f"t{i}")
        clk = f"q{i}"
    return c


def reset_counter(bits=3):
    """Ripple counter with a reset, built the way old watch and melody chips do it.

    The complement of every clock is a NOR of clock and reset. During a reset both are low, so
    one of the two pass transistors of a latch stays on and only the better one decides.
    """
    c = Circuit(f"reset_counter{bits}")
    c.inputs, c.outputs = ["clk", "rst"], [f"q{i}" for i in range(bits)]
    c.nor("clk", "rst", "cb")
    clk, clkb = "clk", "cb"
    for i in range(bits):
        q, qb, s, sb = f"q{i}", f"qn{i}", f"s{i}", f"sb{i}"
        c.nor(q, "rst", qb)
        c.tgate(sb, q, clk, clkb)
        c.strips += [("pmos", ["vdd", clk, "*", qb, q]), ("nmos", ["gnd", clkb, "*", qb, q])]        # keeps q while clk is low
        c.tgate(q, s, clkb, clk)
        c.inv(s, sb)
        c.strips += [("pmos", ["vdd", clkb, f"_u{i}", "rst", f"_w{i}", sb, s]),
                     ("nmos", ["gnd", clk, f"_d{i}", "rst", s]), ("nmos", [f"_d{i}", sb, s])]
        clk, clkb = q, qb
    return c


def lfsr(bits=3):
    """Shift register fed by the XOR of its last two bits (built from four NANDs)."""
    c = Circuit(f"lfsr{bits}")
    c.inputs, c.outputs = ["clk"], [f"q{bits - 1}"]
    c.inv("clk", "clkb")
    a, b = f"q{bits - 2}", f"q{bits - 1}"
    c.nand(a, b, "w0")
    c.nand(a, "w0", "w1")
    c.nand(b, "w0", "w2")
    c.nand("w1", "w2", "fb")
    for i in range(bits):
        c.dff("fb" if i == 0 else f"q{i - 1}", f"q{i}", "clk", "clkb", f"f{i}")
    return c


ALL = {"gates": gates, "shift": shift, "counter": counter, "reset_counter": reset_counter, "lfsr": lfsr}
