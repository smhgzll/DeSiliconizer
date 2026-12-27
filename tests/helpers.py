from desiliconizer.ir.model import Design, Evidence, Net, Transistor


def design(c):
    """A Design straight from a circuit description, without any image."""
    ids, ts = {"gnd": 0, "vdd": 1}, []
    for i, (t, g, s, d) in enumerate(c.transistors()):
        for n in (g, s, d):
            ids.setdefault(n, len(ids))
        ts.append(Transistor(i, t, ids[g], ids[s], ids[d], 10, 5, (i * 10, 0, i * 10 + 5, 5), Evidence("image", 1)))
    kind = {"vdd": "power", "gnd": "ground"}
    return Design(c.name, [Net(i, n, kind.get(n, "signal")) for n, i in ids.items()], ts), ids
