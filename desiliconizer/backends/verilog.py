"""Verilog at three levels, from most literal to most interpreted.

switch_level.v       every extracted transistor as a switch: simulation only
gate_level.v         extracted logic: gates and storage nodes, synthesizable
reconstructed_rtl.v  INFERRED behaviour: edge-triggered registers, counters, shift registers

Storage is modelled in one fast system clock domain ("oversampled"). The original ripple
clocks then need no global clock nets and cause no hold problems in an FPGA. The system clock
must be much faster than the chip's own clock, which is easy: these chips run at kilohertz.

Gates that feed each other form a latch as well. One gate of each such loop gets a register of the
same clock, in both descriptions alike. If a loop is released from both sides at the same moment,
which side wins depends on the devices of the real chip; here it is always the same one.
"""
from __future__ import annotations

from ..recon.model import REASONS
from . import backend, net_names, write_text

PRIM = {"INV": "not", "NAND": "nand", "NOR": "nor"}


def lit(nm, v, w):
    return nm[v] if w else f"~{nm[v]}"


def expr(nm, cubes):
    if not cubes:
        return "1'b0"
    t = [" & ".join(lit(nm, v, w) for v, w in sorted(c)) or "1'b1" for c in sorted(cubes, key=sorted)]
    return " | ".join(f"({x})" if len(t) > 1 and "&" in x else x for x in t)


def _head(name, what, model):
    return [f"// {name}: {what}", "// Written by DeSiliconizer. Do not edit; change the project annotations and run again.",
            f"// Explained nets: {len(model.comb) + len(model.keep)} of {len(model.comb) + len(model.keep) + len(model.cuts)}. "
            f"Unexplained nets are inputs of this module.", "`timescale 1ns/1ps", "`default_nettype none", ""]


def _ports(m, nm, outs, clock=True):
    p = ["    input  wire clk_sys"] if clock else []
    p += [f"    input  wire {nm[n]}" for n in sorted(m.cuts)]
    p += [f"    output wire {nm[n]}{'_o' if o else ''}" for n, o in outs]
    return ",\n".join(p)


def _cut_table(m, nm):
    if not m.cuts:
        return []
    return ["// Inputs caused by gaps in the extraction or by the chip's own pins:"] + \
        [f"//   {nm[n]}: {REASONS.get(r, r)}" for n, r in sorted(m.cuts.items())] + [""]


def init_values(m):
    """Start values under which the latch model and the register model agree."""
    init = {n: 0 for n in m.keep}
    init.update({f.master: int(f.inverted) for f in m.flops.values()})
    return init


LOOP = "loop through ordinary gates: its value returns one system clock later"


def looped(nm, n, value, start):
    """A gate that closes a loop, as a register of the system clock."""
    q = f"{nm[n]}_q"
    return [f"reg {q}; initial {q} = 1'b{start}; always @(posedge clk_sys) {q} <= {value};"
            f" assign {nm[n]} = {q};  // {LOOP}"]


def at_rest(m, init, limit=200):
    """Values of the gates that close a loop, settled with all inputs low: a start without a pulse."""
    v = dict.fromkeys((*m.cuts, *m.comb), 0) | init | ({m.vdd: 1} if m.vdd is not None else {})
    back = m.feedback()
    order = [n for n in m.order(back) if n not in back]
    now = lambda n: int(any(all(v.get(q, 0) == w for q, w in c) for c in m.comb[n].on1))          # noqa: E731
    for _ in range(limit if back else 0):
        for n in order:
            v[n] = now(n)
        new = {n: now(n) for n in back}
        if all(v[n] == w for n, w in new.items()):
            break
        v.update(new)
    return {n: v[n] for n in back}


KEEP = """// A storage node of the chip: set, reset or left alone.
module dsi_keep #(parameter INIT = 1'b0) (input wire clk, input wire set, input wire rst, output reg q);
    initial q = INIT;
    always @(posedge clk)
        if (set) q <= 1'b1;
        else if (rst) q <= 1'b0;
endmodule
"""


def gate_level(d, m):
    nm, init = net_names(d), init_values(m)
    outs = [(n, False) for n in m.outputs]
    name = f"{ident(d.name)}_gates"
    o = _head(name, "extracted logic (gates and storage nodes)", m) + _cut_table(m, nm)
    o += [f"module {name} (", _ports(m, nm, outs), ");"]
    o += [f"wire {nm[n]};" for n in sorted({*m.comb, *m.keep} - {n for n, _ in outs})]
    back = at_rest(m, init)
    for n in m.order():
        c = m.comb[n]
        if n in back:
            o += [f"// {c.kind}, confidence {c.conf:.2f}", *looped(nm, n, expr(nm, c.on1), back[n])]
            continue
        base = c.kind.rstrip("0123456789")
        note = f"  // confidence {c.conf:.2f}"
        ins = sorted({v for q in c.on1 | c.on0 for v, _ in q})
        if base in PRIM:
            o.append(f"{PRIM[base]} g_{nm[n]} ({nm[n]}, {', '.join(nm[v] for v in ins)});{note}")
        else:
            o.append(f"assign {nm[n]} = {expr(nm, c.on1)};  // {c.kind},{note[4:]}")
    for n, k in sorted(m.keep.items()):
        o.append(f"dsi_keep #(.INIT(1'b{init[n]})) k_{nm[n]} (.clk(clk_sys), .set({expr(nm, k.on1)}), .rst({expr(nm, k.on0)}), "
                 f".q({nm[n]}));  // {'latch' if k.static else 'charge storage'}, confidence {k.conf:.2f}")
    return "\n".join(o + ["endmodule", "", KEEP, "`default_nettype wire"])


def ident(s):
    s = "".join(c if c.isalnum() else "_" for c in s)
    return s if s[:1].isalpha() else "chip_" + s


def needed(m):
    """Nets the register view still needs once the master latches are gone."""
    use, todo = set(), [*m.flops, *m.outputs]
    while todo:
        n = todo.pop()
        if n in use:
            continue
        use.add(n)
        if n in m.flops:
            todo += m.flops[n].inputs
        elif n in m.comb:
            todo += [v for c in m.comb[n].on1 for v, _ in c]
        elif n in m.keep:
            todo += [v for c in m.keep[n].on1 | m.keep[n].on0 for v, _ in c]
    lone = [n for n in m.keep if n not in m.flops and n not in {f.master for f in m.flops.values()}]
    if not set(lone) <= use:
        for n in lone:
            if n not in use:
                sub = needed_from(m, n, use)
                use |= sub
    return use


def needed_from(m, n, have):
    use, todo = set(), [n]
    while todo:
        q = todo.pop()
        if q in use or q in have:
            continue
        use.add(q)
        g = m.comb.get(q) or m.keep.get(q)
        if q in m.flops:
            todo += m.flops[q].inputs
        elif g:
            todo += [v for c in g.on1 | g.on0 for v, _ in c]
    return use


def rtl(d, m):
    nm, init, use = net_names(d), init_values(m), needed(m)
    outs = [(n, False) for n in m.outputs]
    out_set = {n for n, _ in outs}
    name = f"{ident(d.name)}_rtl"
    o = _head(name, "INFERRED register-transfer description", m)
    o += ["// Registers replace master/slave latch pairs. This is an interpretation of the extracted",
          "// logic; testbench.v compares it with gate_level.v cycle by cycle.", ""] + _cut_table(m, nm)
    o += [f"module {name} (", _ports(m, nm, outs), ");"]
    comb = [n for n in m.order() if n in use]
    o += [f"wire {nm[n]};" for n in sorted(m.keep) if n in use and n not in m.flops and n not in out_set]
    o += [f"reg {nm[n]}{'_r' if n in out_set else ''}, {nm[n]}_next;" for n in sorted(m.flops)]
    o += [f"wire {nm[n]};" for n in comb if n not in out_set]
    back = at_rest(m, init)
    for n in comb:
        value = expr(nm, m.comb[n].on1)
        o += looped(nm, n, value, back[n]) if n in back else [f"assign {nm[n]} = {value};"]
    clocks = {}
    for n, f in m.flops.items():
        clocks.setdefault((f.clock, f.rising), []).append(n)
    if clocks:
        o += ["", "// Edge detectors for the chip's internal clocks"]
        for c in sorted({c for c, _ in clocks}):
            o += [f"reg {nm[c]}_was; initial {nm[c]}_was = 1'b0; reg {nm[c]}_seen; initial {nm[c]}_seen = 1'b0;",
                  f"always @(posedge clk_sys) begin {nm[c]}_was <= {nm[c]}; {nm[c]}_seen <= 1'b1; end"]
    named = {}
    for b in d.blocks:
        if b.type in ("ripple_counter", "shift_register", "lfsr", "toggle_ff"):
            for i, n in enumerate(b.members["bits"]):
                named.setdefault(n, (b, i))
    seen = set()
    for (c, rising), nets in sorted(clocks.items()):
        edge = f"{nm[c]}_seen & {'' if rising else '~'}{nm[c]} & {'~' if rising else ''}{nm[c]}_was"
        for n in sorted(nets):
            if n in named and named[n][0].name not in seen:
                b = named[n][0]
                seen.add(b.name)
                o += ["", f"// {b.type} {b.name}: {', '.join(f'{k}={v}' for k, v in b.params.items())} ({b.ev.note}; confidence {b.ev.conf:.2f})"]
            f = m.flops[n]
            q = nm[n] if n not in out_set else f"{nm[n]}_r"
            force = "".join(f"if ({expr(nm, cs)}) {q} <= 1'b{v}; else " for cs, v in ((f.aset, 1), (f.areset, 0)) if cs)
            load = f"{nm[n]}_next <= {expr(nm, f.on1)};          // data as seen just before the edge"
            if f.on0 is not None:                        # an enable: the master keeps what it has, and only listens before the edge
                x = f"{nm[n]}_next <= 1'b"
                load = "".join(f"if ({expr(nm, cs)}) {x}{v}; else " for cs, v in ((f.aset, 1), (f.areset, 0)) if cs) + \
                    f"if ({'~' if rising else ''}{nm[c]}) begin if ({expr(nm, f.on1)}) {x}1; else if ({expr(nm, f.on0)}) {x}0; end"
            o += [f"initial begin {q} = 1'b0; {nm[n]}_next = 1'b0; end"
                  + (f" assign {nm[n]} = {q};" if n in out_set else ""),
                  "always @(posedge clk_sys) begin", f"    {load}",
                  f"    {force}if ({edge}) {q} <= {nm[n]}_next;", "end"]
    rest = [n for n in sorted(m.keep) if n in use and n not in m.flops]
    if rest:
        o += ["", "// Storage nodes that do not pair up into registers"]
        for n in rest:
            k = m.keep[n]
            o.append(f"dsi_keep #(.INIT(1'b{init[n]})) k_{nm[n]} (.clk(clk_sys), .set({expr(nm, k.on1)}), .rst({expr(nm, k.on0)}), .q({nm[n]}));")
    return "\n".join(o + ["endmodule", "", "`default_nettype wire"])


def switch_level(d, m):
    nm = net_names(d)
    name = f"{ident(d.name)}_switch"
    outer = sorted(n for n, r in m.cuts.items() if r in ("no driver", "input"))
    o = _head(name, "every extracted transistor as a switch (simulation only)", m)
    o += [f"module {name} (", ",\n".join([f"    input wire {nm[n]}" for n in outer] + ["    input wire unused"]), ");",
          "supply1 vdd;", "supply0 gnd;"]
    seen = {n for t in d.transistors for n in (t.gate, t.source, t.drain)} - {d.vdd, d.gnd, *outer}
    gated = {t.gate for t in d.transistors}
    o += [f"wire {nm[n]};" for n in sorted(seen)]
    o += ["// Gate capacitance keeps the last value (a weak driver, because Icarus has no trireg)"]
    o += [f"dsi_cap c_{nm[n]} ({nm[n]});" for n in sorted(seen & gated)]
    weak = set(d.meta.get("weak_loads", ()))              # always on and long: loses against any other chain
    for t in d.transistors:
        o.append(f"{'r' if t.id in weak else ''}{'tranif1' if t.type == 'nmos' else 'tranif0'} #(0.02) m{t.id} ({nm[t.source]}, {nm[t.drain]}, {nm[t.gate]});"
                 f"  // {t.ev.source} {t.ev.conf:.2f}")
    return "\n".join(o + ["endmodule", "", "module dsi_cap (inout wire n);", "    reg v; initial v = 1'bx;", "    assign (weak1, weak0) n = v;",
                          "    always @(n) if (n === 1'b0 || n === 1'b1) v = n;", "endmodule", "`default_nettype wire"])


def testbench(d, m, vectors=400):
    """Compares the inferred registers with the extracted gates under random inputs.

    A set or reset reaches the output of a latch pair through both latches, and that of a register
    at once. If there is one, the two are compared when they have settled instead of on every clock.
    """
    steps, first = (48, 40) if any(f.aset or f.areset for f in m.flops.values()) else (12, 0)
    nm = net_names(d)
    a, b = f"{ident(d.name)}_gates", f"{ident(d.name)}_rtl"
    cuts = sorted(m.cuts)
    watch = sorted(set(m.outputs) | set(m.flops))
    clk_like = {f.clock for f in m.flops.values()} & set(cuts)
    con = lambda: "".join(f", .{nm[n]}(in[{i}])" for i, n in enumerate(cuts))           # noqa: E731
    o = ["// Drives the extracted gates and the inferred registers with the same random inputs", "// and compares every register and output " + ("once they have settled." if first else "on each system clock."),
         "`timescale 1ns/1ps", "module testbench;", "reg clk = 0; always #5 clk = ~clk;",
         f"reg [{max(len(cuts) - 1, 0)}:0] in = 0;", "integer i, j, errors = 0, checks = 0, toggles = 0, seed = 1;",
         f"wire [{max(len(watch) - 1, 0)}:0] qa, qb; reg [{max(len(watch) - 1, 0)}:0] last = 0;",
         f"{a} dut_gates (.clk_sys(clk){con()});", f"{b} dut_rtl (.clk_sys(clk){con()});"]
    o += [f"assign qa[{i}] = dut_gates.{nm[n]}; assign qb[{i}] = dut_rtl.{nm[n]};" for i, n in enumerate(watch)]
    if not watch:
        o += ["assign qa = 0; assign qb = 0;"]
    o += ["initial begin", "    `ifdef DUMP", '    $dumpfile("testbench.vcd"); $dumpvars(0, testbench);', "    `endif",
          f"    repeat ({steps}) @(negedge clk);                // the first inputs, all low, act as long as any others",
          f"    for (i = 0; i < {vectors}; i = i + 1) begin", "        @(negedge clk);"]
    for i, n in enumerate(cuts):
        o.append(f"        in[{i}] = " + (f"~in[{i}];" if n in clk_like else "$random(seed) >> 7;") + f"  // {nm[n]}")
    o += [f"        for (j = 0; j < {steps}; j = j + 1) begin", "            @(negedge clk);",
          "            if (qa !== last) toggles = toggles + 1; last = qa;",
          f"            if (j >= {first}) checks = checks + 1;",
          f"            if (j >= {first} && qa !== qb) begin errors = errors + 1;",
          '                if (errors < 10) $display("MISMATCH vector %0d.%0d gates=%b rtl=%b", i, j, qa, qb); end', "        end", "    end",
          f'    $display("compared {len(watch)} signals, %0d samples, %0d changes, %0d errors", checks, toggles, errors);',
          '    if (errors == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");', "    $finish;", "end", "endmodule"]
    return "\n".join(o)


@backend("verilog", "switch-level, gate-level and inferred RTL Verilog with a testbench")
def write(ctx, folder):
    d, m = ctx.design, ctx.model
    return [write_text(folder / f, t) for f, t in (
        ("switch_level.v", switch_level(d, m)), ("gate_level.v", gate_level(d, m)), ("reconstructed_rtl.v", rtl(d, m)),
        ("testbench.v", testbench(d, m)))]
