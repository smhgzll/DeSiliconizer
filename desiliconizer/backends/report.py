"""Verification report: what was measured, what was checked, and what is still open."""
from __future__ import annotations

from collections import Counter
from html import escape

from ..recon.model import REASONS

CSS = """:root{color-scheme:light dark;--b:#fff;--f:#1b2430;--m:#667;--l:#d9dee5;--ok:#1c7a3d;--bad:#b3261e;--na:#8a6100}
@media(prefers-color-scheme:dark){:root{--b:#14181d;--f:#e4e8ee;--m:#9aa5b3;--l:#303842;--ok:#5fd08a;--bad:#ff8a80;--na:#e5b45a}}
body{background:var(--b);color:var(--f);font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
h1{margin-bottom:0}h2{margin-top:2.2rem;border-bottom:1px solid var(--l)}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.35rem .6rem;border-bottom:1px solid var(--l);vertical-align:top}
.n{text-align:right;font-variant-numeric:tabular-nums}.passed{color:var(--ok);font-weight:600}.FAILED{color:var(--bad);font-weight:600}.not{color:var(--na);font-weight:600}.m{color:var(--m)}pre{white-space:pre-wrap;font-size:12px}"""

MEANING = {
    "cut_connection": "Two pieces of evidence contradicted each other; the weaker connection was removed",
    "refused_connection": "A possible contact was not used because it would short transistors",
    "doubtful_contact": "Looks like a contact, but copies of the same cell have none",
    "shorted_device": "Source and drain are the same net; the transistor was left out",
    "half_device": "A gate with diffusion on one side only (damaged)",
    "healed_wire": "Scratched wire completed from intact copies of the cell",
    "healed_transistor": "Scratched gate completed from intact copies of the cell",
    "healed_contact": "Lost contact completed from intact copies of the cell",
    "undriven_net": "Transistor gates listen to this net, but nothing drives it",
    "half_driven_net": "Only a pull-up or only a pull-down was found",
    "drive_conflict": "Can be tied to power and ground at once: an extraction error or an analog node",
    "unresolved_logic": "Too many paths for an exact analysis",
    "contention": "A complete driver exists, but another chain also reaches the net",
    "external_input": "Comes from outside: from a bond pad, or through a transmission gate without a driver",
    "narrow_device": "Looks like a gate, but too narrow to be sure. Not in the netlist",
    "inferred_supply": "Supply line inferred from the devices its pad feeds",
    "inferred_region": "A region read as field holds a contact of a signal wire, so it was taken as diffusion",
    "inferred_strip": "A strip was followed into a place where its outline is too faint to be found on its own",
    "inferred_underpass": "A strip below wires joins two nets; its colour leaves open whether it is a wire or a resistor",
    "inferred_crossunder": "A wire ends in a contact, and two outlines lead from there below other wires. The strip itself was not read as diffusion",
    "inferred_copy": "One region was read differently from the same region in all copies of its cell",
    "inferred_contact": "One half of a transmission gate has no contact to be seen; it is taken to join the wire above it, where the other half leads",
    "inferred_tie": "A gate wire without a driver has to be a supply, or the inverter that shares its contact could not work",
    "inferred_polarity": "P or N not clear from the colours; chosen because only this reading makes transistors",
}


def _table(head, rows, num=()):
    h = "".join(f'<th{" class=n" if i in num else ""}>{escape(x)}</th>' for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f'<td{" class=n" if i in num else ""}>{x}</td>' for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def html(ctx, out):
    d, m = ctx.design, ctx.model
    e = escape
    typ = Counter(t.type for t in d.transistors)
    src = Counter(t.ev.source for t in d.transistors)
    nets = len(m.comb) + len(m.keep) + len(m.cuts)
    share = 100 * m.coverage
    p = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{e(d.name)} verification</title><style>{CSS}</style>",
         f"<h1>{e(d.name)}</h1><p class=m>Verification report by DeSiliconizer</p>"]
    verdict = "All signal nets are explained by extracted transistors." if not [r for r in m.cuts.values() if r not in ("no driver", "input")] else \
        f"This reconstruction is <b>incomplete</b>. {share:.0f} % of the {nets} signal nets that gates listen to are explained; the rest is listed below and appears as inputs in the generated Verilog."
    p.append(f"<p>{verdict}</p>")
    p.append("<h2>Extracted from the image</h2>" + _table(["Item", "Count"], [
        ["PMOS transistors", typ["pmos"]], ["NMOS transistors", typ["nmos"]],
        ["&nbsp;&nbsp;seen in the image", src["image"]], ["&nbsp;&nbsp;completed at damaged places from intact copies", src["repair"]],
        ["&nbsp;&nbsp;entered by hand", src["manual"]], ["Nets", len(d.nets)], ["Contacts", len(d.contacts)],
        ["&nbsp;&nbsp;deduced from rules, not directly visible", sum(c.ev.source == "rule" for c in d.contacts)]], (1,)))
    p.append("<h2>Logic</h2>" + _table(["Net meaning", "Nets"], [
        ["Combinational gate", len(m.comb)], ["Storage (latch or charge)", len(m.keep)]] +
        [[f"Not explained: {e(REASONS.get(k, k))}", v] for k, v in Counter(m.cuts.values()).most_common()], (1,)))
    blk = Counter(b.type for b in d.blocks)
    big = [b for b in d.blocks if b.type not in ("dff", "latch")]
    p.append("<h2>Functional blocks</h2><p class=m>Blocks are interpretations of the extracted logic (inferred), not direct observations.</p>")
    p.append(f"<p>{blk['dff']} flip-flops, {blk['latch']} single latches.</p>")
    if big:
        p.append(_table(["Block", "Parameters", "Basis", "Confidence"], [[e(b.name), e(", ".join(f"{k}={v}" for k, v in b.params.items() if k not in ("present", "rows", "cols"))),
                                                                          e(b.ev.note), f"{b.ev.conf:.2f}"] for b in big], (3,)))
    if ctx.checks:
        p.append("<h2>Checks</h2>" + _table(["Check", "Result", "Detail"], [[e(c.name), f'<span class="{c.state.split()[0]}">{c.state}</span>', f"<pre>{e(c.detail)}</pre>" if "\n" in c.detail else e(c.detail)] for c in ctx.checks]))
        p.append("<p class=m>These checks prove that the generated files agree with the extracted transistors. They cannot prove that the extraction itself matches the chip.</p>")
    else:
        p.append("<h2>Checks</h2><p>No checks were run.</p>")
    k = Counter(i.kind for i in d.issues)
    p.append("<h2>Open points</h2>" + (_table(["Issue", "Count", "Meaning"], [[e(a), n, e(MEANING.get(a, ""))] for a, n in k.most_common()], (1,)) if k else "<p>None.</p>"))
    p.append("<p class=m>Each issue with its position is in <code>connections.json</code>; places are framed red in <code>annotated_die.png</code>.</p>")
    if ctx.result:
        r = ctx.result
        p.append("<h2>Run</h2>" + _table(["Item", "Value"], [["Technology", e(r.project.technology)], ["Image SHA-256", f"<code>{e(str(r.project.sha256.get('top', '')) if isinstance(r.project.sha256, dict) else str(r.project.sha256))}</code>"]] +
                                         [[e(a), f"{b:.1f} s"] for a, b in r.timings.items()]))
    return "".join(p) + "</html>"
