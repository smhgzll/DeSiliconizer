"""FPGA project for Gowin devices: Gowin EDA files plus an open-source build with Yosys/nextpnr.

Boards are plain data, so another board needs one more entry in BOARDS and nothing else.
Tang Primer 20K pins: Sipeed's published examples (TangPrimer-20K-example, LiteX and PT8211).
"""
from __future__ import annotations

from ..verify.tools import run_tool
from . import backend, net_names, verilog, write_text

BOARDS = {
    "tang_primer_20k": dict(
        title="Sipeed Tang Primer 20K on the Dock board", device="GW2A-LV18PG256C8/I7", family="GW2A-18C", gprj="GW2A-18", loader="tangprimer20k",
        clock=("H11", 27_000_000, "LVCMOS33"), reset=("T10", "LVCMOS33"), leds=["L16", "L14", "N14", "N16", "A13", "C13"],
        led_low=True, audio=dict(hp_bck="N15", hp_ws="P16", hp_din="P15", pa_en="R16")),
}


def clock_input(m, wanted=None):
    """The net to feed from the board clock: named by the user, else the unexplained clock with most registers behind it."""
    if wanted is not None:
        return wanted
    votes = {}
    for f in m.flops.values():
        if f.clock in m.cuts:
            votes[f.clock] = votes.get(f.clock, 0) + 1
    if votes:
        return max(votes, key=votes.get)
    n = {}
    for k in m.keep.values():
        for c in k.on1:
            for v, _ in c:
                if v in m.cuts:
                    n[v] = n.get(v, 0) + 1
    return max(n, key=n.get) if n else None


def signals(d, m, k):
    """Most telling nets for the LEDs: last stages of counters and chains, then outputs."""
    out = []
    for b in sorted(d.blocks, key=lambda b: -b.params.get("bits", 0) if isinstance(b.params.get("bits"), int) else 0):
        if "bits" in b.members:
            out += [n for n in reversed(b.members["bits"]) if n in m.flops]
    out += m.outputs + sorted(m.flops)
    seen = []
    [seen.append(n) for n in out if n not in seen]
    return seen[:k]


def top(d, m, board, chip_hz, clock_net=None, audio_net=None):
    nm, b = net_names(d), BOARDS[board]
    ck, leds = clock_input(m, clock_net), signals(d, m, len(b["leds"]))
    if audio_net is not None and audio_net not in leds:      # only what is on an LED is led out of the chip
        leds = [audio_net, *leds][:len(b["leds"])]
    div = max(2, round(b["clock"][1] / (2 * chip_hz)))
    others = [n for n in sorted(m.cuts) if n != ck]
    audio = audio_net if audio_net is not None else (leds[0] if leds else None)
    o = ["// Board top level. The chip runs from an enable-style divided clock; see gate_level.v.", "`timescale 1ns/1ps", "module top (",
         "    input  wire clk, input wire rst_n,", f"    output wire [{len(b['leds']) - 1}:0] led,", "    output wire hp_bck, output wire hp_ws, output wire hp_din, output wire pa_en", ");",
         f"// {b['clock'][1]} Hz / (2 * {div}) = about {b['clock'][1] / 2 / div:.0f} Hz for the chip", "reg [23:0] div = 0; reg chip_clk = 0;",
         f"always @(posedge clk) if (!rst_n) begin div <= 0; chip_clk <= 0; end else if (div == {div - 1}) begin div <= 0; chip_clk <= ~chip_clk; end else div <= div + 1'b1;"]
    if others:
        o += ["// Nets the extraction could not explain. They are held constant here: NOT known chip behaviour.",
              f"parameter [{len(others) - 1}:0] UNEXPLAINED = 0;"]
    o += [f"wire [{max(len(leds) - 1, 0)}:0] sig;"]
    con = [".clk_sys(clk)"] + ([f".{nm[ck]}(chip_clk)"] if ck is not None else []) + [f".{nm[n]}(UNEXPLAINED[{i}])" for i, n in enumerate(others)]
    con += [f".{nm[n]}()" for n in m.outputs if n not in leds] + [f".{nm[n]}(sig[{leds.index(n)}])" for n in m.outputs if n in leds]
    con += [f".dbg_{nm[n]}(sig[{i}])" for i, n in enumerate(leds) if n not in m.outputs]
    o += [f"{verilog.ident(d.name)}_gates chip (", "    " + ",\n    ".join(con), ");"]
    names = ", ".join(f"led{i}={nm[n]}" for i, n in enumerate(leds))
    o += [f"// {names}", f"assign led = {'~' if b['led_low'] else ''}{{{len(b['leds'])}'b0 | sig}};" if leds else f"assign led = {'~' if b['led_low'] else ''}{len(b['leds'])}'b0;"]
    o += [f"// {nm[audio]} on the headphone jack" if audio is not None else "// no audio signal",
          f"dsi_pt8211 dac (.clk(clk), .bit_in({f'sig[{leds.index(audio)}]' if audio in leds else chr(49) + chr(39) + 'b0'}), .bck(hp_bck), .ws(hp_ws), .din(hp_din));",
          "assign pa_en = 1'b1;", "endmodule", "", DAC]
    return "\n".join(o), leds


DAC = """// One-bit signal to the PT8211 stereo DAC as a quiet square wave (16-bit two's complement, both channels).
module dsi_pt8211 (input wire clk, input wire bit_in, output reg bck, output reg ws, output reg din);
    reg [2:0] pre = 0; reg [3:0] n = 0; reg [15:0] sh = 0;
    initial begin bck = 0; ws = 0; din = 0; end
    always @(posedge clk) begin
        pre <= pre + 1'b1;
        if (pre == 3'd3) bck <= 1'b1;
        if (pre == 3'd7) begin
            bck <= 1'b0; din <= sh[15]; sh <= {sh[14:0], 1'b0}; n <= n + 1'b1;
            if (n == 4'd15) begin ws <= ~ws; sh <= bit_in ? 16'h0C00 : 16'hF400; end
        end
    end
endmodule
"""


def with_debug(text, d, nets, outputs):
    """Extra output ports so that the top level can see inner nets."""
    nm = net_names(d)
    add = [n for n in nets if n not in outputs]
    if not add:
        return text
    head, tail = text.split("\n);", 1)
    head += "".join(f",\n    output wire dbg_{nm[n]}" for n in add)
    return head + "\n);\n" + "\n".join(f"assign dbg_{nm[n]} = {nm[n]};" for n in add) + tail


def constraints(board, vendor=True):
    b = BOARDS[board]
    pins = [("clk", b["clock"][0], f"IO_TYPE={b['clock'][2]}"), ("rst_n", b["reset"][0], f"IO_TYPE={b['reset'][1]} PULL_MODE=UP")]
    pins += [(f"led[{i}]", p, "IO_TYPE=LVCMOS33 DRIVE=8") for i, p in enumerate(b["leds"])]
    pins += [(k, p, "IO_TYPE=LVCMOS33 DRIVE=8") for k, p in b["audio"].items()]
    return "\n".join([f"// {b['title']}"] + [f'IO_LOC "{n}" {p};\nIO_PORT "{n}" {a};' for n, p, a in pins])


@backend("gowin", "Gowin EDA project, constraints and open-source build for the Tang Primer 20K")
def write(ctx, folder):
    opt = (ctx.result.project.options.get("fpga", {}) if ctx.result else {})
    board = opt.get("board", "tang_primer_20k")
    b, d, m, out = BOARDS[board], ctx.design, ctx.model, folder / "fpga" / "gowin"
    said = (ctx.result.project.clock or {}) if ctx.result else {}
    hz = float(said.get("hz", 65536))
    by_name = {v: k for k, v in net_names(d).items()}
    t, leds = top(d, m, board, hz, by_name.get(opt.get("clock_net", said.get("net"))),
                  by_name.get(opt.get("audio_net", next(iter(said.get("outputs", ())), None))))
    name = verilog.ident(d.name)
    f = [write_text(out / "src" / "top.v", t), write_text(out / "src" / "gate_level.v", with_debug(verilog.gate_level(d, m), d, leds, m.outputs)),
         write_text(out / "src" / "pins.cst", constraints(board)),
         write_text(out / "src" / "timing.sdc", f"create_clock -name clk -period {1e9 / b['clock'][1]:.3f} [get_ports {{clk}}]")]
    f.append(write_text(out / f"{name}.gprj", f'''<?xml version="1" encoding="UTF-8"?>
<!DOCTYPE gowin-fpga-project>
<Project>
    <Template>FPGA</Template>
    <Version>5</Version>
    <Device name="{b['gprj']}" pn="{b['device']}">gw2a18-002</Device>
    <FileList>
        <File path="src/top.v" type="file.verilog" enable="1"/>
        <File path="src/gate_level.v" type="file.verilog" enable="1"/>
        <File path="src/pins.cst" type="file.cst" enable="1"/>
        <File path="src/timing.sdc" type="file.sdc" enable="1"/>
    </FileList>
</Project>'''))
    f.append(write_text(out / "build.tcl", f"""# Gowin EDA: gw_sh build.tcl
set_device -name {b['family']} {b['device']}
add_file src/top.v
add_file src/gate_level.v
add_file src/pins.cst
add_file src/timing.sdc
set_option -top_module top
set_option -output_base_name {name}
run all"""))
    f.append(write_text(out / "Makefile", f"""# Open-source build: Yosys, nextpnr-himbaechel, Apicula. Needs OSS CAD Suite on PATH.
all: {name}.fs
{name}.json: src/top.v src/gate_level.v
\tyosys -q -p "read_verilog -sv $^; synth_gowin -family gw2a -top top -json $@; tee -o utilisation.txt stat"
{name}_pnr.json: {name}.json src/pins.cst
\tnextpnr-himbaechel --json $< --write $@ --device {b['device']} --vopt family={b['family']} --vopt cst=src/pins.cst --report timing.json
{name}.fs: {name}_pnr.json
\tgowin_pack -d {b['family']} -o $@ $<
load: {name}.fs
\topenFPGALoader -b {b['loader']} $<
clean:
\trm -f {name}.json {name}_pnr.json {name}.fs utilisation.txt timing.json
.PHONY: all load clean"""))
    f.append(write_text(out / "README.md", f"""# {d.name} on the {b['title']}

Open-source tools: `make`, then `make load` (volatile, SRAM only).
Gowin EDA: open `{name}.gprj` or run `gw_sh build.tcl`.

* The board clock ({b['clock'][1] / 1e6:g} MHz) drives everything; the chip's own clock is a slow signal made in `top.v`.
* LEDs: {', '.join(f'{i} = {net_names(d)[n]}' for i, n in enumerate(leds)) or 'none'}
* Button S0 restarts the clock divider. It does not reset the chip: the original has no reset unless the extraction found one.
* {sum(1 for n in m.cuts)} nets are not explained by the extraction. `UNEXPLAINED` in `top.v` holds them constant,
  so the FPGA only behaves like the chip where nothing depends on them.
"""))
    return f


def build(folder, name, board="tang_primer_20k", timeout=280):
    """Synthesis, placement and bitstream with open tools: list of ToolRun, one per step reached."""
    b = BOARDS[board]
    src = folder / "fpga" / "gowin"
    runs = [run_tool("yosys", "-p", f"read_verilog -sv src/top.v src/gate_level.v; synth_gowin -family gw2a -top top -json {name}.json; tee -o utilisation.txt stat", cwd=src, timeout=timeout)]
    if runs[-1].ok:
        runs.append(run_tool("nextpnr-himbaechel", "--json", f"{name}.json", "--write", f"{name}_pnr.json", "--device", b["device"],
                             "--vopt", f"family={b['family']}", "--vopt", "cst=src/pins.cst", "--report", "timing.json", cwd=src, timeout=timeout))
    if len(runs) == 2 and runs[-1].ok:
        runs.append(run_tool("gowin_pack", "-d", b["family"], "-o", f"{name}.fs", f"{name}_pnr.json", cwd=src, timeout=timeout))
    return runs
