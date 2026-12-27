# User guide

## Is your chip supported?

It should have one metal layer, metal gates and no polysilicon, and be photographed with the metal in place.
In such a photograph metal is bright, and p-type and n-type areas have different colours. Chips with
polysilicon or several metal layers need a new extractor, see [Architecture](ARCHITECTURE.md).

## 1. Prepare the photograph

Join overlapping fields, listed row by row:

```sh
desiliconizer stitch die.png field_*.png --columns 6 --overlap 0.2
```

Narrow wires should be 8 to 20 pixels wide. If they are not, the program says so and suggests a factor for
`--resize`.

## 2. Create a project

```sh
desiliconizer new projects/mychip die.png --scale 0.24
```

`--scale` is micrometres per pixel. Without it, sizes are given in pixels. Further photographs of the same die
can be added with `--metal` and `--active` (metal removed); they are aligned automatically.

**A second die helps too.** If the metal of your die is scratched, add a photograph of another die with the same
layout as `--metal`. Metal then comes from that photograph, colours from the first. The program refuses pictures
it cannot align, but it cannot know whether the two chips differ below the metal: compare mask numbers yourself.

Dark photographs are brightened automatically until their metal is white. The files are not changed.

## 3. Mark colour samples

The program has to learn the colours of your photograph. Open the project:

```sh
desiliconizer gui projects/mychip
```

Choose **Colour sample** and drag boxes over places you are sure of. All four classes are needed, and several
samples of each work better than one:

| Class | Meaning |
|---|---|
| `PD` | p+ diffusion: source and drain of PMOS transistors |
| `ND` | n+ diffusion: source and drain of NMOS transistors |
| `NF` | bare substrate around the PMOS transistors |
| `PF` | bare p-well around the NMOS transistors |

## 4. Run

Press **F5**, or:

```sh
desiliconizer run projects/mychip
```

## 5. Check and correct

Click a transistor, wire or gate to see its evidence, its schematic and its place in the netlist. Start with
the list of issues:

| Issue | Meaning | What to do |
|---|---|---|
| `doubtful_polarity` | A block could as well have p and n, or diffusion and field, swapped | **Region class** on one or a few regions |
| `inferred_underpass` | A strip that looks like p field goes on as p+ at both ends and was read as one conductor | Check that its outline closes; it may be a resistor |
| `inferred_polarity` | P or N was not clear from the colours and was chosen by a rule | Check one region, correct it with **Region class** |
| `narrow_device` | Looks like a gate, but only a narrow piece is visible | Add it with **Gate / crossing** if it is one |
| `undriven_net` | Transistors listen to this wire, nothing drives it | Look for scratched metal or a missing contact |
| `half_driven_net` | Only a pull-up or only a pull-down was found | Look for a missing transistor |
| `drive_conflict` | The net can be tied to power and ground at once | Look for a contact that is not there |
| `shorted_device` | Source and drain are one net | Often a crossing that was taken for a contact |

The correction tools are in the toolbar: **Region class**, **Contact**, **Gate / crossing**, **Metal** (add or
cut) and **Name net**. Ctrl+Z removes the last correction. Corrections are saved in `project.json`, are marked
`manual` in all outputs, and are applied again on every run.

To find out why two points are connected:

```sh
desiliconizer trace projects/mychip 1339,4700 vdd
```

## Watch it run

```sh
desiliconizer view projects/mychip
```

This opens `output/chipsim/index.html` (in the desktop application: Analysis > Run in the browser). The page works
without a network. Wires are coloured by their level while the extracted transistors switch.

- Drag to move, turn the wheel to zoom. Click a wire or a transistor to see what drives it. Click again for what
  lies below it.
- **Force high** and **Force low** hold a net, so you can try an input by hand. **Release** lets go.
- **Use as clock** feeds the clock into another net. The page always supplies the clock itself.
- The strip at the bottom shows the clock, the chosen block and the nets you keep with **Keep trace**.
- **Show only what moved recently** greys out everything that stands still.
- Pink nets are tied to power and ground at once, grey nets are driven by nothing. Both usually point to
  a reading error, so this page is a good place to look for them.

The page simulates the order of events, not voltages. It uses the same rules as the simulator behind the checks.

**Listen** runs the transistors at the speed of the chip and plays the voltage between the output pads while they switch. It is
there if `project.json` names the clock and the output pads, as described below. Nothing is recorded beforehand:

- The notes appear above the traces as they are heard. Their names come from the measured frequency.
- **Pause** stops the chip where it is; **Listen** goes on from there, **Reset** starts again at power-on.
- Nets can be forced while it plays. You hear the effect about half a second later.
- Pale yellow nets switch too fast to show their level.
- The computer has to be fast enough. If it is not, the page says so and the sound has gaps. One core of a current desktop runs
  the UM66T at 2.6 times (Chrome) or 1.5 times (Firefox) its real speed.

The command `view` also puts a changed clock from `project.json` into the page. That needs no new analysis.

`segdefs.js`, `transdefs.js` and `nodenames.js` follow the CMOS variant of the ChipSim format. ChipSim itself was not
tried with them. It has no net 0, so ground gets the first free number; all other nets keep theirs.

### Listen to it

If the chip makes sound, you can hear it live in the browser (**Listen**, above). `play` writes what the output pads do to a WAV file:

```sh
desiliconizer play projects/mychip --clock osc --hz 44830 --pulse power_on --out out1 out2 --seconds 30
```

- `--clock` is the net of the oscillator and `--hz` its frequency. An analog oscillator cannot be read from a photograph,
  so pitch and speed as a whole are your choice. How the notes relate to each other comes from the chip.
- `--pulse` is a net that is high for a moment at power-on, `--out` the output pad, or the two pads with the loudspeaker between them.
- Name these nets in the desktop application first; the names count from the next analysis on. To avoid repeating them, put them into `project.json`:
  `"clock": {"net": "osc", "hz": 44830, "pulse": "power_on", "outputs": ["out1", "out2"]}`. The FPGA project uses the same entry.
- The command takes the transistors of the last analysis. `--rebuild` analyses the photographs again.

With a C++ compiler the simulator is built once and runs fast (three million clock edges of the UM66T in about 80 seconds).
Without one, Python does the same work much more slowly.

## 6. Read the results honestly

Every device and net carries a confidence and one of these sources:

| Source | Meaning |
|---|---|
| `image` | Seen in the photograph |
| `repair` | Damaged here; restored from its visible outline or from equal cells |
| `rule` | Follows from a design rule or from equal cells |
| `manual` | Stated by you |
| `inferred` | An interpretation, such as "these transistors form a counter" |

In the Verilog files, nets without a known driver become inputs, with the reason in a comment.

## FPGA

`desiliconizer run projects/mychip --fpga` builds a bitstream with open tools. For Gowin EDA, run
`gw_sh build.tcl` in `output/fpga/gowin`. The `README.md` there explains clock, reset, LEDs and loading.
