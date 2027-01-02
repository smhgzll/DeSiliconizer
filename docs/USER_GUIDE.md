# User guide

## Is your chip supported?

It should have one metal layer, metal gates and no polysilicon, and be photographed with the metal in place.
In such a photograph metal is bright, and p-type and n-type areas have different colours. Chips with
polysilicon or several metal layers need a new extractor, see [Architecture](ARCHITECTURE.md).

Being supported does not mean that the result is good. Only the UM66T has been read completely so far. On an RCA CD4035A
the program finds about 210 transistors and 37 gates, but the chip does not run in simulation yet. On nine other chips of the
same technology it finds 22 complete gates at most, and on four of them none, see [Benchmarks](BENCHMARKS.md#other-real-chips).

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

**You can try without them.** A project with no samples at all is read by how its surfaces lie to each other: which outlines
are black steps in the oxide, and what lies on both sides of them. This needs a photograph in which the edges of gates and
contacts show as black lines. The types come out nearly as
well as with samples on the CD4035A, CD4035BK and CD4046, and badly on most other chips tried.
Which of the two types is p is then inferred: the largest area is taken for n, and the wider transistors for PMOS. If all
transistors come out as the opposite type, or if the program warns that one type is nearly missing, give samples.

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
| `uneven_types` | One type of transistor is nearly missing, so the wells were probably not found and the result is not to be trusted | Give colour samples, or **Region class** on a few regions |
| `types_by_drawing` | p and n silicon look alike on this photograph. Which transistors are NMOS was inferred from how they are drawn, not seen | Compare a few with what you know of the chip; **Region class** on a region that is wrong |
| `oxide_not_seen` | The photograph does not show where the oxide is open, without which no gate is found | Give colour samples |
| `doubtful_polarity` | A block could as well have p and n, or diffusion and field, swapped | **Region class** on one or a few regions |
| `inferred_crossunder` | A wire ends in a contact, and two outlines lead from there below other wires to another contact or a known strip. The strip itself was not read as diffusion | Follow both outlines in the photograph; they have to end at that contact |
| `inferred_underpass` | A strip that looks like p field goes on as p+ at both ends and was read as one conductor | Check that its outline closes; it may be a resistor |
| `inferred_polarity` | P or N was not clear from the colours and was chosen by a rule | Check one region, correct it with **Region class** |
| `narrow_device` | Looks like a gate, but only a narrow piece is visible | Add it with **Gate / crossing** if it is one |
| `undriven_net` | Transistors listen to this wire, nothing drives it | Look for scratched metal or a missing contact |
| `half_driven_net` | Only a pull-up or only a pull-down was found | Look for a missing transistor |
| `drive_conflict` | The net can be tied to power and ground at once | Look for a contact that is not there |
| `shorted_device` | Source and drain are one net | Often a crossing that was taken for a contact |

The correction tools are in the toolbar: **Region class**, **Contact**, **Gate / crossing**, **Metal** (add or
cut), **Outline** (drag a narrow box along an edge of the silicon that the photo hardly shows) and **Name net**. Ctrl+Z removes the last correction. Corrections are saved in `project.json`, are marked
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
without a network. It shows the same running chip in up to four ways; the buttons at the top left or the keys 1 to 4 switch between them.

| View | Shows | Good for |
|---|---|---|
| **Blocks** | The parts of the chip and the arrows between them. A part lights up while its transistors switch | Seeing how the chip works |
| **Schematic** | Gates, flip-flops and wires, one sheet per block, coloured by their level | Seeing what a part does |
| **Layout** | Metal, silicon and transistors where they lie on the die | Checking the reading, changing the circuit |
| **Board** | The chip as a circuit board of single parts, in three dimensions | Walking through the circuit part by part |

- In **Blocks**, click a part to read what it does. From there you can open its schematic or go to its place on the chip.
- In **Schematic**, click a gate or a wire. A name in a box leads to another sheet: click it to go there. `/DIV3` means DIV3 inverted.
- In **Layout**, click a transistor. The panel shows the gate it belongs to.
- **Board** appears once `desiliconizer board` has drawn one, see [The board in the page](#the-board-in-the-page).

**Blocks** needs a description of the chip, which is written by hand: see [Describe the blocks](#describe-the-blocks). Without one the page opens
in the layout, and the sheets of the schematic are divided by how closely the gates are connected.

The schematic shows the chip as it was read. If you change the layout, the colours follow the changed circuit, the drawing does not. The same holds for the board.

### The layout

The page draws the chip with **standard parts**: wires, strips, contacts and gates of a few fixed sizes, on the grid the chip was
drawn on. The grid is measured in the photograph (1 µm for the UM66T). Under **Drawing** you can switch to the shapes as they were read
from the photo, or colour the layers instead of the signals. The standard drawing is a tidy version of what was read, not new evidence.

- Drag to move, turn the wheel to zoom. Click a wire or a transistor to see what drives it. Click again for what
  lies below it.
- **Force high** and **Force low** hold a net, so you can try an input by hand. **Release** lets go.
- **Use as clock** feeds the clock into another net. The page always supplies the clock itself.
- The strip at the bottom shows the clock, the chosen block and the nets you keep with **Keep trace**.
- **Show only what moved recently** greys out everything that stands still.
- Pink nets are tied to power and ground at once, grey nets are driven by nothing. Both usually point to
  a reading error, so this page is a good place to look for them.

### Describe the blocks

Put a file `blocks.json` into the project folder; `projects/um66t-19l/blocks.json` is an example. It lists the blocks with a name, a short text, their
position in the diagram and their outlines on the die (`boxes`, in pixels of the photograph), and the arrows between them. `prefix` names
the bits of the registers and memories in a block, `signals` names single wires by a transistor whose gate they reach. The program puts every gate into the
block it lies in. Names and texts are marked as written by hand on the page. Then write the files again with `desiliconizer run`.

### Change the circuit

The tools are above the drawing. Every change takes effect at once, also while the chip runs or plays.

| Tool | Key | What it does |
|---|---|---|
| Select | V | Click a part to see it. Below its data you can change the type and size of a transistor, or connect its gate or an end to another wire |
| Wire | W | A **jumper** joins two places and crosses everything else. **Metal** and **diffusion** join all of their layer that they touch |
| Contact | C | Joins a wire to the strip below it |
| Transistor | T | Places a transistor of standard length with strips and contacts. Q turns it |
| Cut | X | Takes a short piece out of a wire or strip, so that its net falls into two |
| Delete | Del | Removes the selected piece or transistor |
| Undo, Redo | Ctrl+Z, Ctrl+Shift+Z | |

- The page says which nets a change joined or split. Joining power and ground is refused.
- Edits stay in the browser until your next visit. **File > Save edits as a file** (Ctrl+S) keeps them for good; open the file there, or drop
  it on the page. **Discard all edits** goes back to the chip as it was read.
- **File** also writes the changed circuit as a SPICE netlist, the drawing as SVG and the sound as WAV.
- Edits live in the page only. They do not change the project or its outputs. To correct a reading error for good, use the desktop application.
- After a new analysis the parts may lie elsewhere. An old file then only brings back its melody.

### Write another melody

**Melody** (M) shows the notes in the ROM of the chip. It is there for chips with a `program.json`, so far only for `projects/um66t-19l`.

- Drag a note up or down for its pitch, its right edge for its length. Click beside a note to move it there, or behind the last one to add one.
  With the keyboard: arrows, 1 to 4 for the length, Enter to add, R for a rest, Delete.
- Or write text: `E5 D#5 E5:2 R:1`. `:2` is the length, `R` a rest; bars and line ends do not count. **Write to the chip** applies it.
- **Examples** has free melodies, and the one that was on the chip. Each sets the clock that suits it. "The Trout" is Schubert's song that
  Samsung washing machines play at the end; it runs at 64 kHz, because at the usual clock of this chip it drags.
- **Clock** sets the oscillator. A faster clock plays faster, and the notes are tuned again to keep their pitch.

What the page changes is the metal that ties each gate of the ROM to its line or to the supply, as the factory did for every version of
this chip. So its limits are those of the chip:

- 64 notes and rests, each 1 to 4 units long, and 14 different pitches. After 64 places the chip starts again. A shorter melody is followed by rests, or repeated.
- The pitches come from a second ROM, which is written too if the melody needs others. With the clock of 44,830 Hz they reach from F#3 to F#6.
- The chip does not pause between notes, so the same note twice sounds like one long note. The page therefore gives the last unit of
  the first one to a rest. A note of length 1 leaves no room for that.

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

## The schematic in KiCad

`output/kicad/` is a KiCad project (version 8 or later): an overview page and one page per block, with its own symbols. Open the `.kicad_pro` file.
If KiCad is installed, the same pages are written as a PDF, and KiCad's own netlist is compared with ours. `output/schematic.svg` shows all sheets in
one picture, `output/schematic/` has them one by one.

- Dashed symbols in the SVG files were read with little confidence. In KiCad the confidence is a field of every symbol.
- Transistors that never conduct or lead nowhere are not drawn. The page says so when you click one.
- KiCad's rule check reports inputs that nothing drives. Those are the open points of the analysis, not mistakes of the drawing.
- There is no Eagle or Proteus (ISIS) output.

## A circuit board of single transistors

```sh
desiliconizer board projects/mychip
```

This draws the chip as a circuit board from parts you can buy one by one: transistors (2N7002 and BSS84), resistors, capacitors and diodes. There is
no IC on it. The files are in `output/board/`:

| File | Content |
|---|---|
| `<name>.kicad_pcb` | The board for KiCad 8 or later: four copper layers, all tracks drawn |
| `tracks.png` | The whole board in colour, readable without KiCad |
| `top.png`, `near.png` | Pictures of the board with its parts |
| `tracks_top.pdf`, `tracks_bottom.pdf` | The two signal layers, to zoom into |
| `parts.csv`, `positions.csv` | What to buy, and where a machine places it |
| `gerbers/` | Files for the maker of the board |
| `board.json`, `drc.json` | Figures and the findings of the checks |

The pictures, PDFs, Gerber files and KiCad's check need KiCad on your computer. A C++ compiler is needed to draw the tracks.

### The board in the page

If the page of the chip exists already, the command also puts the board into it. Open it with `desiliconizer view projects/mychip` and press **Board**.

| To | Do this |
|---|---|
| Turn | Drag, or the arrow keys |
| Move | Drag with the right button or with Shift held; two fingers on a touch screen |
| Zoom | Wheel, `+` and `-`, double click, or two fingers |
| See everything again | **Show all** or F |
| Go to a block | **Go to**, or **Show on the board** after clicking the block in **Blocks** |
| Look at the tracks | Untick **Parts**. **See through** also shows those on the back, **Turn over** shows the other side |
| See it as it would look | **Colours: As it would look** |

Click a part to read what it is, what its pins lead to and which transistor of the chip it stands for; **Show on the chip** goes there. The other way
round, a transistor or a net chosen in the layout has **Show on the board**. A light transistor conducts. The colours come from the simulated chip. Wires that only the board
has, for example between a transistor and its resistor, get their level from the parts next to them.

The two inner layers, supply and ground, are not drawn. The parts are simple shapes of the right size, not the manufacturer's models. The view needs a browser with WebGL 2.
If the chip is analysed again and read differently, the board disappears from the page until you draw a new one.

### What differs from the chip

**It is not a copy, transistor by transistor.** Single transistors differ from those on a die, so some places are built in another way:

| On the chip | On the board | Why |
|---|---|---|
| A transistor drawn weak on purpose | The same with 2.2 kΩ in series | All parts of one type are equally strong |
| A transistor drawn strong | Up to eight side by side | The same |
| A transistor that is always on | A resistor | It does nothing else |
| A switch between two signals | Two transistors back to back | A single one has a diode inside that would conduct |
| A wire that has to remember its level | The same with a capacitor | A track loses its charge too fast |
| A transistor that never conducts, or leads nowhere | Left out | It has no effect |

What the chip had around it is added in a row of its own, marked `ADDED`: the supply (5 V), a clock with a trimmer, a power-on pulse and a
connector for the loudspeaker. For that the command needs the `clock` entry in `project.json`, see [Listen to it](#listen-to-it).
Without it the board has only the transistors of the chip, and long-lasting levels are only guessed.

**Before you order one:** nobody has built such a board yet. Every error in the reading of the chip is also on the board, and one that ties power to ground
can destroy parts. Look at the `drive_conflict` and `contention` issues first, and limit the current when you switch it on.
Turn the trimmer to tune the pitch.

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
