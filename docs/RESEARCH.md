# Existing work: what we reuse, and what we only learn from

Survey date: 2026-12-25. Written for developers who are new to this codebase.

> **What became of it.** This survey was written before most of the code. No code was ported in the end: gate
> functions, flip-flops and repeated cells are handled by our own modules, and Yosys is used for synthesis
> only. A shift-register stage has 24 transistors in the photograph, not 26 as the article says.

DeSiliconizer turns one optical photo of a die into transistors, gates, blocks and Verilog. The first
target is the UM66T melody chip: CMOS with a single metal layer, where the metal itself forms the
transistor gates (there is no polysilicon), photographed with the metal still in place.

**How this was checked.** We read source files, licence files and papers. No code from the reviewed
projects was built or run. The one thing we ran is Yosys, on small netlists we wrote ourselves; those
results are marked **[tested]**. Conclusions we drew from reading code are marked **[from code]**.
Everything we could not confirm is listed in [Not verified](#not-verified).

The licence notes are a developer's reading, not legal advice.

## Summary

**No existing tool can process our photo.** Every tool we found needs at least one of these: layers
traced by hand, one image per layer, a polysilicon layer, a standard-cell library, or a finished netlist.
Our own image-to-transistor code is therefore necessary. Reuse starts after that stage.

| We need | We use | How |
|---|---|---|
| A correct answer to test against | Ken Shirriff's 2021 analysis of this same chip | Test oracle only |
| Transistors to gates | Yosys `extract` with our own cell library | External tool, tested |
| Gate function from pull-up/pull-down networks | mmo-chip `spTree.ts`, `logic.ts`, `gates.ts` (MIT) | Port to Python, keep the notice |
| Repair of scratched areas | mmo-chip "clean specimen" idea (MIT) | Reimplement for repeated cells |
| W/L of bent and zig-zag gates | dietools distance-transform method (BSD-3) | Port, keep the notice |
| Independent check of our extraction | KLayout (GPL) | Optional, separate process, files only |
| Test cases for gate recognition | sky130 and gf180mcu cells (Apache-2.0) | Test data |
| Schematic drawings | netlistsvg (MIT) | External tool |

### Findings that should change what we build

1. **Our chip has already been analysed, and our photo is not ours.** `um66t/die2.jpg` is byte-identical to
   the image in [Ken Shirriff's article](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html)
   (same SHA-256). This gives us known answers for the ROM, the shift registers and the block diagram. It
   also means we must not publish the photo in an MIT repository without his permission.
   See [Prior work on this chip](#prior-work-on-this-chip).
2. **Yosys can do transistor-to-gate matching**, so we need no GPL matcher and no matcher of our own for
   known cells. It only works with a specific setup. See [Yosys extract](#yosys-extract).
3. **The chip uses clocked inverters.** They are neither plain CMOS gates nor transmission gates. A simple
   "pull-down network gives the function" rule gets them wrong. Match them before the generic rule runs.
4. **Repeated cells can repair damage.** The die is scratched, but it has nine divider stages, seven tone
   shift-register stages and two large ROMs. Comparing copies is stronger evidence than guessing at one spot.
5. **Published neural networks do not fit.** The models and datasets are for electron-microscope
   images of delayered silicon-gate chips. Own [trials](BENCHMARKS.md#other-real-chips) speak for a small model that each photograph trains on itself.
6. **Dies photographed with and without metal give known answers.** Zeptobars has the TI [CD4046BE](https://zeptobars.com/en/read/Ti-CD4046BE-CMOS-PLL-Oscillator-VCO-zener) and
   [CD4011BE](https://zeptobars.com/en/read/Ti-CD4011BE-quad-2-NAND-gate-CMOS) that way. We found no licence there, so the photographs are used for measuring only and are not in this repository.

## Comparison table

"Our photo" means: can the tool process our single metal-gate photo as it is?

| Project | Licence (from its own file) | Language | Last commit | Input it needs | Our photo | Verdict |
|---|---|---|---|---|---|---|
| [mmo-chip](#mmo-chip) | MIT | TypeScript, Python | 2026-11-05 | Hand-drawn layers per cell, polysilicon | No | Port parts |
| [dietools](#dietools) (upstream: galibert) | BSD-3-Clause | C++ | 2024-03-07 | Hand-traced Inkscape SVG | No | Port one algorithm |
| [chipsim-tools](#chipsim-tools) | BSD-2-Clause | C++ | 2026-09-10 | Clean PNG per layer | No | Export format |
| [visual6502](#visual6502) | None overall; per file | JavaScript | 2022-03-06 | Traced polygons, NMOS | No | Idea, export format |
| [KLayout](#klayout) | GPL-3.0 | C++, Python API | 2026-12-23 | GDS polygons | No | External tool, optional |
| [HAL](#hal) | MIT | C++, Python API | 2026-12-04 | Gate-level netlist and library | No | External tool, later |
| [ReGDS](#regds) | GPL-3.0-or-later | C++ | 2024-08-21 | SPICE and cell library | No | Idea only |
| [GNN-RE](#gnn-re) | **None found** | Perl, Python | 2023-02-09 | 65 nm gate-level Verilog | No | Not applicable |
| [Degate](#degate) | GPL-3.0 | C++ (Qt) | 2024-11-25 | One image per layer, cell templates | Manual work only | Idea only |
| [Patterns](#patterns-and-deroute) | CC0-1.0 | C++ (Windows) | 2026-04-29 | JPEG and cell pictures | Manual work only | Not applicable |
| [polychip](#polychip) | GPL-3.0 | Python | 2018-04-22, archived | Hand-traced SVG, NMOS | No | Idea only |
| [netlistsvg](#netlistsvg) | MIT | TypeScript | 2024-01-25 | Yosys JSON | No | External tool |
| [sky130, gf180mcu](#sky130-and-gf180mcu) | Apache-2.0 | Data | 2020-11-10, 2022-12-01 (cell libraries) | n/a | n/a | Test data |

### GPL code and our MIT licence

- **Do not copy or port GPL code** into this repository. A translation to Python is still a derived work.
  This applies to Degate, ReGDS, polychip and KLayout.
- **Importing a GPL library** (for example `import klayout.db`) does not change the licence of our files, but
  anyone distributing the combination has to follow the GPL. We avoid it.
- **Running a GPL program as a separate process** and exchanging files (GDS, SPICE) keeps the two apart.
  Such tools must be optional, and DeSiliconizer must work without them.
- **Ideas and published algorithms are free to use.** Write them from the paper or from our notes, not with
  the GPL source open next to you.
- **MIT, BSD and Apache code may be ported**, but the copyright notice must stay. Put it in the ported file
  and in a `THIRD_PARTY` file.

## Prior work on this chip

Source: *Reverse-engineering a tiny 1980s chip that plays Christmas tunes*, Ken Shirriff, December 2021.

What the article gives us as expected results:

| Block | Expected result |
|---|---|
| Melody ROM | 64 words of 6 bits, laid out as 16 columns of 24 bits |
| First ROM words | `000100`, `011100`, `011100`, `011101` |
| Scale ROM | 16 entries of 7 bits |
| Rhythm ROM | 2-bit duration in, 4-bit value out |
| Tone generator | 7-bit LFSR (linear-feedback shift register), feedback is the XOR of the last two bits |
| One tone shift-register stage | 26 transistors, 13 PMOS and 13 NMOS |
| Clock divider | 9 toggle flip-flops, divides by 512 |
| Beat and tempo generators | One 4-bit LFSR each |
| Program counter | 6-bit counter made of chained toggle flip-flops |
| Pads | 8, for a package with 3 pins |

He also published his [hand-read ROM bits](https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611)
as a Python file. That is a ready-made regression test for our ROM extraction.

Rules for using it:

- **Use it only to check results, never as input.** Otherwise a net marked `image` in our evidence model
  would not really come from the image.
- **Do not commit the photo or the gist.** We found no licence on the article, the site index or the gist.
  Ask for permission, or keep a download script with the SHA-256
  `8c0abc18dec3e4d04e9ba23eda822fa0eace83fe853b35e8a54c92eee07679a6`.
- **Do not hard-code the tone dividers from the text.** We simulated the described LFSR. Note G4 needs 84
  shifts, as stated, but B5 needs 33, not 34. The article seems to count states in one case and shifts in
  the other. The simulated netlist should decide.

**The clocked inverter.** The published schematic of a shift-register stage contains stacks of two PMOS and
two NMOS transistors. One pair is driven by the data and the other by the clock and its inverse. The output
floats when the clock turns the stack off. Our gate library needs this cell in addition to the inverter
and the transmission gate.

**A second test chip.** Shirriff's [2024 article](https://www.righto.com/2024/01/reverse-engineering-cmos.html)
covers the K561IE11, also metal-gate CMOS. It is a copy of the Motorola MC14516B 4-bit counter, so its
function is documented. The datasheet counts 319 elements including diodes, so a bit over 300 transistors. It
would show whether our thresholds work on a second process. The photo belongs to Martin Evtimov; ask before redistributing it.

## Projects

### Yosys extract

Yosys (ISC licence) was already chosen as an external tool. Its `extract` pass finds subcircuits that match
a library, using subgraph isomorphism (`passes/techmap/extract.cc`, `libs/subcircuit/`). It is meant for
logic cells, but it also works on transistors written as black-box cells. **[tested]** with Yosys 0.72.

```
extract -map cells.v -swap NMOS S,D -swap PMOS S,D
```

In our tests it recognised a NAND2, an inverter, a transmission gate and a clocked inverter, with source and
drain in mixed order. A transistor without a partner was correctly left over.

Two mistakes to avoid. Both happened in our first attempt:

- **Write the supplies as constants** (`1'b1` and `1'b0`), in the chip and in the library. If they are
  ordinary ports, an inverter also matches inside a NAND stack, with an internal node as its ground.
- **Do not declare the NMOS and PMOS black boxes inside the library file.** Yosys then treats them as
  patterns and replaces single transistors with empty cells.

Use `extract_order` so that larger cells are tried first. The clocked inverter needs a second library entry
if the clocked transistors sit next to the supply rails instead of next to the output.

`extract -mine` searches for frequent unknown subcircuits, which could help find repeated cells (not tested).
Do not expect `extract_counter` to find our counters: according to its help text it looks for down-counters by
default, and ours are ripple counters and LFSRs. Block recognition remains our own work.

Yosys was not installed on the development machine. The `yowasp-yosys` package from PyPI worked for the
tests; the first start took about 16 seconds.

### mmo-chip

- **What it is:** a browser tool for reverse-engineering gate-array and standard-cell chips. It is active and
  the closest project to ours.
- **Input:** the user draws the layers of each cell by hand. The layer types are diffusion, polysilicon,
  metal 1/2, contact and via (`shared/src/types.ts`). A transistor is polysilicon over diffusion, so there is
  no way to describe a metal gate.
- **Core algorithm:** `frontend/src/lib/extraction/cell.ts` splits diffusion at each gate, joins nets with
  union-find, pairs transmission gates, then groups the rest into pull-up and pull-down networks.
  `frontend/src/lib/schematic/spTree.ts` breaks a network into series and parallel parts, and `logic.ts`
  turns that into a Boolean expression.
- **Machine learning:** a U-Net for vias and traces (`ml/model.py`). No trained weights are in the repository.
- **Verdict: port parts.** About 1,000 lines in `spTree.ts`, `logic.ts` and `gates.ts` are independent of the
  user interface and map directly onto our `Transistor` and `Gate` classes.

Good ideas to take over:

- It derives the function from the pull-down *and* the pull-up network and warns if they disagree. For us
  that is a strong check for a wrong contact.
- It names its problems (`RAIL_TO_RAIL_TRANSISTOR`, `ISOLATED_NMOS_CLUSTER`, `PUN_PDN_MISMATCH`). We can use
  the same categories in `Issue`.
- `backend/src/imaging/specimen.ts` aligns all copies of a cell and takes the median, so debris disappears.

Limits **[from code]**:

- For a clocked inverter, the two networks disagree. The code warns and then uses the pull-down result, which
  is wrong because the output can float. Remove these cells first.
- Networks that are not series-parallel give no function.
- We found no unit tests for the extraction files, so a port needs its own tests.

### dietools

- **Use the upstream repository.** SiliconAnalysis/dietools is a fork that stopped in January 2017. The
  original, [galibert/dietools](https://github.com/galibert/dietools), has commits up to March 2024 and the
  same BSD-3-Clause licence.
- **The only tool we found with a metal-gate mode.** The keyword is `nmos-metal-gate`, handled by
  `nmos_metal_gate()` in `generate-circuit/generate-circuit.cc`.
- **Input:** a hand-traced Inkscape SVG, converted to one bitmap each for active, gates, metal, vias and
  capacitors. The gates are drawn by the user. Telling a gate from a crossing, our hardest problem, is not
  solved here.
- **Core algorithm:** flood fill per layer, nets through vias, then each gate region takes the metal above it
  as its gate net. It stops with an error unless a gate has exactly two neighbours.
- **Limit:** transistor extraction has no PMOS/NMOS distinction.
- **Verdict: port one algorithm.** `build_transistors_compute_force_dir()` measures drive strength (W/L) by
  spreading a distance map from source to drain and summing 1/distance along the edge. This works for any
  gate shape.

Why we need it: `extract/connect.py` takes W and L from the bounding box of the largest gate piece. That is
fine for straight gates but wrong for the zig-zag gates in the output drivers and the RC oscillator, whose
sizes matter for the ngspice simulation.

### chipsim-tools

- **What it is:** three small command-line tools that turn clean layer images into a netlist for the
  visual6502 simulator. Includes a CMOS mode with one metal layer.
- **Core algorithm:** `netlist.cpp` merges polygons that share a via, then moves each transistor outline two
  pixels in every direction to find the diffusion on both sides.
- **Why it does not fit:** the gate net is searched only among polysilicon polygons, so every metal-gate
  transistor would be reported as having no gate **[from code]**.
- **Verdict: export format.** Writing `segdefs.js` and `transdefs.js` is easy and gives us a visual simulator
  for free. The CMOS version differs from the visual6502 original: segments have no pull-up column, and
  transistors have an extra true/false value for PMOS.

### visual6502

- **Licence:** there is no licence file. The simulator files (`chipsim.js`, `wires.js`, `macros.js`) carry an
  MIT header. The 6502 and 6800 polygon data is CC BY-NC-SA 3.0, and some files, including the Z80 data, have
  no header at all. Do not use the chip data. Without a licence, all rights stay with the author.
- **Core algorithm:** `chipsim.js` groups all nodes joined by conducting transistors. Ground wins, then
  power, then pull-ups; otherwise the group keeps its old state.
- **Limit:** the original treats every transistor as NMOS. We need PMOS to conduct on a low gate.
- **Verdict: idea only.** A switch-level simulator like this is roughly a hundred lines of Python. It lets us
  test the transistor netlist before any gate is recognised, and it keeps the state of latches.

### KLayout

- **Licence:** the `LICENSE` file is GPL version 3. Source headers say version 2 or later, and the PyPI package
  says GPL-3.0-or-later.
- **Input:** polygons, for example a GDS file made from our masks. It does not read photos.
- **Core algorithm:** the transistor extractor in `src/db/db/dbNetlistDeviceExtractorClasses.cc` finds gate
  regions that touch diffusion and measures W and L. `dbNetlistCompareCore.cc` compares two netlists by
  matching neighbours and backtracking.
- **Metal gates are possible:** the gate shape (`G`) and the conductor carrying the gate signal (`tG`) are
  separate layers, so `tG` can be our metal layer **[from code]**, not tried.
- **Verdict: optional external tool.** Export our masks as GDS, let a separate script extract a SPICE netlist,
  and compare it with ours. This finds mistakes in our connectivity code. It cannot find mistakes in the
  masks, because both sides start from the same masks.

To write GDS without GPL code, `gdstk` is available under the Boost licence. Its author archived it in October
2026, so keep the exporter small and easy to replace.

### HAL

- **What it is:** a mature framework for analysing gate-level netlists, with a graphical interface and Python
  bindings. Last release 4.5.0, September 2025.
- **Input:** a Verilog or VHDL netlist and a gate library.
- **Core algorithm:** the relevant plugin is DANA (`plugins/dataflow_analysis/`), which groups flip-flops into
  registers by common control signals and common neighbours.
- **Fit:** weak for this chip. DANA penalises groups smaller than 8 by default, and our registers have 4 to 9
  bits, so expected sizes must be set. In a ripple counter each stage is clocked by the previous one, so there
  is no common clock to group by. HAL's automated builds cover Ubuntu and macOS, not Fedora-based systems.
- **Verdict: external tool, later,** for larger chips.
- **Prepare for it now:** describe our gates in one Liberty file. Yosys and HAL both read that format. Avoid
  HAL's own HGL format, which has breaking changes in the unreleased version.

### ReGDS

- **Input:** a transistor netlist in SPICE and a SPICE library of standard cells.
- **Core algorithm:** VF2 subgraph matching from Boost, with a weight code for transistor connections
  (`src/util/Boost_graph_wrapper.h`, `src/db/LibDatabase.cpp`). The library is turned into C++ source, so the
  tool must be recompiled for every new library.
- **Verdict: idea only.** It is GPL, awkward to use, and Yosys `extract` does the same job. The SoK survey
  could not reproduce its results.

### GNN-RE

- **Licence:** none found. Publishing on GitHub does not grant the right to reuse code, so treat it as all
  rights reserved.
- **What it does:** a Perl script (inside `Netlist_to_graph.zip`) turns gate netlists into a graph, and the
  separate GraphSAINT project classifies each gate as adder, multiplier, subtractor, comparator or control.
- **Verdict: not applicable.** The UM66T is mostly ROMs, counters and shift registers. None of those are
  classes, and flip-flops are not in the feature list.

### Degate

- **What it is:** the best-known open-source chip reverse-engineering program, with a Qt interface. Our photo
  could be loaded as a background for manual work.
- **Core algorithms:** cell search by normalised cross-correlation with hill climbing
  (`src/Core/Matching/TemplateMatching.cc`), via search with an averaged via image (`ViaMatching.cc`), and wire
  search by edge detection (`WireMatching.cc`).
- **Verdict: idea only,** because it is GPL. OpenCV's `matchTemplate` provides the same correlation. Averaging
  known contacts into a template is worth trying for our undecided contacts.

### Patterns and Deroute

- `ogamespec/Patterns` is a fork of `emu-russia/Patterns`. Both are CC0, so there are no licence limits.
- The name is misleading: we found no image recognition. It suggests library cells whose *size* is similar to
  the box the user draws (`patterns/patternwnd.cpp`), and the user picks one. It is a Windows program.
- The same group's Deroute is a manual wiring editor in C#, also CC0.
- **Verdict: not applicable.**

### polychip

- **Input:** an Inkscape drawing with metal, polysilicon, diffusion and contact layers. NMOS only.
- **Core algorithm:** `polychip/polychip.py` intersects polysilicon and diffusion with Shapely.
  `polychip/gates.py` builds a graph with transistors as edges and reads each connected part as a gate.
- **Verdict: idea only,** because it is GPL. Two rules are useful as concepts: a network feeding other gates
  from its middle is not a simple gate, and a latch is a multiplexer plus two inverting gates in a loop.

### netlistsvg

- **What it is:** draws a schematic as SVG from Yosys JSON, using the ELK layout library.
- **Limits:** no active development since January 2024. The built-in symbols cover logic gates and bipolar
  transistors but not MOS transistors, so transistor schematics need our own symbol file (`lib/analog.svg` is
  the example to follow).
- **Verdict: external tool.** Requires Node.js. Suited to single blocks; we did not test it on a whole chip.

### sky130 and gf180mcu

- **As training images: poor fit.** Both are silicon-gate processes with several metal layers. Their layouts
  look nothing like ours. A small generator of our own, drawing metal-gate cells with realistic colours,
  outlines and scratches, would be more useful.
- **As test data: very good.** In sky130, each cell comes as a transistor netlist (`.spice`) *and* as a logic
  description (`.functional.v`). `sky130_fd_sc_hd` has 437 cell layouts. We can feed the transistor netlist
  to our gate recogniser and compare the result with the known function, without any image. gf180mcu offers
  the same with `.cdl` files.
- **Do not clone them.** The sky130 cell library is about 0.5 GB and the gf180mcu one about 1.6 GB. Download
  only the files a test needs, and keep the Apache-2.0 notice.

### Smaller tools

| Tool | Licence | Use for us |
|---|---|---|
| [MaskRomTool](https://github.com/travisgoodspeed/maskromtool) | Own permissive text, or GPL | Reads ROM bits from photos along hand-placed rows and columns. A possible manual cross-check of our ROM result |
| [rompar](https://github.com/AdamLaurie/rompar) | GPL-2.0 | Same purpose, last change in 2020 |
| [Magic](https://github.com/RTimothyEdwards/magic) | Permissive (University of California) | Layout extraction. An alternative to KLayout without the GPL |
| [Netgen](https://github.com/RTimothyEdwards/netgen) | GPL-1.0 text | Compares two netlists; external use only |
| [OpenRule1um](https://github.com/mineda-support/OpenRule1um) | Apache-2.0 | 1 µm design kit, coarser than sky130 |

## Papers, datasets and models

### SAMSEM (arXiv 2603.16548, TCHES 2026)

- **What:** Meta's SAM2 model, fine-tuned to segment metal lines in electron-microscope images. The error rate
  is 0.62 % when trained on all 14 chips and 5.53 % on chips it has never seen.
- **Available:** models and scripts on [Zenodo](https://doi.org/10.5281/zenodo.21721262), MIT licence, 5.4 GB.
  The image data is not published, for legal reasons.
- **For us:** not needed now. Metal is the easiest layer in our photo, and the model was not trained on optical
  images. One idea is worth copying: it is trained to avoid opens and shorts rather than wrong pixels. We
  should measure our own segmentation in the same way.

### SoK: From Silicon to Netlist and Beyond (arXiv 2603.17883, TCHES 2026)

- **What:** a survey of 187 papers. The authors tested all 30 published artifacts and could reproduce key
  results for only seven.
- **Not reproduced:** ReGDS, GNN-RE, DANA (the HAL plugin) and REFICS. **Reproduced:** among others HAWKEYE,
  which is also part of HAL but only finds cryptographic circuits.
- **For us:** be careful with accuracy figures from papers. The survey also recommends counting *electrically
  significant differences* instead of pixel overlap.
- **Extra material:** test notes and install scripts for each artifact are on
  [Zenodo](https://doi.org/10.5281/zenodo.20797192) under CC BY 4.0.

### REFICS (WACV 2022)

- **What:** 800,000 synthetic electron-microscope images with ground truth, in two technology nodes. The paper
  states CC BY 4.0 and Trust-Hub as the download site.
- **For us:** not applicable. The images are grey-scale, delayered and nanometre-scale.
- **Idea:** generate images from layouts and add realistic errors. That is the model for our own generator.

## Suggested next steps

1. Decide what to do about the photo before the repository becomes public.
2. Add the known results as tests: first ROM words, 26 transistors per stage, LFSR feedback.
3. Write the Yosys cell library: inverter, NAND, NOR, transmission gate, clocked inverter.
4. Port the series-parallel code from mmo-chip for gates that are not in the library.
5. Test both on a selection of sky130 cells.
6. Compare repeated cells to settle undecided contacts and damaged spots.
7. Replace the bounding-box W/L before simulating the oscillator.

## Not verified

- **Reuse terms for the die photo and the ROM gist.** We found no licence. That is not proof that none exists.
- **Reuse terms of the second UM66T die photo** (UM66T19L on siliconpr0n.org). The site blocked automated
  access. The photo was downloaded by hand later; its licence is still unchecked.
- **Metal gates in the UM66T.** Shirriff describes gates as the places where metal lines widen, which fits,
  but his article does not use the term "metal gate".
- **KLayout with metal gates.** Based on the source code only.
- **mmo-chip and clocked inverters.** Based on the source code only; we did not run it.
- **REFICS download.** We did not find a working direct link on Trust-Hub, and we take the licence from the
  paper.
- **SAMSEM on optical images.** We found no such test. We did not download the archive.
- **HAL on Fedora-based systems,** and DANA on ripple counters. Expected behaviour, not tested.
- **Yosys `extract` on a full chip.** Tested only on circuits with up to nine transistors.
- **Image licences on zeptobars.com,** which shows other metal-gate CMOS chips such as the CD4049.

## Sources

Repositories:

- https://github.com/giulioz/mmo-chip
- https://github.com/galibert/dietools
- https://github.com/SiliconAnalysis/dietools
- https://github.com/quietust/chipsim-tools
- https://github.com/trebonian/visual6502
- https://github.com/KLayout/klayout
- https://pypi.org/project/klayout/
- https://github.com/heitzmann/gdstk
- https://github.com/emsec/hal
- https://github.com/rachelselinar/ReGDS-Logic-Gate-Extraction
- https://github.com/DfX-NYUAD/GNN-RE
- https://github.com/DegateCommunity/Degate
- https://github.com/ogamespec/Patterns
- https://github.com/emu-russia/Patterns
- https://github.com/emu-russia/Deroute
- https://github.com/XekriRedmane/polychip
- https://github.com/nturley/netlistsvg
- https://github.com/YosysHQ/yosys
- https://pypi.org/project/yowasp-yosys/
- https://github.com/google/skywater-pdk
- https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd
- https://github.com/google/gf180mcu-pdk
- https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_sc_mcu7t5v0
- https://github.com/mineda-support/OpenRule1um
- https://github.com/travisgoodspeed/maskromtool
- https://github.com/AdamLaurie/rompar
- https://github.com/RTimothyEdwards/magic
- https://github.com/RTimothyEdwards/netgen

Articles, papers and data:

- https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html
- https://static.righto.com/images/um66t/die2.jpg
- https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611
- https://www.righto.com/2024/01/reverse-engineering-cmos.html
- https://siliconpr0n.org/archive/doku.php?id=mcmaster:umc:um66t19l (access blocked)
- https://zeptobars.com/en/read/CD4049-cmos-inverter-metal-gate
- https://arxiv.org/abs/2603.16548
- https://doi.org/10.5281/zenodo.21721262
- https://arxiv.org/abs/2603.17883
- https://doi.org/10.5281/zenodo.20797192
- https://par.nsf.gov/servlets/purl/10400717
- https://trust-hub.org
