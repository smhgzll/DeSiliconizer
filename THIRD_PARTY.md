# Third-party software and data

DeSiliconizer contains no code copied from other projects.

## Python packages (installed by pip)

| Package | Licence | Used for |
|---|---|---|
| NumPy | BSD-3-Clause and others | Everywhere |
| SciPy | BSD-3-Clause | Graphs, sparse matrices, minimum cuts |
| OpenCV (`opencv-python-headless`) | Apache-2.0 | Image processing, alignment |
| NetworkX | BSD-3-Clause | Netlist comparison |
| gdstk | BSL-1.0 | Writing GDSII |
| Shapely (contains GEOS, LGPL-2.1) | BSD-3-Clause | Own check of the finished circuit board |
| PySide6-Essentials (optional) | LGPL-3.0, GPL or commercial | Desktop application |
| pytest, pytest-xdist (development) | MIT | Tests |

## External programs (optional, run as separate processes)

| Program | Licence | Used for |
|---|---|---|
| Yosys | ISC | Synthesis |
| nextpnr | ISC | FPGA placement and routing |
| Project Apicula (`gowin_pack`) | MIT | Gowin bitstreams |
| Icarus Verilog | GPL-2.0 | Simulation |
| Verilator | LGPL-3.0 or Artistic-2.0 | Lint |
| ngspice | BSD-3-Clause and others | SPICE check |
| openFPGALoader | Apache-2.0 | Loading the board |
| KiCad (`kicad-cli`) | GPL-3.0-or-later | PDF of the schematic, check of its netlist; check, pictures and Gerber files of the circuit board |

## Ideas

The switch-level simulator follows the published method of visual6502's `chipsim.js`; it was written anew,
and so was the browser page. The files `segdefs.js`, `transdefs.js` and `nodenames.js` follow the format written by
chipsim-tools (BSD-2-Clause); no code was taken from either project.
The symbols of the schematic and the footprints of the board were drawn for this project; none come from KiCad's libraries. The board file names
KiCad's 3D models by their path; they are not included.
The board router follows the published PathFinder method (negotiated congestion) and was written anew.
See [docs/RESEARCH.md](docs/RESEARCH.md) for all projects and papers that were studied.

## Melodies in the browser page

The example melodies are free of rights. The notes of "The Trout" follow the voice of Schubert's *Die Forelle*, D. 550, in the score of
[OpenScore Lieder](https://github.com/OpenScore/Lieder) (CC0-1.0), shortened to fit the chip.

## Data that is not included

- **UM66T die photograph**, Ken Shirriff, [righto.com](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html).
  No licence stated. `scripts/fetch_um66t.py` downloads it and checks its hash.
- **UM66T19L die photograph**, [siliconpr0n.org](https://siliconpr0n.org/archive/doku.php?id=mcmaster:umc:um66t19l).
  Its terms have not been checked. It has to be downloaded by hand.
- **UM66T ROM bits read by hand**, Ken Shirriff, [gist](https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611).
  No licence stated. Only the benchmark uses them, to score the result.
