# DeSiliconizer

**From Silicon to Source.** DeSiliconizer extracts transistors, connections and logic gates from die photographs of
old metal-gate CMOS chips with one metal layer, and writes a netlist, a schematic for KiCad and Verilog.

It is at an early stage (0.1) and has been tried on one real chip, the UM66T melody chip. The 1,701 transistors
extracted from photographs of two dies play its melody, "Für Elise", in simulation
([WAV, 3 MB](projects/um66t-19l/melody.wav)). The generated Verilog does not play it yet.

**[Try it in your browser](https://smhgzll.github.io/DeSiliconizer/)**: press **Listen** and watch which part of the chip works when, or press **Melody** and write
another tune into it. Nothing to install.

![The chip as the program sees it](docs/images/um66t_extracted.png)

*The UM66T as the program sees it. Green: NMOS transistors, pink: PMOS transistors, grey: metal. This is drawn from the
extracted data with parts of standard size, not a photograph. The block names were added by hand.*

## Goal

DeSiliconizer is meant to become a general decompiler for hardware: photographs of a chip go in, and a circuit comes out that
can be simulated, read and finally run on an FPGA. Every transistor must point back to its place in the photograph. What is
inferred is marked, and what could not be read is listed instead of made up.

## The test chip

The UM66T is a melody chip of the 1980s for greeting cards and toys. It looks like a transistor with three legs, and it
plays its built-in melody when it gets a battery and a loudspeaker.

[Ken Shirriff opened one, photographed it and explained the whole circuit by hand](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html).
That makes it a good test: the program works from photographs, and the article shows what should come out. Its die
photograph can be seen there too. That chip plays Christmas songs. Our metal comes from another version, the UM66T19.

![Block diagram of the UM66T](docs/images/um66t_blocks.svg)

*Redrawn after the block diagram in Maplin Magazine, March 1988, which the article shows. The colours give the state of our extracted circuit.*

### How it plays a note

There is no processor inside, only counters, small memories and shift registers. The first note as an example:

1. The **program counter** selects a note in the **melody ROM**. It reads `1010 00`: four bits for the pitch, two for the length.
2. `1010` selects a start value in the **scale ROM**. The **tone generator**, a shift register with feedback, needs 34 clock
   cycles from there to its end value. Then it starts again.
3. A flip-flop halves this rate. With a clock of 44,830 Hz that gives 44,830 / 34 / 2 = 659 Hz, an E5.
4. `00` does the same for the length. The **rhythm ROM** gives a start value, and the **beat generator** counts to the end of the note.
   The **tempo generator** slows this down by a fixed factor. Here the note lasts 0.34 seconds.
5. The **control logic** moves the program counter on to the next note.

The tune is set by the metal layer alone. The maker could sell the same chip with another melody by changing one mask.

### What was found of each block

| Block | What it does | In the extracted circuit |
|---|---|---|
| Oscillator | Makes the clock from a resistor and a capacitor | Analog, not simulated. The clock is given from outside |
| Clock divider | Divides the clock by 512 | Found as a counter with 9 stages |
| Program counter | Steps through the 64 notes | 5 of 6 stages found as a counter, all 64 addresses are reached |
| Melody ROM | Holds pitch and length of every note | Found as an array, 384 of 384 bits read right |
| Scale ROM | Turns the pitch code into a start value | Found as an array, all pitches right |
| Tone generator | Makes the tone | Works, drawn as a 7-bit shift register with feedback |
| Rhythm ROM and beat generator | Set the length of a note | Work, the 4-bit shift register was found |
| Tempo generator | Sets the overall speed | Works, found as two halves |
| Control logic and output | Start, next note, end, loudspeaker | Work for this melody. Pause, mode and test pins are not examined |

The program also draws the circuit with ordinary symbols, one sheet per block. This is the tone generator: seven flip-flops in a row, each with a
selector in front that loads the start value (`SCALE`) or passes the bit before it.

![Schematic of the tone generator](docs/images/tone_schematic.svg)

One stage of the clock divider, as extracted. A transistor sits wherever a widened piece of metal covers the gap between two silicon areas:

<img src="docs/images/divider_stage.png" width="380" alt="One stage of the clock divider with its transistors">

## Where we are

| Step | State |
|---|---|
| Photograph to metal and silicon areas | Works for this kind of chip. Needs some colour samples marked by hand, 18 for the UM66T |
| To transistors and connections | Works with two photographs. One photograph of a damaged die was not enough |
| To gates, flip-flops and counters | 91 % of the signal nets are explained. Larger blocks have no names yet |
| To a running circuit | **The transistors play the melody** in simulation and in the browser |
| To Verilog | Is written, but 33 nets are open and it does not play the melody yet |
| To an FPGA | A bitstream was built, but never tried on a board. Postponed |
| To a circuit board without any IC | Is drawn completely and plays the melody in simulation. **Never built** |

[![The chip playing in the browser as a block diagram](docs/images/browser.png)](https://smhgzll.github.io/DeSiliconizer/)

*The [demo page](https://smhgzll.github.io/DeSiliconizer/), which `desiliconizer view` also opens on your computer. The transistors run in the browser at the speed of the chip, and you hear what they put out. A part of the diagram lights up while its transistors switch. The names and the arrangement of the parts are written by hand. The same page also shows the schematic, the layout and the circuit board.*

You can also change the circuit there: cut and draw wires, place transistors, save your edits, export a netlist. The melody editor
rewires the gates of the ROM, as the factory did for each version of the chip. In a test with three known tunes, the original and
twelve random melodies, the transistors played all 799 notes as written.

[![The circuit board, with the name of every part of the chip](docs/images/board_tracks.png)](docs/USER_GUIDE.md#a-circuit-board-of-single-transistors)

*The chip as a circuit board, drawn by `desiliconizer board`: 2,554 single parts (transistors, resistors, capacitors, two diodes) on
26.5 x 26.7 cm with four copper layers. Pink: PMOS, green: NMOS, orange: capacitors, white: resistors, red and blue: tracks on the front and the back.
The clock, the power-on pulse and the supply are not from the chip; they were added and have a row of their own at the top.*

![The board in three dimensions while the melody plays](docs/images/board_live.jpg)

*The same board in the browser page, in three dimensions, while the melody plays. You can turn it, fly along the tracks and click every part. Light
transistors conduct, orange tracks are high, blue ones low. The board exists only as a drawing so far.*

| UM66T | One photo of a damaged die | With the metal of a second, undamaged die |
|---|---|---|
| Transistors found | 1,145 PMOS, 725 NMOS | 950 PMOS, 751 NMOS |
| Signal nets explained as logic | 25 % | **91 %** |
| Melody ROM bits right | 338 of 384 | **384 of 384** |
| Notes played right in simulation | none | **63 of 63** |

**Is it right?** The list of songs in the data sheet names the UM66T19 "For Elise", and that is what the extracted transistors play.
The program knows neither the list nor the melody. Still, parts that this melody does not use can be wrong. There is no complete
reference for this chip, and an explained net is one that forms a complete gate or storage node, not one proven right.

**What was given by hand:** the colour samples, the names of four nets, a power-on pulse, the clock frequency, and two corrections at one place
(a contact and an edge of the silicon that the program had read wrongly). The article gives
64 kHz for a real chip. At that clock the melody would be about 6.6 semitones higher and 1.5 times as fast. We chose
44,830 Hz so that the first note is the E5 of the score.

On drawn test dies with a known netlist, never used for tuning, 22 of 28 netlists came out exact. A counter with a reset
is read badly: 0 of 7. All figures, and how to repeat them, are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What is left

For the UM66T:

- **Melody in Verilog.** The ROM lines are charged first and read afterwards, which the logic recognition does not understand yet.
- **Finding the larger blocks**, such as the tone generator, by program. Their names and outlines are written by hand so far.
- **25 nets with half a driver or none.** Most of these are probably errors of the program.
- **A model of the oscillator**, so that the clock no longer has to be given.

For a general tool:

- **A second real chip.** In progress, and the most important open point. An RCA CD4035A gives 214 transistors and 37 gates, but does not run in simulation yet. Nine more photographs of the same technology give 49 complete gates between them, nine of them on a chip kept aside as a blind test, see [the figures](docs/BENCHMARKS.md#other-real-chips).
- **Other processes.** Chips with polysilicon gates or several metal layers, which means nearly all modern ones, cannot be read yet.
- **Better results from one photograph.**
- **A test on a real FPGA board**, the Sipeed Tang Primer 20K.
- **Building the circuit board.** So far it exists only as a drawing that passes KiCad's checks and the simulations.

The full list is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Install

Linux, Python 3.11 or newer. No GPU is needed.

```sh
git clone https://github.com/smhgzll/DeSiliconizer.git && cd DeSiliconizer
python -m venv .venv && . .venv/bin/activate
pip install -e '.[gui,dev]'
desiliconizer info          # shows which external tools were found
```

These tools are optional and only used for checks and FPGA builds: Yosys, Icarus Verilog, Verilator,
nextpnr-himbaechel and gowin_pack (all part of
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build)), ngspice and KiCad.

## Quick start

With a drawn test chip, which needs no photograph:

```sh
desiliconizer synth counter /tmp/counter
desiliconizer run /tmp/counter
```

With the UM66T:

```sh
python scripts/fetch_um66t.py                    # the photo is not part of this repository
desiliconizer run projects/um66t --fpga          # one to three minutes
desiliconizer gui projects/um66t
```

The melody needs a second photograph, which is not part of this repository either and has to be downloaded by hand: the UM66T19L
die on [siliconpr0n.org](https://siliconpr0n.org/archive/doku.php?id=mcmaster:umc:um66t19l). Save it as
`um66t/umc_um66t19l_mcmaster_mz_mit20x2.jpg`, then:

```sh
desiliconizer run projects/um66t-19l             # about ten minutes
desiliconizer view projects/um66t-19l            # opens the browser page; press Listen
desiliconizer play projects/um66t-19l --seconds 34    # writes the sound to a WAV file
desiliconizer board projects/um66t-19l           # draws the circuit board, about three minutes
```

With your own chip, see the [user guide](docs/USER_GUIDE.md).

## What you get

`desiliconizer run` writes these files to `<project>/output`:

| File | Content |
|---|---|
| `annotated_die.png`, `layers/` | The photograph with all findings, and one picture per layer |
| `transistors.json`, `connections.json` | Devices and nets, each with position, evidence and confidence |
| `logic_gates.json`, `functional_blocks.json` | Recognised gates, latches, counters, shift registers, arrays |
| `transistor_netlist.spice` | Transistors with sizes measured in the photograph |
| `gate_level.v` | Logic that follows directly from the transistors |
| `reconstructed_rtl.v` | Registers in readable form. **Inferred**, and checked against `gate_level.v` |
| `testbench.v` | Compares the two Verilog files |
| `kicad/` | The schematic as a KiCad project, one page per block. Also as a PDF if KiCad is installed |
| `schematic.svg`, `schematic/` | The same sheets as pictures |
| `layout.gds` | Layout for KLayout and others |
| `chipsim/index.html` | The chip running in your browser as block diagram, schematic and layout, with live sound; also files for ChipSim |
| `fpga/gowin/` | Project for the Sipeed Tang Primer 20K, for Gowin EDA or open tools |
| `board/` | Written by `desiliconizer board`: KiCad board, parts list, positions, pictures and Gerber files |
| `verification_report.html` | Every check with its result, and all open points |

## Documentation

- [User guide](docs/USER_GUIDE.md): your own chip, corrections, the desktop application
- [Architecture](docs/ARCHITECTURE.md): how it works and where to extend it
- [Benchmarks](docs/BENCHMARKS.md): measured accuracy and its limits
- [Roadmap](docs/ROADMAP.md): what is missing
- [Research](docs/RESEARCH.md): existing tools and papers
- [Third-party software](THIRD_PARTY.md)

## Sources

- Ken Shirriff, [Reverse-engineering a tiny 1980s chip that plays Christmas tunes](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html):
  the first die photograph and the explanation of the circuit
- [Ken Shirriff's blog](https://www.righto.com/), with many more chips taken apart and explained
- [Melody ROM bits read by hand](https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611), also by Ken Shirriff, used only to score our result
- [UM66T19L on siliconpr0n.org](https://siliconpr0n.org/archive/doku.php?id=mcmaster:umc:um66t19l): the second die photograph

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE). The die photographs are not part of this repository:

- The first is by [Ken Shirriff](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html) and states no licence.
- The second is from siliconpr0n.org. Its terms have not been checked.

Ask the authors before you publish the photographs or pictures that show them, such as `annotated_die.png` or
`chipsim/die.jpg`. The pictures on this page show only what the program extracted, not the photographs.
