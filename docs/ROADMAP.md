# Roadmap

## Missing for the UM66T

With two photographs the extracted transistors play the whole melody ([BENCHMARKS.md](BENCHMARKS.md)). Still missing:

- **The melody on the FPGA.** The bare transistors play, the Verilog does not yet: 33 nets of the logic model are open, and the lines of
  the melody ROM are among them. They are charged first and read afterwards, which the logic recognition takes for a conflict
  between power and ground. Next step: recognise such precharged lines, and give the FPGA top level a power-on pulse.
- **Ten nets with too many paths** for the exact analysis, most of them around the ROMs.
- **Nets with half a driver or none** (19 and 6). The second die is undamaged, so most of this is due to the program.
- **The oscillator.** It needs resistors, which the program does not model. Its net therefore counts as undriven and the clock
  has to be given. The large plate at (1670, 6137) is its capacitor.
- **Names for the blocks.** The names on the page and in the schematic are written by hand (`blocks.json`). The program itself finds only flip-flops,
  gates, counters and arrays.
- **The sixth stage of the program counter** and the oscillator are drawn as single transistors and gates, because no rule fits them.
- **One photograph alone is not enough.** The damaged die still gives 25 % of the nets and no melody.
- **A photograph with the metal removed** would settle the colours and most crossings.

## Missing in general

- **A second real chip.** In progress. The RCA CD4035A gives 217 transistors and 37 gates, but a clock driver and some gates
  of the input circuits are missing, so it does not run in simulation. Nine more photographs of the same technology give
  80 complete gates between them, see [Benchmarks](BENCHMARKS.md#other-real-chips).
- **Missing connections on the CD4035BK.** 105 of 109 bars marked as gates by eye become transistors, but 35 nets have no driver and 18 have half a driver.
  Many of them are single wires at which no contact was found at all. The wells beside the pads are still read as strips; only their false connections are dropped.
- **A lone contact as wide as a gate** is taken for a transistor at a few places of the CD4035A, and at one of the CD4035BK, where it blocks a strip that ends there.
- **Finding the wells on other chips.** Works on both CD4035 and, for the transistors, on the CD4046. Largely on the HCF4056, partly on the CD4011 and, as far as the numbers tell, the CD4516. Not on the CD4000.
- **Open surfaces at the edge of the die** are read as p on the CD4046. There are no transistors on them, but the wells beside the pads come out wrong.
- **Connections of the HCF4056.** 41 nets have no driver (63 before) and 45 have half a driver (38 before). Strips that run into a long source opening are still missed, and a wide bar that
  stands alone is still taken for a gate at a few places.
- **Contacts wider than gates.** So it is on the CD4011. The program takes the wide ones for gates everywhere.
- **Connections of the CD4046.** 144 of 159 gates and 184 of 232 contacts are found, and 91 % of the contacts of the program are real. 16 gates are
  complete, but 20 nets have no driver and 29 have half a driver. A wrong contact spoils more than one gate.
- **Photographs without black steps in the oxide** (K561IE11, MC14534). There is hardly any evidence for wells or gates yet.
- **Contacts that differ from their copies.** If nearly all equal cells have no contact at a place, a real one there is
  dropped. This spoils four of seven test dies with a counter that has a reset.
- **Speed with two photographs.** The analysis takes about eight minutes, most of it in repeated extraction of all places.
- **Tests for single rules.** Many rules for two photographs are only covered by runs on whole dies.
- **Polysilicon and several metal layers.** Each needs its own extractor.
- **Machine learning.** Used for one question so far: a small model that each photograph trains on itself tells p from n silicon. For gates and contacts a
  learner was [no better than the rule](BENCHMARKS.md#other-real-chips). A larger network needs more chips with known answers. Photographs of the same die with and
  without its metal give such answers; three such chips are known by now.
- **Width and length of bent gates.** Sizes are right for straight gates only.
- **SPICE simulation over time.** Done for short stretches of the circuit board only. Of the netlist of the chip nothing beyond the operating point has been run.
- **Clock timing.** The own simulator treats clock nets as fast, so it cannot find a clock driver that is too weak.
- **A test on the FPGA board.**
- **A real circuit board.** `desiliconizer board` draws it, nobody has built one. It should also warn of places where power and ground fight for long without a
  resistor between them: one such reading error was found only because ngspice showed 80 mA of supply current.
- **A power-on state for the program counter.** The pulse does not reset it, so after power-on the melody can begin at any note, on the chip as extracted and on the
  board. Whether the real chip does the same is not known.
- **The schematic in the desktop application** is still the older, crowded one. Page, SVG and KiCad show the new sheets.
- **VHDL and SystemVerilog backends.**
