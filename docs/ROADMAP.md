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
- **One photograph alone is not enough.** The damaged die still gives 27 % of the nets and no melody.
- **A photograph with the metal removed** would settle the colours and most crossings.

## Missing in general

- **A second real chip.** In progress. The RCA CD4035A gives 212 transistors and 38 gates, but a clock driver and some gates
  of the input circuits are missing, so it does not run in simulation. Six more photographs of the same technology give
  one complete gate between them, see [Benchmarks](BENCHMARKS.md#other-real-chips).
- **Missing connections on the CD4035BK.** Gates and contacts are told apart by the width of their metal now, and 92 of 106 gates marked
  by eye become transistors. Ten of 21 NMOS gates are still missing, mostly because the regions beside them are in pieces, and 52 nets have no driver.
- **A lone contact as wide as a gate** is taken for a transistor at a few places of the CD4035A.
- **Finding the wells on other chips.** Works on both CD4035 photographs, not on the CD4000, MC14534 and CD4516.
- **Photographs without black steps in the oxide** (K561IE11, MC14534). There is hardly any evidence for wells or gates yet.
- **Contacts that differ from their copies.** If nearly all equal cells have no contact at a place, a real one there is
  dropped. This spoils four of seven test dies with a counter that has a reset.
- **Speed with two photographs.** The analysis takes about eight minutes, most of it in repeated extraction of all places.
- **Tests for single rules.** Many rules for two photographs are only covered by runs on whole dies.
- **Polysilicon and several metal layers.** Each needs its own extractor.
- **Machine learning.** Not used. In a [small trial](BENCHMARKS.md#other-real-chips) a learner needed about 20 examples of the chip itself;
  what it had learned on other chips did not carry over. So the first use would be per chip: the places that the rules are sure of, or a few
  that a person marks, teach it to judge the doubtful ones, and its answers are marked as inferred. A larger network needs more chips with known answers.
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
