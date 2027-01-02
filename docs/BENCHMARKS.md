# Benchmarks

Measured on 2026-12-27 and 2026-12-28 with version 0.1.0 on a 12-thread desktop CPU; the test dies, the share of explained
nets and the other real chips again on 2026-12-30. To repeat:

```sh
python scripts/fetch_um66t.py
python benchmarks/run.py --rom gist.txt --json result.json     # --rom is optional, see below
```

## Test dies with a known netlist

`desiliconizer/synthdie` draws five small circuits in the style and colours of the UM66T photograph. The
extracted netlist counts as exact only if it is isomorphic to the drawn one: same transistors, same
connections. Seeds from 101 up were not looked at while the program was tuned.

| Circuit | Exact netlists |
|---|---|
| Counter | 7 of 7 |
| Gates | 5 of 7 |
| Shift register | 5 of 7 |
| Shift register with feedback (LFSR) | 5 of 7 |
| **These four** | **22 of 28** |
| Counter with a reset, added on 2026-12-26 | **0 of 7** |

Each circuit is drawn seven times: at noise 2.5 to 6 without scratches, and with 3 and 10 random scratches.

- **The counter with a reset is read badly.** In four of the seven dies all 64 transistors are found, but a real
  contact is dropped because nearly all similar cells have none there. At noise 4 its well is misread.
- **Two dies lie right on the edge.** With one thread per process (`OMP_NUM_THREADS=1`) one counter with a reset comes out exact and one LFSR less, so 21 of 28 and 1 of 7.
  Rounding differs with the number of threads. The sum is 22 of 35 either way.

**Limits.** These dies share their colours and drawing rules with the chip the program was developed on.
They show how stable the program is, not how well it reads an unknown chip.

## UM66T

### One photograph

A damaged die, 7915 x 7568 pixels (`projects/um66t`). "Assisted" is the same project with six manual
corrections in one block whose polarity the program itself reports as doubtful. The region labels and these six
corrections were read from the photograph by the AI assistant that wrote the program, not by a chip expert.

| | Automatic | Assisted |
|---|---|---|
| Transistors | 1,145 PMOS, 725 NMOS | 1,176 PMOS, 713 NMOS |
| Labelled regions, tuned set | 150 of 156 | 150 of 156 |
| Labelled regions, validation set | 35 of 48 | 44 of 48 |
| Melody ROM bits right | 338 of 384 | 338 of 384 |
| Clock divider stages found (the chip has 9) | 8 | 8 |
| Stages that divide by two on bare transistors | 8 | 8 |
| Signal nets explained as logic | 25 % | 25 % |
| Nets without any driver | 180 | 177 |

- **The 25 % were 27 % before.** Nothing is read worse: eight of the 86 gates could be no gates, because their output was among their own
  inputs or one wire switched both transistor types between the same two nets. They no longer count.
- **No complete transistor reference exists for this chip**, so the transistor counts cannot be scored.
- **The validation points are not an untouched test set.** They were looked at during development.
- **ROM:** 19 gates are missing, 17 are not connected, 6 bits are wrong and 4 are connected to both sides.
  Almost all of these lie in scratched rows and columns. The reference is Ken Shirriff's
  [hand-read gist](https://gist.github.com/shirriff/b06676f3a909dec01a373cf7d1903611); it is only used for scoring.
- **Six corrections** fix the labels of the doubtful block but do not raise the share of explained nets.

### Two photographs of two dies

`projects/um66t-19l` combines the photograph above with one of another die (mask TU3613F-019, UM66T19L, 3087 x
2809 pixels). The second die has the same layout and undamaged metal, but all its bare surfaces have nearly
the same colour. The metal is taken from the second die and the colours from the first. **The result is
therefore not a reading of one single chip**: metal and ROM contents are those of the second die, while n and p
areas are assumed to be equal on both.

| | First photo alone | Both photos |
|---|---|---|
| Transistors | 1,145 PMOS, 725 NMOS | 950 PMOS, 751 NMOS |
| Signal nets explained as logic | 25 % | **91 %** |
| Nets without any driver | 180 | **6** |
| Nets with half a driver | 168 | **19** |
| Nets that can be tied to power and ground at once | 14 | 31 |
| Flip-flops | 8 | 24 |
| Divider stages that divide by two on bare transistors | 8 of 8 | 9 of 9 |
| Stages of a second counter that do so (it has a reset) | not found | 5 of 5 |
| Labelled regions, tuned and validation set | 150 of 156, 35 of 48 | 150 of 156, 45 of 48 |

- **The chip plays its melody on bare transistors** (see below), but 33 nets are still open; see the [roadmap](ROADMAP.md).
- **Five places are settled by what the circuit asks for** (`extract/drivers.py`, `connect.py: _taps`): a missing half of a
  driver, a strip that only passes below a wire, two gates tied to the body and an option tied to VDD. Each rule was
  made for one of these places and fits nowhere else on this chip but for one further tied gate, so there is no error rate for them.
- **More nets than before can be tied to both rails** (31, before 16). Most of them are lines of the melody ROM and its neighbours, which
  are charged first and read afterwards. The check looks at each net without regard to time, so it may well be wrong there. This is not confirmed.
- **The tempo circuit needed nine more such rules, tone and rhythm about twenty** (listed below). They fit between one and six places each on the whole chip.
  That is too few for error rates, and there is no second chip to test them on.
- **Two corrections by hand, both at one place** near (2510, 1130): a contact, and an edge of the silicon. The program had tied the source of one transistor to
  ground, where it does not belong. With the contact put right, its neighbour lost the ground it does have, because the program did not see the edge between the two.
  This came to light when ngspice showed a short circuit on the circuit board (80 mA; now about 3 mA). Contact and edge can both be seen in the photographs.
  The melody was right before and after. The share of explained nets rose from 90 to 91 %.
- **An earlier version invented 14 transistors**, because the rule that replaces scratched-off metal also ran where the clean
  photograph plainly shows none. It is off with two photographs.
- **"Explained" is not "correct".** A net counts as explained if its transistors form a complete gate or storage node.
  No reference exists that would show whether it is the right one.
- **The second photo alone is not enough.** Resized and calibrated on its own it gave 127 transistors.
- **The ROM holds another melody.** Only 212 of 384 bits equal the hand-read ones, about what chance gives. So
  the bits were read twice: from the extracted circuit, and from the metal mask alone. All 384 agree. Both use the same mask, so this does not check the mask itself.
- **This takes about eight minutes**, against about 35 seconds for one photograph.

#### The chip reads its own melody ROM

`benchmarks/um66t_readout.py` runs counter, address decoder, select gates, ROM and pull-downs together as bare
transistors, steps through all addresses and compares the six outputs with the bits in the metal mask. It does so twice.

| | Clock, precharge and resets from outside | Chip on its own |
|---|---|---|
| Driven from outside | counter clock, precharge, two resets | power-on pulse, oscillator clock |
| Addresses reached | 64 of 64 | 64 of 64, in order |
| Output bits equal to the metal mask | **384 of 384** | **384 of 384** |

- **On its own** the chip clocks its tempo registers and makes the clock of the counter and the precharge pulse itself. The
  oscillator is an analog circuit that a switch simulator cannot run, so its clock has to come from outside.
- **After the last note it starts again**, after a pause of one sixteenth (code 000100, the first row of the ROM). An earlier version of
  the extraction stopped there; it had errors in that part of the circuit.

#### The chip plays "Für Elise"

`benchmarks/um66t_melody.py` listens to the two output pads of the same run and compares the tones with the notes of the piece.

| | Result |
|---|---|
| Tones | 63, then a pause and the start again |
| Right pitch | **63 of 63**, at most 0.17 semitones off |
| Right length | **63 of 63**, exactly 1, 3 or 4 sixteenths |

- **Pitch and tempo as a whole are chosen by hand.** The frequency of the oscillator cannot be read from a photograph. A clock of
  44,830 Hz makes the note with 136 half periods an E5 (659 Hz) and a sixteenth 0.34 s long. A faster clock raises both together.
- **A real chip runs faster.** The article gives 64 kHz. At 65,536 Hz the melody would be 6.6 semitones higher and 1.46 times as fast.
- **The rest is the chip's own work**: the order of the notes, their frequencies against each other, and their lengths. The
  extraction knows no melody. A wrong transistor in the ROM, the tone register or the length counter would be heard.
- **It does not check everything.** Parts that only hold a value, or that this melody does not use, can still be wrong.
- **How it works**, from the netlist: the first four bits of a code select a column of the scale ROM. This is the start value of a
  shift register with XNOR feedback, which runs from there to its end state; the count is the period of the tone. The last two
  bits select one of the start values of a second such register of four bits, which counts the length.
- **Four weak transistors pull the start lines of the length register low.** They are folded up below square plates and act as
  resistors. Without them all notes were equally long. The program finds these four and no others (`plates.py: folded_loads`).

#### Other melodies

```sh
python benchmarks/um66t_program.py projects/um66t-19l/output/design.json projects/um66t-19l/program.json
node benchmarks/um66t_melodies.js projects/um66t-19l/output/chipsim 12
```

The first command finds out what every place of the two ROMs does, by turning groups of them over and reading the outputs. All 384 places of
the melody ROM decide exactly one bit of one slot. The second writes melodies into the ROM as the browser page does and compares what the
transistors play with what was written: pitch within half a semitone, start and length within 0.2 units.

| Melody | Notes right |
|---|---|
| The original, Ode to Joy, Twinkle twinkle, Greensleeves | 161 of 161 |
| The Trout, with the clock at 64 kHz | 42 of 42 |
| 12 random melodies with 5 to 14 pitches | 638 of 638 |
| 6 more random melodies (first seed 101), first tried after the repair described below | 329 of 329 |

The first run got only 445 of 581 notes. The drawing had kept old metal beside about 60 gates, and at one place a new bit then tied a ROM line to power. The
drawing is now checked for that, and is not offered for editing if it fails.

#### The circuit board

```sh
desiliconizer board projects/um66t-19l
python benchmarks/um66t_board.py melody diodes analog       # about ten minutes
```

The board has 2,554 parts: 2,150 transistors, 192 resistors (one of them the trimmer), 208 capacitors, 2 diodes and 2 connectors. 252 of them are not from the chip:
clock, supply, power-on pulse and what single parts need to do the work of those on a die. Of the 1,701 transistors
150 are left out: 123 never conduct and 27 lead nowhere. It measures 26.5 x 26.7 cm, with 37.9 m of tracks and 4,441 vias.

| Check | Result |
|---|---|
| Tracks | All drawn; KiCad's rule check reports nothing |
| Netlist of the drawn copper, read by KiCad, against the parts | The same (tested on smaller boards, `tests/test_board.py`) |
| Whole melody, simulated as switches | **63 of 63** notes with the right pitch and length |
| The same with every part up to 30 % off, 7 boards | **7 of 7** boards play all notes right |
| The same with up to 50 % off, 6 boards | 4 of 6; the other two play 6 notes at a wrong pitch |
| 306 places where a diode inside a transistor could join two signals | None conducts |
| ngspice, five clock edges of the whole board, 11 runs with thresholds of 1.2 to 2.4 V | No wrong level among 1,645 in each |

- **No such board has been built.** These are simulations, and the models of the transistors are simple ones fitted to the data sheets.
- **ngspice sees only short stretches**: five clock edges, about 0.06 ms, at four moments of the melody. The whole melody was only run with ideal switches.
- **An unfinished run of ngspice looks like a fault of the circuit.** It sometimes gives up on the first steps and still writes numbers. The benchmark recognises this
  and repeats the run with other settings; `tries` says how often.
- **After power-on the melody can begin at any note**, because the pulse does not reset the program counter. The same holds for the extracted chip.

#### The melody in the mask is "Für Elise"

The first four bits of each code, in the order in which the chip reads them, fit the opening of Beethoven's "Für Elise".

| | Metal mask | Read by the chip |
|---|---|---|
| Notes that fit | **63 of 63** | **63 of 63** |
| Every pitch has a code of its own | yes | yes |
| The codes of E, F, G, A, B, C, D, E, F rise in this order | yes, 3 to 11 | yes, 3 to 11 |

- **This is an independent check of the mask, the bit order and the address order.** The extraction knows nothing of melodies.
  A wrong bit among these 252 would show as a wrong note.
- **The data sheet agrees.** Its list of songs, shown in [Ken Shirriff's article](https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html),
  names the UM66T19 "For Elise". The program contains neither the list nor the melody.
- **The tune was recognised by looking at the codes.** Only then was it compared note by note (`um66t_readout.py: fits_tune`).
- **The other two bits hold the length**: 00 is one sixteenth, 01 three, 10 four.
- **The comparison knows how the select gates work.** That was worked out from the extracted netlist, not from a data
  sheet. That all six outputs agree at all 64 addresses supports it.
- **The mask is shared.** A wrong pixel in it would make both sides wrong in the same way.

#### Measurements behind the two-photo rules

Taken where the regions on both sides are sure. They come from the same two photographs, so they are no
independent test. An outline "shows" at strength 4 or more unless stated otherwise.

| Question | Measured |
|---|---|
| Outlines between sure regions of different kind, away from metal, that show in the clean photo | 99 % of 6,669 |
| Below thin wires, at strength 3: true outlines missed | 1 % of 158 |
| Below thin wires, at strength 3: places without an outline that are recognised as such | 59 % of 953 |
| Between two close wires, at strength 3: true outlines missed | 5 % |
| Contact rings in the scratched photo that the clean one confirms | 541 of 1,439 |
| Seen contacts that lie inside the channel of a gate | 1 of 1,782, a false one |

| No way from one region to the next below a limit in either photo: true outlines wrongly judged open | 0.7 to 0.9 % |
| The same: pieces of one strip recognised as such, narrow gaps and gaps over 10 px | 85 %, 55 % |
| Places with the same metal: agree on gate or crossing | 1,636 of 1,637 |
| Places with the same metal: agree on contact or none, away from contacts plain to see | 1,258 of 1,265 |
| Regions between the same two wires: n or p told by their colours alone | 1,811 of 1,865 |
| Contacts that open to a diffusion and to its body lie on a supply | 454 of 464 |
| Distance between separate pieces of metal | 15 px or more, but for four pairs with a crack between them |
| Strips that end below a thin wire and go on behind it with a faint outline | 1 of 905 |

- **These two photographs were used to develop the two-photo mode.** There is no untouched second pair.
- **Rules that were tried and left out**, because the netlist got worse: ways between regions as a hint for their
  class (it changed 72 regions, among them a strip known for certain), and filling strips below dirt from places
  with the same metal (it cut intact strips in two).

### Rules that fill in what a photograph does not show

Each was tested on places where the answer is certain anyway. These places come from the same two photographs.

| Rule | Right | Wrong |
|---|---|---|
| Places with the same metal around them are read alike: transistors outside the ROM | 489 | 3 |
| The same, for wires that are too narrow to be a gate | 1,754 | 0 |
| P or N of a block from what its metal does: windows exchanged on purpose, both photos | 7 | 0 |
| The contact at a transistor end without one: known contacts hidden, proven by other means than the same ring | 130 | 0 |
| The same, known from a stronger ring in the same photo | 365 | 0 |
| A strip goes on below a supply line: places found on the whole chip, checked by eye | 5 | 0 |

- **Rules made for the tempo circuit**, with the places they fit on the whole chip:

  | Rule | Places |
  |---|---|
  | Two strips that end on both sides of a wire are no crossing (`bridged.py: ends_at_wire`) | 1 of 1,923 crossings |
  | A strip that gets narrower on one side below its own metal goes on (`underpass.py: narrows`) | 1 of 5 |
  | A gate wire that turns back around its own source is tied to the supply (`hooks.py`) | 1 |
  | A thin wire over one strip whose edges show on the metal (`metalgate.py: _edges_on`) | 2 |
  | A sliver behind a crack belongs to the strip (`metalgate.py: _behind_cracks`) | 4 |
  | A long contact at a transistor end without one (`loose.py: slotted`) | 2, strengths 12.8 and 17.5, all others up to 3.2 |
  | The missing contact of one half of a transmission gate (`drivers.py: other_channels`) | 1; at all 328 known ends both halves agree |
  | A drain that was read as field (`drivers.py: swapped_drains`) | 1 |
  | A region that is the odd one out among copies with the same metal (`recurring.py`) | 6, all right by eye |

- **Rules made for tone and rhythm**, with the places they fit on the whole chip or the check they passed:

  | Rule | Places or check |
  |---|---|
  | Strip and field of one type with no line between them are one (`segmentation/metalgate.py: unparted`) | 8 |
  | Two strips with their outlines beside a gate-wide piece of metal make a gate (`extract/metalgate.py`) | 1 |
  | A plate where two strips end holds a long folded channel (`plates.py: folded_loads`) | 4 |
  | A wire that ends with a mark inside one diffusion has a contact (`loose.py: marked_ends`) | 839 of 842 known ends |
  | The same for a short stub at the end of a wire (`loose.py: elbow_ends`) | 374 of 380 |
  | Two arcs across a thin wire are a contact, with a ring in the other photo or strong alone (`connect.py: ARCS_SEEN`, `ARCS_ALONE`) | 61 of 62, 161 of 162 |
  | One contact that nearly no copy of the cell has is none (`connect.py: MANY`, `ODD_ONE`) | not counted; asks for at least 12 copies of which at most 5 % have it |
  | A wire that ends flush with the far edge of a strip and shows no rim has only crossed it (`contacts.py: flush_ends`) | not counted; made for one false contact |

  The other rules close broken strips (`bridged.py: mend`, `between.py`, `eaten.py`, `buried.py`), complete hidden regions from the
  copies of a cell (`consensus.py`), part regions that hold two (`halves.py`) or find diffusion round a contact (`boxes.py`).
  Their places were looked at one by one in both photographs. There are no error rates for them.
- **All of these rules were made on this chip.** That they lead to the right melody shows that they work here, not that they
  will on another one.

- **Two rules have one case each.** The missing half of a driver (`other_half`) was found at 1 of 124 half driven nets, and a
  contact ring that lay on the wire beside was given to the wrong one once. Both were checked by eye. That is
  too little to give a rate.

- **The polarity rule needs two measures.** The number of transistors alone looked reliable on the UM66T (48 of
  51 windows) but prefers the wrong reading on the synthetic dies, where wires over open field pass for gates.
  The number of wire ends in use must agree. The rule then leaves nearly all windows open. In the version it was
  measured with it settled 4 of 6 doubtful blocks; one of them, with two folded gates, had been read the wrong way.
- All results of these rules are marked `rule` or `inferred` in the outputs.

## Other real chips

Measured on 2027-01-01. All are metal-gate CMOS with one metal layer. The photographs are not part of this repository, because
their terms do not allow it or are not known. A gate counts as complete if it has both its pull-up and its pull-down.

**Correction.** Earlier editions of this page counted too many complete gates. Some of them could not be gates at all: transistors
of one type alone led to both supplies, or the output was one of its own inputs. The program now rejects these and reports them as
unresolved (`recon/logic.py`). Counted again by the same rule, the version of 2026-12-29 had 37 complete gates instead of 38 on the
CD4035A with samples, 23 instead of 25 without, 1 instead of 5 on the CD4035BK and 1 instead of 2 on the MC14534. All columns below are
counted that way. "Before" is the version of 2026-12-31 (`98a9ea9`).

**RCA CD4035A, a 4-stage shift register.** The rules for chips with few colours were developed on this photograph, so these
numbers show what the method can do, not how it does on an unknown chip.

| | 103 colour samples by hand | No samples |
|---|---|---|
| Transistors (NMOS / PMOS) | 97 / 120 | 99 / 116 |
| Gates of known type that become the right transistor, of 258 | 238 | 239, and one of the wrong type |
| Complete gates | 37 (37 before) | 36 (36 before) |
| Nets without a driver | 22 (23 before) | 22 (23 before) |

The 258 gates are the bars as wide as a gate for which an earlier run with samples tells the type. So the figure for the run with samples says how many of its own
gates become transistors, not how many are right.

In an earlier version of the run with samples, 179 of 184 transistors counted by eye in the four stages were found, and 7 were false. **The chip
does not run in simulation**: the driver of its clock line, among others, is not found.

**The same program on further photographs, without samples:**

| Chip | Transistors (NMOS / PMOS) | Nets without a driver | Half a driver | Complete gates |
|---|---|---|---|---|
| CD4046, a PLL | 102 / 94 | 20 (20 before) | 29 (27) | 16 (16) |
| CD4035BK, pale photograph | 105 / 124 | 35 (36) | 18 (18) | 19 (18) |
| CD4000 | 15 / 40 | 11 (12) | 0 (0) | 0 |
| CD4011, at 0.6 of its size | 28 / 43 | 7 (8) | 5 (5) | 6 (6) |
| HCF4056 | 110 / 161 | **41 (63)** | 45 (38) | 22 (21) |
| K561IE11 | 22 / 239 | 31 (31) | 43 (43) | 0 |
| MC14534 | 380 / 160 | 174 (174) | 101 (101) | 0 |
| V4001, 1 megapixel | none | | | 0 |
| **CD4516, blind test** | **118 / 154** | **46 (46)** | **58 (58)** | **17 (19)** |

No rule was written from looking at the CD4516, so that line is the honest answer to "does it read a chip it has never seen?": in part. It was run once with
the finished program. **The rules of 2027-01-01 did not help it:** it has 15 more links below wires, but as many nets without a driver as before, and two complete gates less. What took the
HCF4056 from 63 to 41 such nets may therefore fit the chips it was made on better than others. The step before had helped: on 2026-12-31 the wells were found and the gates went from 9 to 19.
Whether the gates are right has not been checked. With 46 nets without a driver the result is not usable yet.

On the HCF4056 the wells were found for the first time on 2026-12-31. All 21 gates of that version were looked at in the photograph: 13 plainly have the shape of an inverter, seven large ones
and the driver with three states cannot be judged by eye. Of the three that are new now, two are plainly inverters and the third is a large driver. The gates of the CD4011 lie in six of eight output drivers that are drawn alike. A CMOS chip has about as many NMOS as PMOS transistors; the
program says so itself where one type is nearly missing (`uneven_types`), here only on the K561IE11.

**A chip with known answers: the CD4046.** Zeptobars shows the same die three times: whole, with the metal etched away, and with the
oxide etched away too. Without metal the contacts show as pits and the gates do not; without oxide p and n silicon have
different colours. That gives answers that do not come from this program: 159 gates, 232 contacts, and the type of 83 % of the silicon.
The bare photographs are used for measuring only. The program sees the whole die alone.

| | 2026-12-28 | 2026-12-29 | 2026-12-30 | 2026-12-31 | Now |
|---|---|---|---|---|---|
| Gates that become a transistor, of 159 | 0 | 144 | 151 | 143 | 144 |
| True contacts that are found, of 232 | | 142 | 186 | 184 | 184 |
| Contacts of the program that are real | | 66 % (328 of 499) | 89 % (586 of 660) | 90 % (618 of 686) | 91 % (640 of 707) |
| Contacts taken for a transistor, of 232 | 0 | 5 | 6 | 10 | 7 |
| Gates in a body of the right type, of 106 where that is known | | | 102 | 103 | 103 |
| Area with the right type, on thin oxide | 12 % | 96.3 % | 95.2 % | 93.9 % | 93.7 % |
| Area with the right type, on thick oxide | 70 % | 93.7 % | 93.5 % | 85.2 % | 85.4 % |
| Complete gates | 0 | 3 | 4 | 16 | 16 |

**The complete gates are right as far as the bare die tells.** 12 of the 16 consist of transistors that all lie on true gates.
In the other four the bare die gives no answer for one transistor each. None lies on a contact.

**The type of the silicon on thick oxide** is still worse than on 2026-12-30. Most of these errors are open surfaces between the pads at the edge of the die, which are read as p.
There are no transistors on them. On thin oxide, where the transistors are, the loss is nearly made good.

What the contacts gained comes from three things that each photograph teaches the program about itself (`extract/rims.py`,
`extract/steps.py`): how the surroundings of an opening look beside the metal, how far the opening of a gate goes on past the strip, and
whether two dark lines right at the ends of a strip tell a contact. 60 of 61 regions that the last two corrected are right by the bare die.

Two changes did the step before. The lightness that parts black lines from faint ones is now learned from every photograph, and p and n are now
read by a small model that every photograph trains on itself (`segmentation/line_model.py`). The model was developed on this chip and on both
CD4035, so on these three the numbers show what it can do, not how it does on an unknown chip.

**Gate or contact on the CD4035BK.** Over thin oxide the metal of a gate is wide and that of a contact narrow, 18 to 20 px against 12 to 15
on this photograph, with hardly anything in between. The program knew this rule, but it failed to find the limit here, because it also
measured wires over thick oxide. In the 66 rows of transistors marked by eye there are 106 bars as wide as a gate:

| | Before the limit was found | The version after | 2026-12-29 | 2026-12-30 |
|---|---|---|---|---|
| PMOS gates found, of 85 | 75 | 81 | 74 | 79 |
| NMOS gates found, of 21 | 0 | 11 | 9 | 12 |
| Transistors with source and drain on one net | 81 | 17 | 15 | 10 |
| Nets without a driver | 88 | 52 | 58 | 60 |
| Complete gates | 0 | | 1 | 8 |

Since then much more of the thin oxide below metal is found, so there are more bars to judge. Counted anew, with the widths of the present version:

| | 2026-12-30 | 2026-12-31, night | 2026-12-31 | Now |
|---|---|---|---|---|
| PMOS gates found, of 66 | 64 | 60 | 64, two of them doubtful | 63 |
| NMOS gates found, of 43 | 29 | 41 | 41 | 42 |
| Transistors with source and drain on one net | 10 | 14 | 5 | 5 |
| Nets without a driver | 60 | 66 | 36 | 35 |
| Complete gates | 8 | 18 | 18 | 19 |

The width decides here what counts as a gate, so the table shows how many of them become transistors of the right type, not whether the width
is right. That was checked by eye on two dozen places. All 34 PMOS rows lie outside the wells (34 before) and 31 of the 32 NMOS rows inside
(29 before). The type is right at 64 of 67 places marked by eye (53 before).

**Nets without a driver.** On the CD4035BK 66 nets worked gates but had nothing to drive them; on 2026-12-31 there were 36 left. Most of the wires in question end in a contact, from which a strip
of silicon leads below other wires. The strip has nearly the colour of its surroundings, but its two outlines show (`extract/under.py`). The search finds 153 such
links on the CD4035BK, 45 on the CD4035A without samples and 28 on the CD4046, all marked `inferred`. 21 links from known contacts on the CD4035BK were looked at one by one
in the photograph and all look right. There is no count of errors for the others. Of the links found at first on the CD4035A and CD4046, six were plainly wrong; each led to one
of the conditions listed in [Architecture](ARCHITECTURE.md), so these three chips cannot tell how often the rule fails elsewhere.

On the HCF4056 the same search left 63 such nets. Many of their contacts lie on the way of a wire and not at its end, or face another contact across one or two wires only, and the source
between a gate and its contact is often a slit of a few pixels. The program now looks for all three (see [Architecture](ARCHITECTURE.md)), and 41 nets are left. There are 147 links below wires there, 41 more than before.
16 of the new ones were looked at in the photograph in a trial shortly before the final version: 14 look right, two are doubtful. 32 transistors are new and 13 are gone. Of 25 new ones that were looked at, two are
false and one is doubtful; of the 13 that are gone, at least seven were false and three were real.

Fewer nets without a driver do not make more gates by themselves: the CD4035BK gained none at first, and the HCF4056 gained one. A gate needs all of its transistors, and most of the open nets still lack another part.

The same work took 13 false transistors off the CD4035BK. Ten of them were looked at: six are contacts at the end of a wire that a gate drives, four are bars of metal that lead nowhere.
Two of these bars had been marked as gates by eye, because they are as wide, and a version in between left them out. The present one reads two such bars at the edge of an
opening as transistors, so these may be false.

**Supplies on the CD4035BK.** Wells beside the pads were read as large p+ strips and joined VDD, ground and a dozen signals. A supply is now known
by what it feeds, and an area that touches both supplies and more wires is no strip: its contacts are dropped and reported
(`extract/connect.py`). This and the rule that a wire with four gates or more is no supply took the complete gates from 3 to 8.

The power line was still missed, because misread places looked like NMOS that it feeds. Some of them had the ground line for a gate. What a supply works as a gate says nothing about
other lines, and leaving it out made the power line plain (4 to 10 complete gates on the same regions).

**Bars that lead nowhere.** Many sources are tied to the body by a short bar of metal that touches nothing else. In the solved UM66T all 363 bars that meet one kind of
diffusion only and lead nowhere are on a supply. That is not a law, though: in the NOR gates of the CD4035A the strip between two transistors in series bears such a bar as well.
So the circuit has to agree. The bar counts as a tie only if the partner on the same gate wire pulls the same output to the other supply, and no transistor would be shorted.
The solved UM66T has 233 bars that meet this condition, all on a supply. It holds for eight bars of the CD4035BK, which took it from 10 to 18 complete gates, and for six of the CD4516.
Such a tie is a conclusion, not something seen, and is marked `inferred`. A first version without the condition was dropped: it gave only 15 gates on the CD4035BK
and would have put the middle of the NOR gates on power.

The rule does not hold everywhere. On the CD4046 the bare die confirms it (balanced accuracy 0.94). On the CD4011 it is the other way round, the contacts are
28 to 30 px wide and the gates 21 to 22. The program does not know that yet.

**Wells from the way the transistors are drawn.** A layout repeats itself: gates lie side by side in rows, a p and an n transistor share a gate wire, and the rows of one type
lie in a well. The program now collects this for every photograph (`segmentation/drawing.py`). It chooses between readings of the colours with it, and where the
colours tell nothing it takes the types from the drawing alone and says so (`types_by_drawing`). That is what opened the HCF4056. On the CD4035BK 144 of 157 gates
of known type become the right transistor (139 before this step), on the CD4035A without samples 239 of 258 (235). On the CD4046 it is 203 of 334 (207).

**Two rules against false joints.** Field between the rows was read as diffusion and joined wires. A region thicker than three wires is field now, unless gates line it on both sides.
And if the p and the n transistor on one gate wire both lead back to that wire, the weakest link in between goes, even before their supplies are known. The CD4011 had lost two
gates to such a loop and has them back.

**What fails differs from chip to chip.** On the CD4000 the grain of the photograph hides much of the thin oxide, and the wells are not found. On the K561IE11 the
colours show the glass on top of the chip more than the silicon: one surface is pink beside a wire and green further away.

**Does machine learning help?** It depends on the question. Both trials are from 2026-12-29.

*Gate or contact: no.* A learner saw pictures of 32 x 32 pixels in grey around places on metal. Balanced accuracy on the CD4046, whose bare die gives
the answers, so 0.50 is guessing:

| Taught on | All places | Places where the width is unclear |
|---|---|---|
| nothing: the rule of the width | 0.94 | 0.85 |
| other chips | 0.73 | |
| the places of this chip that the rule is sure of | 0.92 | 0.76 |
| 20 places of this chip with the right answer | 0.89 | |

So the rule stays. An earlier trial had looked better for the learner, but its answers came from the rule itself.

*p or n silicon: yes.* What a line between two regions means differs from photograph to photograph. It used to be given as numbers counted on the CD4035A.
Now each photograph learns it, together with the types of its regions, with nothing but itself to learn from. Share of the regions with the right type before the wells are searched, on
thin / thick oxide:

| | Fixed numbers | Learned per photograph |
|---|---|---|
| CD4046, against the bare die | 0.83 / 0.69 | 0.93 / 0.88 |
| CD4035A, against samples by hand | 0.96 / 0.90 | 0.98 / 0.92 |
| CD4035BK, against 65 places marked by eye | 0.92 / 0.88 | 0.92 / 0.88 |

No trained weights are stored or carried from one chip to the next. Everything the model says counts as inferred.

## What the built-in checks prove

All checks in `verification_report.html` pass for the UM66T. They show that the written files agree with the
extracted transistors. They do not show that the extraction matches the chip.

The comparison of transistors and logic model used to leave out all nets that hang on what a latch holds at power-on, because
two simulators with different delays start with different values. Both start from the same state now. For the two-photo chip this
leaves out no comparison any more (before 18,415 on 44 nets), and there is still no difference.

- **Transistors against the logic model.** Weak here: under random inputs only 17 of 113 nets changed at all (92 of
  315 with two photographs), because so many nets have no known driver. 5 nets (none with two photographs) were
  left out at times: two drivers fight (one of them may be a signal that the test puts in), the value depends on which
  of two nets is faster, or it is a charge left on a net that nothing drives at that moment.
- **Registers against gates.** Gates that feed each other are written with a register of the system clock in the loop.
  Which side of such a latch wins when both are released at once is therefore a choice of the program.
- **A weak transistor that always conducts** serves as a resistor. The logic model takes for granted that every other chain wins against it,
  if by its size it holds less than 35 % of the pull. That is a rule of the simulators too, so the comparison does not test it.
- **The divider.** With one of the 32 transistors of two stages taken out, it stopped in 10 cases. The others only
  hold a value or back up a second transistor. So a running divider does not prove every transistor.
- **Correction.** Until 2026-12-26 the simulator changed nets in the order of their numbers. On the damaged die the
  divider then ran or stopped depending on that order, and this page blamed a wrong connection in the ninth
  stage. The simulator now takes delays from transistor sizes, and any numbering gives the same result. It
  treats clock nets as fast, so it does not answer whether a clock driver is strong enough.

## Speed

| Step, UM66T | One photograph, s | Two photographs, s |
|---|---|---|
| Load and preprocess | 4 | 21 |
| Repair damaged metal | 1 | 6 |
| Segment diffusion and well | 5 | 108 |
| Find transistors and contacts | 16 | 237 |
| Connect nets | 4 | 117 |
| Recognise logic | 0.3 | 6 |
| **Analysis** | **about 30** | **about 490** |

Measured while other programs were running. Writing all outputs with checks takes one to two minutes more.

## Parameters

- **Weight of equal cells** (`COPY_W`) and **well outlines** (`WELL_LINE`): label scores are flat for 0 to 0.7
  and for -1.5 to -0.5.
- **Narrowest passage that joins a region** (`LINK_PX`): on 24 test dies, 1, 2 and 3 px gave 21, 20 and 18 exact
  netlists. On the UM66T all three give the same label and ROM scores.
- **Contacts at wire ends** (`TIP_FROM`): 0.4 and 0.6 differ in 38 contacts on the UM66T; about 31 of them are real.
