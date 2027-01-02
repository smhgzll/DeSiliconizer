# Architecture

Written for developers who want to change or extend DeSiliconizer.

## Pipeline

`pipeline.run(project)` does all analysis; `output.write_all(result)` writes files and runs the checks.

| Step | Module | Result |
|---|---|---|
| Photographs | `imaging/enhance.py`, `register.py` | Dark photographs brightened, further ones aligned by their metal pattern |
| Features | `imaging/features.py` | Metal mask with contact rings and bond balls, outline strength, distance to metal, Lab colours |
| Repair | `segmentation/repair.py` | Scratched wires bridged where their outline is still visible |
| Regions | `segmentation/tiles.py` | Areas bounded by outlines and metal, and what faces what |
| Classes | `segmentation/metalgate.py`, `fusion.py` | One of four classes per region |
| Proven places | `segmentation/contacts.py`, `outlines.py` | Contacts plain to see, and what kind of outline each one is |
| Sites | `extract/metalgate.py` | Gates, crossings, contacts, supply straps |
| Unusual gates | `extract/plates.py`, `staggered.py` | Gates below wide plates, and gates whose wire covers one strip after the other |
| Equal cells | `extract/repeat.py`, `alike.py`, `recurring.py`, `consensus.py` | Copies of a cell, or places with the same metal, vote on unclear places and regions |
| Broken strips | `extract/cracked.py`, `slanted.py`, `bridged.py`, `faint.py`, `between.py`, `eaten.py`, `buried.py` | Strips that dirt parts or narrows, that shift below a wire, or whose outline is faint |
| Corrected regions | `segmentation/halves.py`, `boxes.py`, `patch.py` | Regions that hold two, and diffusion whose outline was missed round a contact |
| What the netlist asks for | `extract/drivers.py`, `hooks.py` | Missing halves of drivers and pass gates, strips that only pass below a wire, gate wires tied to a supply |
| Strips below wires | `extract/under.py`, `tails.py` | Where a wire goes on below others, told by two outlines, and the contact at the tail of a gate |
| Loose ends | `extract/loose.py` | The contact that was missed at a transistor end that leads nowhere |
| Second look | `extract/polarity.py`, `reconsider.py`, `underpass.py`, `lengthwise.py` | Regions read the other way, and strips followed below metal |
| Nets | `extract/connect.py` | The `Design`: transistors, nets, issues |
| Logic | `recon/` | Gates, latches, flip-flops, blocks, `LogicModel` |
| Files | `backends/` | SPICE, Verilog, GDS, schematic, browser simulation, FPGA project, report |

`segmentation/fusion.py` minimises the energy of a graph whose nodes are regions. Colours give each region a
preference; outlines, alignment and equal cells tie neighbours together. The minimum is found by graph cuts.

## Principles

1. **Never guess silently.** A place that cannot be read becomes an `Issue`. A net without a driver becomes a
   module input with a reason.
2. **Evidence stays attached.** `ir/model.py` gives every item a source, a confidence and a note.
3. **The representation knows no HDL.** Backends only see `Design` and `LogicModel`.
4. **A missing ROM transistor is data.** Copies may only repair a place where traces of removed metal are visible.
5. **No chip-specific knowledge in the package.** What is known about the UM66T lives in `projects/` and
   `benchmarks/`, and is used for calibration and scoring.

## The hard part of this process

With metal gates, wires and gates are the same metal, so a wire over diffusion is either a transistor or just
a crossing. The outline of the diffusion decides: at a crossing it continues as a faint seam on the metal, at a
gate the diffusion stops at the edge. See `extract/metalgate.py`.

Close to metal, the colours of substrate and n+ are nearly equal, and so are those of p-well and p+. A block
can therefore look consistent with all classes swapped. `doubtful_blocks` finds such blocks. `extract/polarity.py`
extracts them both ways and decides only if transistors and used wire ends both clearly favour one reading.

Dirt splits strips into pieces. `_pieces` joins places below one metal if no outline runs between them, and
`_vote_twins` reads a doubtful place like the many others with the same metal around them.

**Two dies of one layout** (`take_metal`): metal comes from one photograph, colours and outlines from the other.
Where only the second die has metal, the first shows what lies below. If that is bare field, the site is a gate
(`bare_between`). Beside the metal both answers count; below it only this one, because the channel of a
scratched-off gate looks like diffusion. Contacts visible on the second die prove diffusion below them.

**What a clean metal photograph adds.** These rules run only if there is a second photograph, because each needs
undamaged metal. Their switches are in `[second_photo.*]` of the technology file, and
[BENCHMARKS.md](BENCHMARKS.md) has the measurements behind the limits.

- *Supply lines* have long contact windows at the edge of a well. The type of the well names the line.
- *Contacts* that show as a ring or a slot in the clean photograph are taken as seen. A ring that only the scratched
  photograph shows is dirt. A ring that fails one test but shows in both counts as a contact.
- *No contact lies inside a channel.* It would short the gate to the diffusion.
- *Metal narrower than `min_gate_metal`* is a wire, never a gate.
- *Outlines below metal* part two strips. Where none is visible, a strip goes on below a thin wire (`UNSEEN`), and
  where one runs from wall to wall, two strips below one gate stay apart (`_wall_to_wall`).
- *Ways through* (`segmentation/metalgate.py: open_way`): an outline leaves no way from one region to the next, a speck
  does. Two pieces of one class with a way between them in both photographs are one strip.
- *Places with the same metal* (`alike.py`) nearly always have the same silicon below. They settle whether a wire is a
  gate or a crossing, whether a crossing has a contact, and whether a gap in a strip is real (`bridged.py`).
- *Rows of strips that end below one gate* are drains, so what lies behind the gate is their common source, also where
  its outline is too faint to be found alone (`faint.py: common_strips`). It is marked as inferred.
- *A driver with one half only* (`faint.py: other_half`): a strip of the net that ends below the gate of the half that
  is there must be the drain of the other half. Its source is looked for behind that gate, at faint outlines.
- *Strips below a supply line* (`bridged.py: below_supply`) go on behind it, also if dirt hides them there, as long as the
  metal on both sides shows both edges of the strip.
- *A half that was read with p and n exchanged* (`drivers.py: turned_halves`): beside the metal of a net with half a driver
  lies a small region read as field, and in line with it the gate of the existing half and a strip of the missing kind.
  If the colours hardly mind the other reading, it is taken, also if the channel is longer than the usual limit.
- *A transistor that is the only one on both its nets* (`drivers.py: lone_passages`), one of which drives gates, is no
  transistor: nothing would ever drive these gates. The strip passes below the wire.
- *Gates that never switch* have two forms. Their wire ends in a contact on the bare body, with no outline round it, not even
  a faint one (`connect.py: _taps`, `bare_round`). Or its only contact is the source of an inverter that the same wire
  drives, which has to be a supply (`drivers.py: tied_options`). The second is marked as inferred.
- *A gate wire that turns back* (`hooks.py`) around the source of its own transistor and ends across it on the bare body is
  tied to the supply of that body. Marked as inferred.
- *Strips that end on both sides of a wire* (`bridged.py: ends_at_wire`) do not cross below it. The metal shows no edges of a
  strip there and an outline runs across. If both edges do show and nothing runs across, a thin wire has one strip below it
  (`metalgate.py: _edges_on`).
- *A strip that gets narrower on one side only* (`underpass.py: narrows`), below the metal of its own contact, is still one strip.
- *A sliver behind a crack* in the outline (`metalgate.py: _behind_cracks`) belongs to the strip beside it.
- *The two halves of a transmission gate* join the same two nets. If one end of one half has no contact, the other half says
  where it belongs (`drivers.py: other_channels`).
- *A drain that was read as field* (`drivers.py: swapped_drains`) is taken for one if the net has half a driver, the gate of the
  existing half passes there, and the colours hardly mind.
- *The odd one out* (`recurring.py`): if a region differs in kind from at least three others with the same metal around them,
  and these agree, it is read like them. The metal is aligned first, as copies are drawn alike but photographed a little apart.
- *A bond pad without a driver* is an input of the chip, also if a transistor that is always on holds it (`recon/logic.py`).
- *A transistor end without any contact* (`loose.py`) serves no purpose. A weak ring on the only wire there is then
  taken for the contact that was missed. Long contacts show as a slot instead of a ring (`slotted`).
- *Colours between the same two wires* (`segmentation/slits.py`) are compared with each other, because metal shifts
  every colour beside it by an amount that depends on the gap.
- *Several contacts outvote one* (`connect.py: _outvoted`) if the one keeps them all out.
- *Equal cells do not replace metal here.* If the clean photograph shows none, there is none.
- *No line, no border* (`segmentation/metalgate.py: unparted`): strip and field of one type side by side with no outline between them in
  either photograph are one. The region that costs less to change follows. `reconsider.py` may then find the gate beside it.
- *Outlines beside a wide piece of metal* say that the strips on both sides are two, so the metal between them is a gate. This matters
  where the first die has lost the metal: its channel looks like diffusion there.
- *Regions follow their neighbours* (`Segmentation.relaxed`) once these were corrected by a later step.
- *Breaks in strips* are closed before transistors are looked for (`bridged.py: mend`), as a strip in pieces has gates that look too narrow.
- *Strips lost in the slit between two wires* (`between.py`), strips that dirt has narrowed (`eaten.py`) and long strips read as field
  together with the ring around them (`buried.py`) are completed if both ends fit.
- *What the copies of a cell agree on* pixel by pixel (`consensus.py`) replaces what dirt hides in one of them, but never a place in plain sight.
- *Two regions read as one* are parted along a faint line that goes on as the edge of a strip behind the wires (`halves.py`).
- *A contact with only field beside it* (`boxes.py`) shows that the outline of a diffusion was missed.
- *Folded loads* (`plates.py: folded_loads`): two strips that end at a square plate tied to a supply are the ends of a long
  narrow channel below it, a transistor that always conducts and serves as a resistor. Its length is estimated from the area of the plate.
- *Wire ends* that show a mark within one diffusion have a contact (`loose.py`); ends flush with the far edge of a strip and without a rim do not
  (`contacts.py: flush_ends`).
- *Starved strips* (`connect.py: _starved`): if three or more transistors have no other feed and their strip ends
  below a metal end, a contact is added there. It is marked `inferred`.

## Chips with few colours, or without samples

On the UM66T the four classes have four colours. On most other chips p and n differ, but field and diffusion do not. Then the
oxide decides (`segmentation/oxide.py`): it is thin only where a gate or a contact was opened, and the edges of these openings
show as black lines, while other outlines are faint. Metal as wide as a gate over thin oxide is a gate, other metal over thin oxide
is a contact, and metal over thick oxide only crosses. How wide a gate is follows from the metal over thin oxide alone
(`channels.widths_over_thin_oxide`): there are two widths, and the plainest gap between them is the limit. The oxide of a gate is judged along its whole length. Field or diffusion follows from the wells (`segmentation/wells.py`), a
minimum cut over what speaks for a well: the ends of gates show the type of the body, wide areas of one type are well or field
(`wide_areas`), narrow strips are diffusion.

Without samples (`segmentation/unaided.py`):

1. Every photograph is brought to one lightness and one spread of colours first. It is not brightened before that, which would cut off what is
   brighter than white. The limit between black and faint lines is read from the photograph. Where the lines agree better with the colours at
   another level, that level is taken, or the middle of the levels around it that do about as well (`oxide.learned_level`).
2. Metal is what is brighter than the largest step of lightness, unless it is green or blue.
3. Metal throws a shadow of its own, so the edge of an opening looks different beside it. How it looks there is chosen among ten ways to judge
   the lines (`metalgate._shadow_of_metal`): five levels for the darkest point and five for the mean of the way from the metal to the region. The
   check is how the metal was drawn. Metal as wide as a gate over a stretch five times that long is drawn for gates only
   (`oxide.drawn_as_gates`), so it has to lie over thin oxide, while widths between those of contacts and gates have to stay rare.
4. What faces such metal without a black line in between is thin oxide as well. This frees strips whose colour was taken for thick oxide. With samples
   given by hand this step and the one before are left out: the colours say more there. The slope at the edge of a deep opening can be as broad as a
   wire, so black lines up to 32 px wide count (`oxide.WIDEST`), and from 4 px of length on.
5. On thin oxide a strip in three parts, two ends of one colour and a middle of another, is body, diffusion, body (`three_parts`).
6. A small model tells p from n silicon (`segmentation/line_model.py`). It learns two things in turns, from this photograph alone: the type of every region, from its
   lines, strips and colour; and what a line means, from the types. A line is described by its darkness and by the colours right beside it.
   A logistic regression gives the odds that both sides are of one type, separately for thick oxide, thin oxide and the steps between them.
7. Where that ends depends on the start. So it starts 72 times and keeps up to ten readings that differ and explain much beyond chance; one type for
   the whole die would agree with everything and explains nothing. Each is kept with n and p exchanged as well, on thin oxide, on thick, and on both.
8. How any CMOS circuit is drawn decides between them (`metalgate._likely_types`). The wells are searched for under every reading, and
   `segmentation/drawing.py` says how well they go with the gates.

   At first it does not look at the colours. Gates side by side in one line are of one type, less surely so where thick oxide parts them. Of
   two gates behind each other on one piece of metal, each in an opening of its own, one is NMOS and one is PMOS, and the wider one is the
   PMOS, because holes are slower than electrons. A cell that was drawn once is used again, moved, turned or mirrored, so gates with the
   same metal all around them are of one type (`drawing.repeated`; 136 of 136 pairs on the three chips with known answers). Plain parallel
   bars do not count, nor does a pattern that an NMOS shares with the PMOS facing it. Each of these is a link between rows of gates, worth
   the logarithm of its odds, and minimum cuts find the types that explain most of them.

   Then the drawing teaches the colours (`drawing.with_colours`): the gates that it is sure of show how source and drain of either type look
   on this photograph, a logistic regression tells the other gates by that, and all types are settled again, three times. How often it is
   right about rows that it was not shown is the weight of the colours. On the HCF4056 and CD4000 that is little or nothing (64 and 49 %).
   With it, the drawing has the right type for 244 of 258 gates on the CD4035A (236 without), 153 of 157 on the CD4035BK (148) and 261 of
   334 on the CD4046 (209). The edge of the die is substrate, so a reading that puts it into a well is as good as impossible
   (`wells.rim_in_wells`).

   On the whole the chosen reading of the colours is better than the drawing. Where the drawing is very sure of a gate, though, it has a say
   in the last search for wells (`metalgate._where_sure`). On the three chips with known answers the two disagreed about three gates of that
   sureness, and the drawing was right about all three; below it the drawing was right about 19 of 44 only. This took the gates that lie in
   the right body from 134 to 137 of 137 on the CD4035BK and from 234 to 235 of 238 on the CD4035A. The drawing speaks for the well alone.
   When it corrected the colours of the regions beside such a gate as well, it turned the body at the ends of gates into source and drain,
   and joined wires that are apart.

   If no reading reaches 60 % of what the drawing can explain, p and n have no colours of their own on this photograph. Then the drawing
   takes their place, provided that it is sure of at least half of the gates. If the best reading reaches less than 30 %, the colours are no
   better than chance, and the drawing is taken in any case (CD4000: 11 %). Its wells go out from the gates to the next line on thick oxide
   (`Drawing.wells`), and the last search for wells keeps them. Thin oxide is source and drain then, but for the body that is seen beside
   the ends of a gate, and small regions of thick oxide between two gates in series are too. A gate that has no source or drain on one side
   then gets the longest region along that side (`channels.bare_sides`, `metalgate._types_by_drawing`). The result says that its types were
   inferred (`types_by_drawing`).
9. On a grainy photograph the region counts more than the single pixel (`region_share`).

The wells get one more kind of evidence then, which needs no colour at all (`segmentation/channels.py`). Beside a straight gate, dark
lines go across at the same place on both sides: a black one where the opening of the oxide ends, a faint one where source and
drain end. So a bar of metal can be read as field, body and channel. Of two rows of channels behind each other, the narrower
one lies in a well and the wider one does not. Rows of about equal width, as on the UM66T, say nothing. With samples this is
left out: the colours are the better evidence there.

The odds of the wells and channels were counted on one chip, the CD4035A. The model starts from odds that fit the CD4035A, CD4035BK and CD4046.

With or without samples, the gates then tell what lies beside them (`channels.beside_gates`). The edges of source and drain cross a gate, so the
regions change at the same places on both sides of it, and what lies between these places is source or drain. On the CD4035A with samples 95 % of the regions
found that way had been read as diffusion already. Such a region becomes diffusion of the type that its well asks for, whatever its colour says.
Without samples there is one more rule: a gate that has source or drain on one side has the other one on the other side, so where none is seen there the
longest region along that side is taken (`channels.bare_sides`). A contact to the body can be as wide as a gate, but has none on either side, so it stays what it is.
Between a gate and the contact beside it there is often only a slit of 2 to 5 px in sight, and the dark edges of both metals take up nearly all of it. Such a slit
becomes a region of its own if a gate lies along one long side and a contact along the other, both over thin oxide (`tiles.slits_between_metal`,
`channels.between_gate_and_contact`). It is always source or drain. This is done after p and n were told apart, for these slivers have no colour to learn from.
Where the drawing tells the types, the region between a contact and a gate is source or drain as well (`channels.next_to_contacts`).
On the CD4035BK this took the gates of known type with the right diffusion on both sides from 124 to 143 of 157, on the CD4035A from 237 to 239 of 258.
The reverse, using these regions to search for wells, made the pale photograph worse and is not done.

Three more things are learned from every photograph about itself, and used only where it shows them clearly:

- **How metal looks beside an opening** (`extract/rims.py`). A small kernel model takes the sure gates and wire ends of the photograph
  as examples of opened oxide and its sure crossings as examples of closed oxide. It gives up windows that look closed and, led along
  every narrow wire, finds contacts that no outline told of. What rests on it alone is marked `inferred`.
- **How far the opening of a gate goes on past the strip** (`extract/steps.py`). Dark lines across the metal show where it climbs the edge of
  an opening. At a gate they lie a fixed distance behind both ends of the strip. So a gate is known even where the metal hides
  the whole opening, a region beside it is source or drain, and what lies beside its tail is field.
- **Whether lines right at both ends of a strip tell a contact.** They count only if the sure contacts of the photograph show them three times as often as
  its sure crossings.

What these correct is read once more, and then a second time for the neighbours. A region more than 3 times as thick as a wire is
no diffusion either, unless gates line it on both sides; then the limit is 5.5. In the solved UM66T 3 % of the sources and drains are thicker than
3 wires. On the CD4035BK the 24 broadest regions were looked at in the photograph: one is a drain, the others are field between the rows, which
joined wires and supplies. Without them it has 18 complete gates instead of 14, but one true transistor less. On the CD4035A, CD4046 and CD4011 nothing changed. Telling the search for thin oxide about broad regions from
the start was tried too and made it worse: 127 of 157 gates on the CD4035BK had the right diffusion on both sides, not 143.

**Strips below other wires** (`extract/under.py`). With one layer of metal a wire crosses another one through the silicon: it ends in a contact, a strip of
diffusion leads below the wires in between, and at its far end lies another contact or a transistor. Under thick oxide such a strip has
nearly the colour of what surrounds it, so the classes of the regions often miss it. Its two outlines do show. The search starts at the end of a wire that
looks like a contact to the model of `rims.py` and follows both lines from gap to gap. It takes the strip only if

- both lines are seen in every gap between the wires, and not hidden for more than 160 px in one go,
- every wire above it lies on thick oxide, for one over thin oxide would be a gate,
- it ends at the opening of a contact that lies within the two lines, or at a region that is exactly as wide,
- there is a wire in between: without one the two ends would have been joined in metal.

If the strip itself does not show, the edges of the narrow well around it will do, provided both are equally far from the contact and no transistor lies in that well.
A wire that works gates and has no contact at all needs a driver, so its best end is tried even if it looks less sure. `extract/tails.py` looks along the metal of such
a wire: where its score falls and rises again, the gate has left the opening of its channel and enters that of a contact. These links are marked `inferred`
and listed as `inferred_crossunder`.

A contact can also lie on the way of a wire, not at its end. Led along the wire, the score then rises from that of thick oxide and falls back to it within the length of a contact
(`under.passing`). And two contacts often face each other across one or two wires only. Each gap is too short then to follow a line from one to the next, but both ends
of the strip are known. So its two outlines have to lie beside both openings, each has to show in at least 35 % of every gap, and the wires in between have to lie on thick oxide
(`under.face_to_face`). A bar to which such a strip leads from another wire is no lone bar that ties a source to the body.

Three rules keep the ends of gates from passing for something else. Thin oxide at the end of a piece of metal counts only if it reaches beyond that end, because the opening of a gate
shows as slivers along both sides of it (`skin.capped`). Where the oxide below a wire is unclear for more than 20 px, one opening ends and another begins
(`channels.NEXT_OPENING`). A piece of metal that lies in one opening all round is a contact or a bar on a source, never a gate alone (`tails.islands`).

When nets are joined, the supplies are found by what they feed (`connect._feeders`): sources of one type on many gate wires, and
then the partner that feeds the other type on the same gate wires. Transistors that a known supply seems to work as a gate are misread
places and do not count, so the search goes on until it finds no more lines. An area that touches both supplies and more wires is no strip but a well
read as one, and none of its contacts counts. A wire with four gates or more is cut from a supply at its weakest link. If several
such wires hang on one supply, they are cut from it together where the least evidence is lost, for often a single wrong contact joins them all.
A transistor with one side joined to its own gate has no use in logic; on the solved UM66T there are 3 of 1701. If only links that were concluded
join the two, those links go, and what was seen stays (`connect._untangled`). One wrong link often joins the outputs of many transistors to their gates, so
the link that parts the most of them goes first.

If the p and the n transistor on one gate wire both lead back to that wire, it is an inverter whose output is its input, and then the weakest link gives way even if it
was seen (`connect._own_loops`). This does not ask for the supplies, because many drivers get them from short bars of metal that are tied only at the end.

Once the nets are settled, bars of metal that lead nowhere are looked at (`connect._lone_bars`). A bar that meets diffusion of one kind only, works no gate and
goes to no other metal ties a source to the body. In a stack of transistors the strip between two gates may bear one too, so the partner on the
same gate wire has to pull the same output to the other supply. These ties are marked `inferred`. All these rules work only on chips read by their oxide, so the UM66T is not touched by them.

A result that cannot be right is marked as such (`pipeline.signs_of_misreading`): one type of transistor nearly missing, or
hardly any metal over an opening of the oxide.

## Logic that is not plain CMOS

Old chips use circuits in which two paths fight for a moment and the better one wins, for example ripple counters
with a reset. `recon/switch.py: by_strength` accepts this if one path passes its level well (n-channel for low,
p-channel for high) and the other does not. Both simulators use the same rule.

A net can also be held by a transistor that always conducts, but is so long that every other chain wins against it.
`recon/switch.py: _ratioed` accepts this if the load holds at most 35 % of the pull against the weakest chain. The net then
has a value in every case: that of the chain, or that of the load if none conducts. `Drive.load` names the transistor.

Gates that feed each other form a latch. `LogicModel.feedback` picks a few gates that open all such loops, and the
Verilog backend puts a register of the system clock behind them. Without it a simulation never ends once both
sides of a latch are released together. `compare` treats that race as open, since the logic does not decide it.

## Extending

**Another process.** Add a file to `technologies/` that names an extractor, write the extractor so that it
returns a `Design`, and select it in `pipeline.run`. Everything after `Design` can be reused.

**Another output format.** Add a module to `backends/` and register it as described in `backends/__init__.py`.

**The schematic.** `recon/elements.py` turns the logic model into symbols: every transistor belongs to exactly one, or to a list of those not drawn.
`backends/symbols.py` has their shapes on a grid of 1.27 mm, `backends/sheets.py` places them: columns from left to right, short forward connections as
wires, everything else as labels. The result is plain geometry. `backends/drawing.py` makes SVG from it, `backends/kicad.py` a KiCad project, and
`sheets.js` carries it to the page. `tests/test_schematic.py` checks the drawn wires against the nets, the symbols against the switch-level simulator, and
KiCad's netlist against ours. What is written by hand about a chip is in `blocks.json` of its project and nowhere in the code.

**The circuit board.** `board/discrete.py` turns the transistors of a `Design` into parts, by the rules in its table and by what the chip does: `board.habits`
runs it for five seconds and notes how long every wire has to keep a level without a driver. `support.py` adds clock, pulse and supply, `layout.py`
gives every block of `blocks.json` a rectangle that keeps its place on the die, and `layout.cpp` places the parts in it (simulated annealing)
and draws the tracks (negotiated congestion on a grid of 0.35 mm). `footprints.py` has our own footprints, `pcb.py` writes the KiCad file. `as_design` goes the other way: it makes
a `Design` from the parts, so that the switch-level simulator can run the board, and `spice.py` writes it for ngspice. `tests/test_board.py`
compares KiCad's netlist of the drawn copper with the parts. Every part keeps the number of its transistor; what has none begins its note with `added:`.
`page.py` writes the finished board for the browser page (`board.js`) with a mark of the reading it was drawn from; the page is rewritten without it if the mark no longer fits.

**The browser page.** `views.js` switches between blocks, schematic, layout and board, `blocks.js` and `schematic.js` draw the first two, `viewer.js` the layout.
`boardview.js` draws the board with WebGL 2 and no library, so that the page still opens from the disk without a network: tracks are rounded bars and parts are boxes,
each drawn as many copies of one shape, and the levels are a small texture with one pixel per net. `boardLevels` in it finds the level of wires that only the board has;
`tests/test_board.py` compares it with the board simulated part by part.
`backends/chipsim.py` writes the data, `backends/chipsim_viewer/` is the page. `sim.js` repeats
`verify/emulate.py` in JavaScript, and `tests/test_chipsim.py` runs both on the same circuits. Change them together.

**The standard drawing.** `backends/layout.py` finds the grid of the die from the edges of its thin wires, cuts the metal and the
diffusion into rectangles (`backends/strips.py`), and rounds them to the grid. Pieces in line get common edges. `layout.js` holds the parts.

**The editor.** `circuit.js` keeps the parts and the links between those that touch. Nets are found anew from the links after every edit.
What the analysis joined without contact in the drawing is linked to a hub of its net, so that the circuit without edits is exactly the
extracted one. An edit is a small plain object; undo, saving and loading replay the list. `editor.js` has the tools, `shapes.js` the outlines.

**A ROM that can be written.** `program.json` in a project says where the places of a ROM lie and what they mean. It is given by hand and
measured by `benchmarks/um66t_program.py`, not found by the extraction. `backends/program.py` draws every place alike and refuses to go on
if other metal is in the way. `melody.js` turns notes into bits, `roll.js` is the note editor.

**The fast simulator.** `verify/fastsim.cpp` repeats `verify/emulate.py: SwitchSim` in C++ for runs over millions of clock edges.
`verify/fast.py` compiles it on first use into `~/.cache/desiliconizer` and falls back to Python. `tests/test_fastsim.py`
compares both. So there are three copies of the same rules, with `sim.js`; change them together.
`sim.js` is the fastest of them: it splits the circuit into parts that share no channel, works out once what a part does in a state, and
then follows links from state to state. The page needs that to play live: `player.js` runs it in a worker, 1/30 s at a time, and the page
shows the state that belongs to the sound just heard. The browser tests in `tests/test_chipsim.py` compare both with Python. `verify/sound.py` turns the output into a WAV file.

**Another FPGA board.** Board data is at the top of `backends/gowin.py`.

## Tests

```sh
pytest -n 4
```

`synthdie/` draws dies with a known netlist, `verify/lvs.py` compares netlists, and `verify/emulate.py` runs bare
transistors against the logic model. The simulator (`SwitchSim`) takes delays from the drawn transistor sizes, so
that no result depends on how the nets are numbered. Tests that need an external program are skipped if it is missing.
