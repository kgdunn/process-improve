- **The blocks of a replicated two-level factorial are whole replicates where they can be.**
  `generate_design(..., n_replicates=4, n_blocks=4)` for a 2^3 split every replicate by the same words, so AB, AC
  and BC were all lost to the blocks; each replicate is now a block and nothing is confounded. As many blocks as
  replicates works for any number of them (three were refused), and two replicates in four blocks lose ABC alone.
  The same holds for a fraction, the cube of a central composite design (`n_replicates=3` allows `n_blocks=4`) and
  `augment_design(..., "add_blocks")`. A replicated design in blocks therefore has another run sheet than before;
  `block_generators` still gives the words of your choice.
- **A two-level factorial with a categorical factor is blocked by confounding with its center runs too.** Three
  numeric factors and one categorical one in two blocks, with the default three center runs, lost 84% of a
  three-factor interaction that depended on the seed, and `confounded_with` was empty; the four-factor interaction
  now goes to the blocks and is named. So does a regular fraction of 16 factors or more, whose blocks were
  correlated with 80 of its 120 two-factor interactions. The blocks of an exchange are kept, as before, where they
  lose no more of the main effects and less of the two-factor interactions than the interactions' blocks do: two
  factors, one categorical, with four center runs in two blocks lose nothing. Where the two differ the other way,
  the main effects decide: four such factors in eight blocks now keep every main effect clear and lose the six
  two-factor interactions, where an exchange lost up to 45% of a main effect and less of each interaction.
- **The blocks of a fraction confound the fewest two-factor interactions.** The choice counted alias classes, so
  one that holds five interactions weighed as much as one that holds two: ten factors in 32 runs and two blocks lost
  five interactions and now lose two. Eleven other fractions change, of 8 to 14 factors: 10 factors in 16 runs and 2
  blocks (five to four), 13 factors in 64 runs and 8 blocks (eleven to seven).
