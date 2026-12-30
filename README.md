# Dynamic-Theory-Conformal-Gravity

Code for:

> Steele, D. *Einstein gravity and conformal gravity on one mass axis: a recovery from Dynamic Theory.* Preprints.org, 2026, doi:[10.20944/preprints202612.3033.v1](https://doi.org/10.20944/preprints202612.3033.v1).

**Web pages** (`webpages/`, served at
<https://dsteele3141.github.io/Dynamic-Theory-Conformal-Gravity/webpages/>): the paper and the Supplementary Materials as web
pages, with links to the code; a code map; and an Explainer that ties each step of the paper to the
Supplementary Materials and the code, at three reading levels. Generated; text CC BY 4.0.

Twenty Python scripts (172 checks) and two Lean files verify the derivations in the Supplementary Materials. The code index there gives the tag, such as [E1], that links each step to its script.

| Tag | File in `02_code` | Checks | Subject |
|---|---|---|---|
| A1 | `check20_where_matter_sits.py` | 3 | Where matter sits on the axis |
| E1 | `check5_edge_gravity_two_sides.py` | 14 | Exact propagators on the two sides of the edge |
| E2 | `check6_edge_with_weight_and_matter.py` | 18 | Einstein's equations at the edge, with matter |
| E3 | `check7_edge_observables.py` | 8 | Potentials and the laboratory limit |
| T1 | `check8_which_side.py` | 13 | Energy conditions, the three cases, leakage of the electron |
| T2 | `check9_second_law.py`, `lean/EdgeSecondLaw.lean` | 11 | The second law applied to ripples of the metric |
| F1 | `check10_far_boundary_general_metric.py` | 5 | Mannheim's field equation at the far boundary |
| F2 | `check17_bach_every_metric.py`, `lean/BachLogTerm.lean` | 4 | The same identity, exactly, for every metric |
| F3 | `check11_edge_as_mannheim_scalar.py` | 9 | Mannheim's scalar field as a position |
| F4 | `check12_stars_outward.py` | 9 | Stars and light bending on the outward side |
| F5 | `check27_sources_and_signs.py` | 10 | Field equation with matter; stars and signs |
| F6 | `check28_long_axis.py` | 11 | The limit of a long axis |
| F7 | `check29_frame_and_range.py` | 9 | The choice of frame; light with all massive states |
| B1 | `check13_both_on_one_axis.py` | 13 | Both theories on one axis |
| P1 | `check14_why_walls.py` | 10 | The edge and the wall as rises of the pressure |
| P2 | `check15_field_carrying_pressure.py` | 6 | The field that carries the pressure; scalar ripples |
| P3 | `check16_thick_wall_numbers.py` | 2 | Numbers for thick walls |
| P4 | `check18_vector_modes_and_wall_matter.py` | 3 | Vector ripples; matter anywhere on the axis |
| P5 | `check19_davidson_mannheim_edge.py` | 3 | Davidson and Mannheim's smooth wall |
| D1 | `check21_galaxies_and_acceleration.py` | 11 | Dark matter and dark energy |

`fig_mass_axis.py` draws Figure 1. The recorded output of every run is in `03_results`.

## Running

```
python 02_code/run_all.py [output folder]      # all scripts, four at a time; about a minute
python 02_code/check5_edge_gravity_two_sides.py   # one script
python 02_code/fig_mass_axis.py 03_results/figures
```

`run_all.py` compares the number of passed checks in each script with the table above. It should report 172 checks and no script that disagrees. Tested with the Python that comes with SageMath: Python 3.13.18, SymPy 1.14.0, SciPy 1.18.1, mpmath 1.4.1, NumPy 2.5.5. The figure also needs matplotlib.

The Lean files need Lean 4 and Mathlib, both v4.34.1. From a project that has this Mathlib:

```
lake env lean <path>/02_code/lean/EdgeSecondLaw.lean
lake env lean <path>/02_code/lean/BachLogTerm.lean
```

## Credit

**Douglas Steele** conceived the work, directed the programs and interpreted the results. The code was written under the author's direction by **Claude Code** (Anthropic).

## Licence

MIT
