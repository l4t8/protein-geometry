# Protein secondary structure from curvature and torsion

**Is differential geometry able to distinguish between α-helices and β-strands?** Making use of the fundamental theorem of curves and other mathematical tools, we show that with a smooth quintic spline that interpolates the 3D positions of the Cα atoms, one can predict the secondary structure of a protein. This process is achieved by obtaining the expressions for the torsion and the curvature, and it does not involve any dihedral angles or hydrogen bonds.

![Curvature and torsion of ubiquitin, with the PDB secondary structure and the one recovered from κ and τ](figures/ubiquitin_curvature_torsion.png)

## Results

Based on a training set of three proteins (myoglobin 1MBN, ubiquitin 1UBQ, GFP 1EMA), we selected thresholds for each of our algorithms. Each residue is then scored against the `HELIX`/`SHEET` records of 17 proteins that were never used to choose anything. Only α-helices (class 1 `HELIX` records), out of all the helices, are used in this analysis.

| structure | set | residues | recall | precision | MCC |
|---|---|---:|:---:|:---:|:---:|
| α-helix  | training (3 proteins)    | 138 | 0.91 | 0.93 | 0.89 |
| α-helix  | validation (17 proteins) | 675 | 0.88 | 0.93 | 0.86 |
| β-strand | training (3 proteins)    | 140 | 0.90 | 0.82 | 0.80 |
| β-strand | validation (17 proteins) | 597 | 0.80 | 0.81 | 0.72 |

Three-state assignment (H / E / –): **Q₃ = 0.86** on training (457 residues) and **Q₃ = 0.83** on validation (2012 residues). Helix and strand are almost never confused with each other (3 of 1272 residues in validation); most errors are at the ends of helices and strands, by one or two residues.

## The idea

By the fundamental theorem of curves, κ and τ determine a curve up to a rigid motion (where κ > 0), so in principle they hold all the shape information of the Cα chain.

- **The curve.** The Cα are interpolated by a quintic spline, parametrized by cumulative chord length. Degree 5 makes the curve C⁴, so τ = det(γ′, γ″, γ‴) / |γ′ × γ″|² is continuous; with a cubic spline, γ‴ and therefore τ would jump at every Cα.
- **α-helix.** On a window of four Cα–Cα bonds, the ratio τ/κ must be almost constant (Lancret: a generalized helix), and so must the Darboux vector ω = τ**t** + κ**b** (a circular helix). The mean of τ/κ and the total rotation of the Frenet frame must take α values (≈ 0.37 and ≈ 7 rad).
- **β-strand.** An extended chain is a flat zigzag, so κ almost vanishes between consecutive Cα and τ spikes there. Spikes alone also catch extended loops, so a residue is called β only if it has an equally extended partner within 5.5 Å and the contact continues one residue further along both chains (a two-rung **ladder**, the geometric trace of a β-sheet).

Sign convention: **b**′ = −τ**n**, so a right-handed helix such as the α-helix has τ > 0.

## Notebooks

Read them in this order:

| notebook | content |
|---|---|
| [`Curve construction`](notebooks/Curve%20construction.ipynb) | the spline, why degree 5, how its coefficients are fixed, κ and τ in terms of them |
| [`Alpha helix criterion`](notebooks/Alpha%20helix%20criterion.ipynb) | theory, numerical integration, checks on an ideal helix, threshold search, validation, ablation, error analysis |
| [`Beta strand criterion`](notebooks/Beta%20strand%20criterion.ipynb) | torsion spikes, partners, ladders, contact maps, validation |

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # also installs the package in editable mode
.venv/bin/pytest
.venv/bin/jupyter lab notebooks/
```

Python ≥ 3.10. Versions are pinned in `requirements.txt`.

## Repository layout

```
src/proteina/   io.py: reads Cα and the PDB secondary-structure records
                curva.py: the interpolating (and smoothing) quintic spline, with exact κ and τ
notebooks/      the three notebooks above
data/pdb/       the 20 PDB files used (RCSB)
figures/        figures used in this README
scripts/        environment check; export of κ, τ and ω scenes to Avogadro
tests/          pytest
```

Identifiers in the code are in Spanish (`curva` = curve, `torsion` = torsion, `helice` = helix); the documentation is in English.

## Data

- **Training:** 1MBN (myoglobin, almost all α), 1UBQ (ubiquitin, α/β), 1EMA (GFP, β-barrel).
- **Validation:** 4HHB, 2LZM, 1AKE, 1TIM, 3CHY, 1CRN, 1HEL, 7RSA, 1BPI, 2CI2, 1PGA, 1MOL, 1RBP, 1TEN, 1REI, 2RHE, 3EBX. These cover mostly-α, α/β with parallel sheets, small α+β and mostly-β proteins. All are X-ray structures without chain breaks; three other candidates (2PTC, 1LYZ, 5PTI) were discarded before any evaluation.
- First model, first chain and first alternate conformation of each file. Water and ligands are dropped; modified residues declared in `MODRES` are kept. In 1EMA the chromophore CRO (Thr65–Tyr66–Gly67 fused) contributes three points, and Met88–Pro89 is a *cis* peptide bond (Cα–Cα ≈ 2.97 Å instead of 3.8 Å).

## Limitations

- The reference is the `HELIX`/`SHEET` records of each PDB file, not DSSP. The two disagree mostly at the ends of helices and strands, which is where most errors are.
- Only the first chain is used, so sheets formed between two chains are invisible.
- Only α-helices are looked for; 3₁₀ and π helices count as "not helix". α-helices of four residues or fewer cannot be found with a window of four bonds.
- The β thresholds (τ_min, d_max) were set by eye on three proteins.
- The first and last two or three bonds are less reliable, because of the spline's boundary conditions.

## Next steps

- Compare with DSSP as a second reference.
- Choose the β thresholds by cross-validation on a larger set.
- Add a 3₁₀ filter.
- Repeat with the smoothing spline (`suavizar_proteina`), which removes part of the coordinate noise.
- Beyond secondary structure: the molecular surface (Gauss–Bonnet), knots, and the ribbon identity Lk = Tw + Wr.

## References

- T. Shifrin, *Differential Geometry: A First Course in Curves and Surfaces*.
- J. M. Rodríguez Sanjurjo and J. M. Ruiz, *Introducción a la Geometría Diferencial I: Curvas*.
- K. Crane, *Discrete Differential Geometry: An Applied Introduction*.
- W. Kabsch and C. Sander (1983), *Dictionary of protein secondary structure*, Biopolymers 22, 2577–2637.
- B. W. Matthews (1975), *Comparison of the predicted and observed secondary structure of T4 phage lysozyme*, Biochim. Biophys. Acta 405, 442–451 (the MCC).

Developed with AI-assisted coding (Claude). All the mathematical techniques and theorems are the result of human ingenuity and were mostly derived from the ideas the author had during various differential geometry lectures.

## License

MIT
