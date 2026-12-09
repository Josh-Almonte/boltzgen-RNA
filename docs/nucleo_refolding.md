# Nucleo RNA–Peptide Refolding Backend

BoltzGen supports [Nucleo](https://github.com/bytedance/nucleo) as an alternative
complex refolding backend (`--folding_backend nucleo`) alongside stock Boltz-2
(`--folding_backend boltz2`) for linear canonical RNA–peptide (and RNA–protein)
design and evaluation workflows.

## Architecture Overview

When `--folding_backend nucleo` is selected, BoltzGen keeps the upstream design
and inverse-folding stages unchanged and swaps only the complex refolding step
(`folding`), feeding standard refolded mmCIFs and confidence archives into
`analysis` and `filtering`:

```text
saved inverse-folded designs (intermediate_designs_inverse_folded/)
   │
   ├── --folding_backend boltz2  ──► Boltz-2 Predict (folding)
   │                                  └─► refold_cif/*.cif + fold_out_npz/*.npz
   │                                  └─► analysis (refolded site metrics + Boltz-2 conf)
   │                                  └─► filtering (final_ranked_designs/)
   │
   └── --folding_backend nucleo  ──► NucleoFold subprocess (.venv-nucleo)
                                      └─► refold_cif/*.cif + fold_out_npz/*.npz
                                          + fold_out_npz/nucleo_run_manifest.json
                                      └─► analysis (refolded site metrics + nucleo_* conf)
                                      └─► filtering (final_ranked_designs/)
```

Key architectural properties:

- **Non-destructive paired evaluation (`--input_designs`):** Passing
  `--input_designs <saved_dir>` copies only the saved candidate structures
  (`*.cif` / `*.pdb`), metadata (`*.npz`), and optional `molecules_out_dir/`
  into the new `--output` directory without mutating the source directory, then
  starts directly at `folding`. This lets stock Boltz-2 and Nucleo refold the
  exact same inverse-folded designs into separate output directories.
- **Isolated Nucleo runtime:** `NucleoFold` executes Nucleo's
  `runner/predict_rna.py` in a single batched subprocess using an isolated
  Python/CUDA interpreter (`--nucleo_python` or `$BOLTZGEN_NUCLEO_PYTHON`), so
  Nucleo's PyTorch/CUDA stack does not conflict with BoltzGen's environment.
- **ESMFold2 handling:** `--folding_backend nucleo` automatically enables
  `--skip_esmfold2` so RNA–peptide ranking relies on Nucleo's native confidence
  outputs and shared refolded site-aware geometry rather than ESMFold2.
- **Strict chemistry validation:** The sequence-only RNA–peptide adapter
  explicitly rejects modified residues, cyclic peptides, covalent crosslinks /
  disulfides, and nonpolymer ligands with `UnsupportedChemistryError` rather
  than silently dropping unsupported atoms.

## Copy-Paste CLI Commands

### 1. Environment Variables (Optional Convenience)

```bash
export BOLTZGEN_NUCLEO_PYTHON=/home/joshalmonte/projects/bg_nucleo/.venv-nucleo/bin/python
export BOLTZGEN_NUCLEO_REPO=/home/joshalmonte/projects/bg_nucleo/nucleo
export BOLTZGEN_NUCLEO_CHECKPOINT_DIR=/home/joshalmonte/projects/bg_nucleo/nucleo/checkpoints
```

All three can also be passed explicitly via `--nucleo_python`, `--nucleo_repo`,
and `--nucleo_checkpoint_dir`.

### 2. Generate Saved Designs Once (Design + Inverse Folding)

```bash
boltzgen run /home/joshalmonte/projects/bg_nucleo/benchmark_data/design_specs/1etf_rre_peptide_design.yaml \
  --output runs/1etf_base \
  --protocol peptide-anything \
  --num_designs 20 \
  --steps design inverse_folding
```

This creates `runs/1etf_base/intermediate_designs_inverse_folded/` containing
`<id>.cif` and `<id>.npz` candidates ready for paired refolding.

### 3. Paired Refolding From Saved Designs: Stock Boltz-2 vs Nucleo

Run stock Boltz-2 (`--skip_esmfold2` keeps both runs focused on complex refolding
and site-aware scoring; omit it if you also want ESMFold2 scoring on stock):

```bash
boltzgen run \
  --input_designs runs/1etf_base/intermediate_designs_inverse_folded \
  --output runs/1etf_stock_boltz2 \
  --protocol peptide-anything \
  --folding_backend boltz2 \
  --skip_esmfold2 \
  --budget 10 \
  --site_residues "A:4-10,21-30" \
  --site_contact_cutoff 5.0
```

Run Nucleo on the exact same saved designs into a separate output directory:

```bash
boltzgen run \
  --input_designs runs/1etf_base/intermediate_designs_inverse_folded \
  --output runs/1etf_nucleo \
  --protocol peptide-anything \
  --folding_backend nucleo \
  --nucleo_model_name nucleo_post_casp \
  --nucleo_seed 101 \
  --nucleo_num_samples 1 \
  --nucleo_use_msa false \
  --budget 10 \
  --site_residues "A:4-10,21-30" \
  --site_contact_cutoff 5.0
```

To supply an optional pre-computed RNA MSA to Nucleo, add:

```bash
  --nucleo_use_msa true \
  --nucleo_rna_msa A=/abs/path/to/rna_chain_A.a3m
```

### 4. Motivating Target: *Tetrahymena* Group I Ribozyme Guanosine-Binding Pocket

A ready-to-run design spec targeting the apo *Tetrahymena* ribozyme guanosine-binding
pocket (PDB `7EZ0`, `label_asym_id` `A` / `auth_asym_id` `N`, residues `U107`,
`A261–A265` including `G264`, `A306`, `U310–G312`) is included at:

```bash
boltzgen run /home/joshalmonte/projects/bg_nucleo/benchmark_data/design_specs/7ez0_tetrahymena_g_pocket_design.yaml \
  --output runs/7ez0_base \
  --protocol peptide-anything \
  --num_designs 50 \
  --steps design inverse_folding
```

Then run stock Boltz-2 and Nucleo from `runs/7ez0_base/intermediate_designs_inverse_folded`
using `--site_residues "A:86,240-244,285,289-291"`.

### 5. Independent Verification and Paired Comparison

Verify that final ranked CIFs contain refolded poses (not `before_refolding`)
and that recomputed site metrics match the ranked CSV within `1e-4`:

```bash
python scripts/eval_rna_peptide_backends.py verify-ranked-cif \
  --run_dir runs/1etf_nucleo \
  --site_residues "A:4-10,21-30"
```

Compare stock Boltz-2 vs Nucleo outputs (writes `paired_comparison.csv`,
`comparison_summary.json`, and `comparison_summary.md`):

```bash
python scripts/eval_rna_peptide_backends.py compare-backends \
  --stock_dir runs/1etf_stock_boltz2 \
  --nucleo_dir runs/1etf_nucleo \
  --out_dir runs/1etf_comparison \
  --site_residues "A:4-10,21-30" \
  --top_k 10
```

For experimental recovery on the curated post-cutoff benchmark panel
(`9RVP`, `9M86`, `9D9O`, `9I0V`, all released after both Boltz-2's `2023-06-01`
and Nucleo `nucleo_post_casp`'s `2025-06-30` training cutoffs):

```bash
python scripts/eval_rna_peptide_backends.py prepare-experimental \
  --manifest /home/joshalmonte/projects/bg_nucleo/benchmark_data/panel_manifest.json \
  --categories post_cutoff_experimental \
  --out_dir runs/post_cutoff_panel

# Refold runs/post_cutoff_panel/saved_candidates with --folding_backend boltz2
# and --folding_backend nucleo, then evaluate against groundtruth/:
python scripts/eval_rna_peptide_backends.py compare-backends \
  --stock_dir runs/post_cutoff_stock \
  --nucleo_dir runs/post_cutoff_nucleo \
  --groundtruth_dir runs/post_cutoff_panel/groundtruth \
  --out_dir runs/post_cutoff_comparison
```

If wet-lab experimental outcomes are available, pass `--labels_csv` with
explicit `id`, `label` (`0`/`1`), and `label_type` (`binding` or
`site_specific`) so general binding and site-specific evidence are never
conflated:

```bash
python scripts/eval_rna_peptide_backends.py compare-backends \
  --stock_dir runs/campaign_stock \
  --nucleo_dir runs/campaign_nucleo \
  --labels_csv assay_labels.csv \
  --top_k 20 \
  --out_dir runs/campaign_labeled_comparison
```

## Output Files to Inspect

Inside a completed `--output <run_dir>` directory (assuming standard inverse-folded
inputs staged under `intermediate_designs_inverse_folded/`):

| Path | Description |
| --- | --- |
| `intermediate_designs_inverse_folded/refold_cif/<id>.cif` | Best refolded complex structure per design produced by the active backend (`boltz2` or `nucleo`). |
| `intermediate_designs_inverse_folded/fold_out_npz/<id>.npz` | Per-design confidence and structural metadata archive emitted by folding. |
| `intermediate_designs_inverse_folded/fold_out_npz/nucleo_run_manifest.json` | Nucleo provenance and status manifest: checkpoint path + SHA-256, model name, seed, `num_samples`, MSA/template flags, per-design runtime, succeeded/skipped/failed design IDs, and documented backend differences. |
| `intermediate_designs_inverse_folded/aggregate_metrics_analyze.csv` | Per-design analysis table containing physical metrics, backend-native confidence columns, and refolded site-aware metrics (`refolded_site_*`). |
| `final_ranked_designs/all_designs_metrics.csv` | Ranked and filtered table across all designs, including `final_rank`, `quality_score`, backend confidence metrics, and refolded site metrics. |
| `final_ranked_designs/final_<budget>_designs/rank*_<id>.cif` | Final selected **refolded** complex structures (copied from `refold_cif/`). |
| `final_ranked_designs/final_<budget>_designs/before_refolding/rank*_<id>.cif` | Corresponding **pre-refolding** generated structures for direct structural comparison against the ranked refolds. |

## Unavoidable Backend Differences

Stock Boltz-2 and Nucleo are distinct structure prediction architectures. The
integration keeps candidate sequences, target RNA coordinates, and downstream
site-aware structural scoring identical, while documenting these unavoidable
differences (also recorded inside `nucleo_run_manifest.json`):

1. **Target template representation:**
   - Stock Boltz-2 conditions on fixed target chains (`~chain_design_mask`) via
     Boltz-2 token frame template tensors.
   - Nucleo (`use_target_template=true`) conditions via an RNA-only `template_cif`
     containing RNA `C1'` coordinates, **zero** designed peptide atoms, and no
     contact/secondary-structure/atom-template restraints.
2. **MSA parity:**
   - BoltzGen's default single-sequence refolding runs without MSAs.
   - Nucleo defaults to `--nucleo_use_msa false` (single-sequence mode) to match
     this setting; optional target RNA MSAs can be provided per chain with
     `--nucleo_use_msa true --nucleo_rna_msa CHAIN=/path/to/rna.a3m`, while
     de novo designed peptides remain single-sequence (`allow_missing_protein_msa=true`).
3. **Confidence scales:**
   - Boltz-2 outputs `design_to_target_iptm`, `design_iptm`, `design_ptm`,
     `min_design_to_target_pae`, and `design_ipsae_min`.
   - Nucleo outputs native `nucleo_plddt`, `nucleo_ptm`, `nucleo_ptm_rna`,
     `nucleo_iptm`, `nucleo_gpde`, `nucleo_ranking_score`, `nucleo_has_clash`,
     and chain-derived `nucleo_design_plddt`, `nucleo_rna_plddt`,
     `nucleo_design_ptm`, `nucleo_target_ptm`, `nucleo_design_to_target_iptm`,
     and `nucleo_design_to_target_gpde`.
   - Do **not** compare raw confidence numbers across backends as if they were
     calibrated on the same scale; use shared coordinate-derived structural
     metrics (`refolded_site_*` and experimental recovery RMSD/contact F1) or
     wet-lab enrichment for cross-backend comparison.
4. **Runtime isolation and chemistry scope:**
   - Nucleo executes in `.venv-nucleo` via `runner/predict_rna.py` and strictly
     rejects non-canonical modifications, cyclized peptides, covalent peptide
     bonds/disulfides, and nonpolymer ligands.

## Refolded Site-Aware Metric Definitions

Computed identically for both stock Boltz-2 and Nucleo in
`boltzgen.task.analyze.site_scoring` directly on the **refolded** complex
(unlike BoltzGen's legacy `bindsite_under_*rmsd` metrics, which evaluate the
pre-refolding design pose):

- **Heavy-atom contact cutoff:** A refolded RNA nucleotide and the refolded
  designed peptide are in contact iff their minimum resolved heavy-atom
  Euclidean distance (excluding `H`/`D` and placeholder atoms) is
  `<= contact_cutoff` (default `5.0 Å`).
- **`refolded_site_rna_contact_fraction` (site recall):**
  `refolded_site_contact_count / refolded_site_specified_count`. Unresolved
  specified site nucleotides remain in the denominator so missing residues never
  inflate recall. `NaN` when no site is specified.
- **`refolded_site_contact_precision`:**
  `refolded_site_contact_count / refolded_rna_contact_count` (fraction of all
  refolded RNA–peptide residue contacts that fall on the specified target site).
  Returns `0.0` when a site is specified and the refolded peptide makes zero
  contacts with the RNA; `NaN` when no site is specified.
- **`refolded_rna_aligned_peptide_bb_rmsd` (Å):**
  Fits a proper Kabsch rigid-body transform `(R, t)` with `det(R) = +1` (no
  reflections) strictly on corresponding resolved RNA backbone/sugar atoms
  (`P, O5', C5', C4', C3', O3', C1'`; falling back to all matched RNA heavy
  atoms if fewer than 3 primary atoms match), applies that exact RNA-frame
  transform to the refolded peptide backbone heavy atoms (`N, CA, C, O`)
  **without refitting the peptide**, and computes the RMSD to the reference
  peptide backbone.
- **`refolded_rna_align_rmsd` (Å):**
  RMSD of the matched RNA alignment atoms after Kabsch superposition, measuring
  whether the target RNA fold remained consistent during refolding.
