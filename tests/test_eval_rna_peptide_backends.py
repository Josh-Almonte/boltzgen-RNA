"""Unit tests for scripts/eval_rna_peptide_backends.py."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import pytest

from boltzgen.data import const
from boltzgen.task.analyze.site_scoring import compute_refolded_site_metrics_from_cifs

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_rna_peptide_backends.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_rna_peptide_backends", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_rna_peptide_backends"] = mod
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_eval_module()


# ---------------------------------------------------------------------------
# Synthetic mmCIF builders for deterministic structural tests
# ---------------------------------------------------------------------------


def _make_rna_residue(res_name: str, res_idx: int, origin: tuple[float, float, float]) -> gemmi.Residue:
    x, y, z = origin
    res = gemmi.Residue()
    res.name = res_name
    res.het_flag = "A"
    res.seqid = gemmi.SeqId(res_idx, " ")
    atoms = [
        ("P", "P", (x + 0.0, y + 0.0, z + 0.0)),
        ("O5'", "O", (x + 1.4, y + 0.2, z + 0.0)),
        ("C5'", "C", (x + 2.5, y + 0.8, z + 0.3)),
        ("C4'", "C", (x + 3.6, y + 0.2, z + 0.6)),
        ("C3'", "C", (x + 4.4, y - 0.7, z + 0.1)),
        ("O3'", "O", (x + 5.5, y - 1.1, z + 0.5)),
        ("C1'", "C", (x + 3.2, y + 1.4, z + 1.2)),
    ]
    for name, elem, pos in atoms:
        a = gemmi.Atom()
        a.name = name
        a.element = gemmi.Element(elem)
        a.pos = gemmi.Position(*pos)
        a.occ = 1.0
        a.b_iso = 20.0
        res.add_atom(a)
    return res


def _make_peptide_residue(
    res_name: str,
    res_idx: int,
    origin: tuple[float, float, float],
    *,
    mse_atom: bool = False,
) -> gemmi.Residue:
    x, y, z = origin
    res = gemmi.Residue()
    res.name = res_name
    res.het_flag = "A"
    res.seqid = gemmi.SeqId(res_idx, " ")
    atoms = [
        ("N", "N", (x - 1.2, y + 0.4, z + 0.0)),
        ("CA", "C", (x + 0.0, y + 0.0, z + 0.0)),
        ("C", "C", (x + 1.2, y + 0.5, z + 0.0)),
        ("O", "O", (x + 1.5, y + 1.7, z + 0.0)),
    ]
    if mse_atom:
        atoms.append(("SE", "Se", (x + 0.0, y - 1.6, z + 0.5)))
    for name, elem, pos in atoms:
        a = gemmi.Atom()
        a.name = name
        a.element = gemmi.Element(elem)
        a.pos = gemmi.Position(*pos)
        a.occ = 1.0
        a.b_iso = 20.0
        res.add_atom(a)
    return res


def _write_synthetic_complex(
    path: Path,
    *,
    peptide_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rna_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rna_chain_id: str = "A",
    pep_chain_id: str = "B",
    include_mse: bool = False,
) -> None:
    """Create a 6-nt RNA + 4-aa peptide complex.

    At peptide_shift=(0, 0, 0), peptide contacts RNA residues 1, 2, 3 (within <= 5 Å),
    while RNA residues 4, 5, 6 are far along +X (>= 18 Å away).
    At peptide_shift=(24, 0, 0), peptide contacts RNA residues 4, 5, 6 instead (off-site!).
    At peptide_shift=(0, 30, 0), peptide makes zero contacts with the RNA.
    """
    rx, ry, rz = rna_shift
    px, py, pz = peptide_shift

    rna_seq = ["G", "C", "A", "U", "G", "C"]
    rna_origins = [
        (0.0 + rx, 0.0 + ry, 0.0 + rz),
        (4.0 + rx, 0.5 + ry, 0.2 + rz),
        (8.0 + rx, 0.0 + ry, 0.4 + rz),
        (24.0 + rx, 0.0 + ry, 0.0 + rz),
        (28.0 + rx, 0.5 + ry, 0.2 + rz),
        (32.0 + rx, 0.0 + ry, 0.4 + rz),
    ]
    rna_res = [
        _make_rna_residue(base, i, orig)
        for i, (base, orig) in enumerate(zip(rna_seq, rna_origins), start=1)
    ]

    pep_seq = ["ALA", "MSE" if include_mse else "MET", "ARG", "LEU"]
    pep_origins = [
        (2.0 + px, 3.0 + py, 1.0 + pz),
        (5.5 + px, 3.0 + py, 1.2 + pz),
        (9.0 + px, 3.0 + py, 1.0 + pz),
        (11.5 + px, 3.5 + py, 1.4 + pz),
    ]
    pep_res = [
        _make_peptide_residue(
            aa, i, orig, mse_atom=(include_mse and aa == "MSE")
        )
        for i, (aa, orig) in enumerate(zip(pep_seq, pep_origins), start=1)
    ]

    st = gemmi.Structure()
    st.name = path.stem
    model = gemmi.Model("1")
    for ch_id, residues in ((rna_chain_id, rna_res), (pep_chain_id, pep_res)):
        ch = gemmi.Chain(ch_id)
        for r in residues:
            r.subchain = ch_id
            ch.add_residue(r)
        model.add_chain(ch)
    st.add_model(model)

    for ent_idx, (ch_id, residues, ptype) in enumerate(
        (
            (rna_chain_id, rna_res, gemmi.PolymerType.Rna),
            (pep_chain_id, pep_res, gemmi.PolymerType.PeptideL),
        ),
        start=1,
    ):
        ent = gemmi.Entity(str(ent_idx))
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = ptype
        ent.subchains = [ch_id]
        ent.full_sequence = [r.name for r in residues]
        st.entities.append(ent)
    st.assign_label_seq_id(force=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))


def _write_candidate_npz(
    path: Path,
    *,
    n_rna: int = 6,
    n_pep: int = 4,
    site_rna_1idx: tuple[int, ...] = (1, 2, 3),
) -> None:
    n_tot = n_rna + n_pep
    dm = np.zeros(n_tot, dtype=np.float32)
    dm[n_rna:] = 1.0
    bt = np.full(n_tot, const.binding_type_ids["UNSPECIFIED"], dtype=np.int64)
    for idx in site_rna_1idx:
        bt[idx - 1] = const.binding_type_ids["BINDING"]
    mt = np.empty(n_tot, dtype=np.int64)
    mt[:n_rna] = const.chain_type_ids["RNA"]
    mt[n_rna:] = const.chain_type_ids["PROTEIN"]
    np.savez_compressed(
        path,
        design_mask=dm,
        binding_type=bt,
        mol_type=mt,
        token_resolved_mask=np.ones(n_tot, dtype=np.float32),
        ss_type=np.zeros(n_tot, dtype=np.int64),
        symmetric_group=np.zeros(n_tot, dtype=np.int64),
        source_context=np.asarray(json.dumps({"version": 1, "chains": []})),
    )


# ---------------------------------------------------------------------------
# 1. prepare-experimental tests
# ---------------------------------------------------------------------------


def test_prepare_experimental_anti_leakage_and_mse_normalization(tmp_path: Path) -> None:
    raw_cif = tmp_path / "raw_target.cif"
    _write_synthetic_complex(raw_cif, include_mse=True)

    out_dir = tmp_path / "prepared"
    rc = eval_mod.main(
        [
            "prepare-experimental",
            "--cif",
            str(raw_cif),
            "--target_id",
            "SYN1",
            "--rna_chain",
            "A",
            "--binder_chain",
            "B",
            "--out_dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    gt_cif = out_dir / "groundtruth" / "SYN1.cif"
    gt_site = out_dir / "groundtruth" / "SYN1_site.json"
    cand_cif = out_dir / "saved_candidates" / "SYN1.cif"
    cand_npz = out_dir / "saved_candidates" / "SYN1.npz"
    assert gt_cif.is_file() and gt_site.is_file()
    assert cand_cif.is_file() and cand_npz.is_file()

    # Check MSE was normalized to canonical MET with SD sulfur atom
    st_gt = gemmi.read_structure(str(gt_cif))
    pep_names = [r.name for r in st_gt[0]["B"]]
    assert pep_names == ["ALA", "MET", "ARG", "LEU"]
    met_atom_names = {a.name for a in st_gt[0]["B"][1]}
    assert "SD" in met_atom_names and "SE" not in met_atom_names

    # Check metadata NPZ schema
    with np.load(cand_npz) as meta:
        for req_key in (
            "design_mask",
            "binding_type",
            "mol_type",
            "token_resolved_mask",
            "ss_type",
            "symmetric_group",
            "source_context",
        ):
            assert req_key in meta
        assert int(meta["design_mask"].sum()) == 4
        assert len(meta["design_mask"]) == 10
        assert (meta["binding_type"][:3] == const.binding_type_ids["BINDING"]).all()
        assert (meta["binding_type"][3:6] == const.binding_type_ids["UNSPECIFIED"]).all()

    # Anti-leakage verification: decoy binder in saved_candidates has 0 contacts & huge RMSD vs groundtruth
    m_gt = compute_refolded_site_metrics_from_cifs(
        design_cif=gt_cif, refolded_cif=gt_cif, metadata_npz=cand_npz
    )
    assert m_gt["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert m_gt["refolded_site_contact_precision"] == pytest.approx(1.0)
    assert m_gt["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(0.0, abs=1e-6)

    m_decoy = compute_refolded_site_metrics_from_cifs(
        design_cif=gt_cif, refolded_cif=cand_cif, metadata_npz=cand_npz
    )
    assert m_decoy["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert m_decoy["refolded_rna_contact_count"] == 0
    assert m_decoy["refolded_rna_aligned_peptide_bb_rmsd"] > 100.0


# ---------------------------------------------------------------------------
# 2. verify-ranked-cif tests
# ---------------------------------------------------------------------------


def _build_mock_completed_run(
    run_dir: Path,
    *,
    copy_before_instead_of_refold: bool = False,
    corrupt_csv_metric: bool = False,
) -> Path:
    design_dir = run_dir / "intermediate_designs_inverse_folded"
    refold_dir = design_dir / "refold_cif"
    final_dir = run_dir / "final_ranked_designs" / "final_2_designs"
    before_dir = final_dir / "before_refolding"

    for d in (design_dir, refold_dir, final_dir, before_dir):
        d.mkdir(parents=True, exist_ok=True)

    design_cif = design_dir / "des_0.cif"
    design_npz = design_dir / "des_0.npz"
    refold_cif = refold_dir / "des_0.cif"

    # Design has peptide at site (shift 0), refold shifts peptide slightly by (1.0, 0.5, 0.0)
    _write_synthetic_complex(design_cif, peptide_shift=(0.0, 0.0, 0.0))
    _write_synthetic_complex(refold_cif, peptide_shift=(1.0, 0.5, 0.0))
    _write_candidate_npz(design_npz, site_rna_1idx=(1, 2, 3))

    ranked_name = "rank0_des_0.cif"
    shutil.copy2(design_cif, before_dir / ranked_name)
    if copy_before_instead_of_refold:
        shutil.copy2(design_cif, final_dir / ranked_name)
    else:
        shutil.copy2(refold_cif, final_dir / ranked_name)

    true_metrics = compute_refolded_site_metrics_from_cifs(
        design_cif=design_cif,
        refolded_cif=refold_cif,
        metadata_npz=design_npz,
    )
    row = {
        "id": "des_0",
        "file_name": "des_0.cif",
        "final_rank": 1,
        "refolded_site_rna_contact_fraction": (
            0.1234 if corrupt_csv_metric else true_metrics["refolded_site_rna_contact_fraction"]
        ),
        "refolded_site_contact_precision": true_metrics["refolded_site_contact_precision"],
        "refolded_rna_aligned_peptide_bb_rmsd": true_metrics[
            "refolded_rna_aligned_peptide_bb_rmsd"
        ],
        "refolded_rna_align_rmsd": true_metrics["refolded_rna_align_rmsd"],
    }
    pd.DataFrame([row]).to_csv(
        run_dir / "final_ranked_designs" / "all_designs_metrics.csv", index=False
    )
    return run_dir


def test_verify_ranked_cif_passes_on_genuine_refolded_cif(tmp_path: Path) -> None:
    run_dir = _build_mock_completed_run(tmp_path / "good_run")
    out_json = tmp_path / "verify_good.json"
    rc = eval_mod.main(
        ["verify-ranked-cif", "--run_dir", str(run_dir), "--out_json", str(out_json)]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["checked_count"] == 1
    assert report["failed_count"] == 0
    entry = report["entries"][0]
    assert entry["max_peptide_diff_to_refold_cif_angstrom"] <= 1e-6
    assert entry["max_peptide_diff_to_before_refolding_angstrom"] > 0.5


def test_verify_ranked_cif_detects_before_refolding_copy(tmp_path: Path) -> None:
    run_dir = _build_mock_completed_run(
        tmp_path / "bad_copy_run", copy_before_instead_of_refold=True
    )
    out_json = tmp_path / "verify_bad_copy.json"
    rc = eval_mod.main(
        ["verify-ranked-cif", "--run_dir", str(run_dir), "--out_json", str(out_json)]
    )
    assert rc == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert any("before_refolding" in err or "differs from refold_cif" in err for err in report["failures"])


def test_verify_ranked_cif_detects_csv_metric_mismatch(tmp_path: Path) -> None:
    run_dir = _build_mock_completed_run(
        tmp_path / "bad_csv_run", corrupt_csv_metric=True
    )
    out_json = tmp_path / "verify_bad_csv.json"
    rc = eval_mod.main(
        ["verify-ranked-cif", "--run_dir", str(run_dir), "--out_json", str(out_json)]
    )
    assert rc == 1
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert any("Metric mismatch for refolded_site_rna_contact_fraction" in err for err in report["failures"])


# ---------------------------------------------------------------------------
# 3. compare-backends tests (unlabeled, experimental recovery, labeled)
# ---------------------------------------------------------------------------


def _build_paired_backend_runs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create paired synthetic stock vs Nucleo runs + groundtruth dir for 4 designs.

    - d1: both recover native site tightly (stock shift=(0.5,0,0), nucleo shift=(0.2,0,0))
    - d2: stock drifts off-site (shift=(24,0,0)), nucleo stays on-site (shift=(0.4,0,0))
    - d3: both stay near site with slight disagreement (stock shift=(0.8,0,0), nucleo shift=(2.0,0,0))
    - d4: stock succeeds (shift=(0,30,0) -> unbound), nucleo fails (recorded in manifest)
    """
    stock_dir = tmp_path / "stock_run"
    nucleo_dir = tmp_path / "nucleo_run"
    gt_dir = tmp_path / "groundtruth"

    for root in (stock_dir, nucleo_dir):
        (root / "intermediate_designs_inverse_folded" / "refold_cif").mkdir(parents=True)
        (root / "intermediate_designs_inverse_folded" / "fold_out_npz").mkdir(parents=True)
        (root / "final_ranked_designs").mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    shifts = {
        "d1": ((0.5, 0.0, 0.0), (0.2, 0.0, 0.0)),
        "d2": ((24.0, 0.0, 0.0), (0.4, 0.0, 0.0)),
        "d3": ((0.8, 0.0, 0.0), (2.0, 0.0, 0.0)),
        "d4": ((0.0, 30.0, 0.0), None),
    }

    stock_rows: list[dict] = []
    nucleo_rows: list[dict] = []

    # Stock ranks: d1(1), d3(2), d2(3), d4(4)
    stock_rank_map = {"d1": 1, "d3": 2, "d2": 3, "d4": 4}
    # Nucleo ranks: d2(1), d1(2), d3(3)  (d4 failed)
    nucleo_rank_map = {"d2": 1, "d1": 2, "d3": 3}

    for did, (s_shift, n_shift) in shifts.items():
        gt_cif = gt_dir / f"{did}.cif"
        _write_synthetic_complex(gt_cif, peptide_shift=(0.0, 0.0, 0.0))
        (gt_dir / f"{did}_site.json").write_text(
            json.dumps(
                {
                    "id": did,
                    "rna_chain": "A",
                    "binder_chain": "B",
                    "site_residues": [["A", 1], ["A", 2], ["A", 3]],
                }
            ),
            encoding="utf-8",
        )

        # Save design CIF + NPZ into both staged dirs
        for root in (stock_dir, nucleo_dir):
            ddir = root / "intermediate_designs_inverse_folded"
            _write_synthetic_complex(ddir / f"{did}.cif", peptide_shift=(0.0, 0.0, 0.0))
            _write_candidate_npz(ddir / f"{did}.npz", site_rna_1idx=(1, 2, 3))

        # Stock refold
        s_ref = stock_dir / "intermediate_designs_inverse_folded" / "refold_cif" / f"{did}.cif"
        _write_synthetic_complex(s_ref, peptide_shift=s_shift)
        sm = compute_refolded_site_metrics_from_cifs(
            design_cif=gt_cif,
            refolded_cif=s_ref,
            metadata_npz=stock_dir / "intermediate_designs_inverse_folded" / f"{did}.npz",
        )
        stock_rows.append(
            {
                "id": did,
                "final_rank": stock_rank_map[did],
                "design_to_target_iptm": 0.9 - 0.1 * stock_rank_map[did],
                "design_ptm": 0.85,
                "folding_runtime_sec": 12.0,
                **sm,
            }
        )

        # Nucleo refold (skip d4 to simulate failure)
        if n_shift is not None:
            n_ref = (
                nucleo_dir
                / "intermediate_designs_inverse_folded"
                / "refold_cif"
                / f"{did}.cif"
            )
            _write_synthetic_complex(n_ref, peptide_shift=n_shift)
            nm = compute_refolded_site_metrics_from_cifs(
                design_cif=gt_cif,
                refolded_cif=n_ref,
                metadata_npz=nucleo_dir
                / "intermediate_designs_inverse_folded"
                / f"{did}.npz",
            )
            nucleo_rows.append(
                {
                    "id": did,
                    "final_rank": nucleo_rank_map[did],
                    "nucleo_ranking_score": 0.95 - 0.1 * nucleo_rank_map[did],
                    "nucleo_iptm": 0.80,
                    "nucleo_ptm": 0.88,
                    "nucleo_plddt": 0.82,
                    "nucleo_runtime_sec": 7.5,
                    **nm,
                }
            )

    pd.DataFrame(stock_rows).to_csv(
        stock_dir / "final_ranked_designs" / "all_designs_metrics.csv", index=False
    )
    pd.DataFrame(nucleo_rows).to_csv(
        nucleo_dir / "final_ranked_designs" / "all_designs_metrics.csv", index=False
    )

    # Write Nucleo manifest recording d4 failure & per-design runtimes
    manifest = {
        "folding_backend": "nucleo",
        "succeeded_design_ids": ["d1", "d2", "d3"],
        "failed_design_ids": {"d4": "Simulated Nucleo failure"},
        "per_design_runtime_sec": {"d1": 7.0, "d2": 7.5, "d3": 8.0},
    }
    (
        nucleo_dir
        / "intermediate_designs_inverse_folded"
        / "fold_out_npz"
        / "nucleo_run_manifest.json"
    ).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return stock_dir, nucleo_dir, gt_dir


def test_compare_backends_unlabeled_and_experimental_recovery(tmp_path: Path) -> None:
    stock_dir, nucleo_dir, gt_dir = _build_paired_backend_runs(tmp_path)
    out_dir = tmp_path / "cmp_out"

    rc = eval_mod.main(
        [
            "compare-backends",
            "--stock_dir",
            str(stock_dir),
            "--nucleo_dir",
            str(nucleo_dir),
            "--groundtruth_dir",
            str(gt_dir),
            "--out_dir",
            str(out_dir),
            "--top_k",
            "2",
        ]
    )
    assert rc == 0

    paired_df = pd.read_csv(out_dir / "paired_comparison.csv").set_index("id")
    summary = json.loads((out_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    md_text = (out_dir / "comparison_summary.md").read_text(encoding="utf-8")

    # Failure & runtime accounting
    assert summary["n_designs_total"] == 4
    assert summary["stock_succeeded_count"] == 4
    assert summary["stock_failed_count"] == 0
    assert summary["nucleo_succeeded_count"] == 3
    assert summary["nucleo_failed_count"] == 1
    assert summary["runtime_sec_per_candidate"]["stock"]["mean"] == pytest.approx(12.0)
    assert summary["runtime_sec_per_candidate"]["nucleo"]["mean"] == pytest.approx(7.5)

    # Unlabeled pose agreement: d1 should agree tightly (~0.3 Å), d2 should strongly disagree (~23.6 Å)
    assert paired_df.loc["d1", "cross_backend_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.3, abs=1e-3
    )
    assert paired_df.loc["d2", "cross_backend_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        23.6, abs=1e-2
    )
    assert math.isnan(paired_df.loc["d4", "cross_backend_rna_aligned_peptide_bb_rmsd"])

    # Rank overlap at top_k=2: stock top-2 = {d1, d3}, nucleo top-2 = {d2, d1} -> overlap=1, jaccard=1/3
    ra = summary["unlabeled_structural_comparison"]["rank_agreement"]
    assert ra["n_both_ranked"] == 3
    assert ra["top_k"] == 2
    assert ra["top_k_overlap_count"] == 1
    assert ra["top_k_jaccard"] == pytest.approx(1.0 / 3.0)

    # Largest disagreement should surface d2 first (rank diff = |3 - 1| = 2)
    assert summary["unlabeled_structural_comparison"]["largest_disagreements"][0]["id"] == "d2"

    # Experimental recovery: on d2, stock went off-site (recall=0, prec=0, f1=0, rmsd~24), nucleo recovered site (recall=1, prec=1, f1=1, rmsd~0.4)
    assert paired_df.loc["d2", "stock_exp_contact_recall"] == pytest.approx(0.0)
    assert paired_df.loc["d2", "stock_exp_contact_f1"] == pytest.approx(0.0)
    assert paired_df.loc["d2", "stock_exp_rna_aligned_binder_bb_rmsd"] == pytest.approx(
        24.0, abs=1e-2
    )
    assert paired_df.loc["d2", "nucleo_exp_contact_recall"] == pytest.approx(1.0)
    assert paired_df.loc["d2", "nucleo_exp_contact_precision"] == pytest.approx(1.0)
    assert paired_df.loc["d2", "nucleo_exp_contact_f1"] == pytest.approx(1.0)
    assert paired_df.loc["d2", "nucleo_exp_rna_aligned_binder_bb_rmsd"] == pytest.approx(
        0.4, abs=1e-3
    )

    # Unlabeled disclaimer must be explicitly present in JSON and Markdown
    assert "NOT experimental binding hit-rate claims" in summary["evaluation_disclaimer"]
    assert "Not Experimental Binding Hit-Rate" in md_text


def test_compare_backends_labeled_distinguishes_binding_vs_site_specific(
    tmp_path: Path,
) -> None:
    stock_dir, nucleo_dir, _ = _build_paired_backend_runs(tmp_path)

    # Labels CSV with explicit binding vs site_specific rows
    # Note: d1, d2, d3 scored by both; stock ranks d1(1), d3(2), d2(3), d4(4); nucleo ranks d2(1), d1(2), d3(3)
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame(
        [
            # General binding labels: d1 & d3 bind generally (so stock top-2 = 2/2, nucleo top-2 = 1/2)
            {"id": "d1", "label": 1, "label_type": "binding"},
            {"id": "d2", "label": 0, "label_type": "binding"},
            {"id": "d3", "label": 1, "label_type": "binding"},
            {"id": "d4", "label": 0, "label_type": "binding"},
            # Site-specific labels: ONLY d2 is a true site-specific binder (so nucleo top-1 = 1/1, stock top-1 = 0/1)
            {"id": "d1", "label": 0, "label_type": "site_specific"},
            {"id": "d2", "label": 1, "label_type": "site_specific"},
            {"id": "d3", "label": 0, "label_type": "site_specific"},
        ]
    ).to_csv(labels_csv, index=False)

    out_dir = tmp_path / "cmp_labeled"
    rc = eval_mod.main(
        [
            "compare-backends",
            "--stock_dir",
            str(stock_dir),
            "--nucleo_dir",
            str(nucleo_dir),
            "--labels_csv",
            str(labels_csv),
            "--out_dir",
            str(out_dir),
            "--top_k",
            "1",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    lab = summary["labeled_evaluation"]["by_label_type"]
    assert set(lab.keys()) == {"binding", "site_specific"}

    # General binding scope: stock top-1 (d1) is hit (prec=1.0, base_rate=0.5, enrichment=2.0x)
    # nucleo top-1 (d2) is miss (prec=0.0, base_rate=2/3, enrichment=0.0x)
    assert "general_binding_only" in lab["binding"]["evidence_scope"]
    assert lab["binding"]["stock"]["top_k_precision"] == pytest.approx(1.0)
    assert lab["binding"]["stock"]["top_k_enrichment"] == pytest.approx(2.0)
    assert lab["binding"]["nucleo"]["top_k_precision"] == pytest.approx(0.0)
    assert lab["binding"]["nucleo"]["top_k_enrichment"] == pytest.approx(0.0)

    # Site-specific scope: nucleo top-1 (d2) is hit (prec=1.0, base_rate=1/3, enrichment=3.0x)
    # stock top-1 (d1) is miss (prec=0.0, enrichment=0.0x)
    assert "site_specific_binding" in lab["site_specific"]["evidence_scope"]
    assert lab["site_specific"]["nucleo"]["top_k_precision"] == pytest.approx(1.0)
    assert lab["site_specific"]["nucleo"]["top_k_enrichment"] == pytest.approx(3.0)
    assert lab["site_specific"]["stock"]["top_k_precision"] == pytest.approx(0.0)


def test_compare_backends_labeled_rejects_missing_or_invalid_label_type(
    tmp_path: Path,
) -> None:
    stock_dir, nucleo_dir, _ = _build_paired_backend_runs(tmp_path)

    bad_missing = tmp_path / "missing_type.csv"
    pd.DataFrame([{"id": "d1", "label": 1}]).to_csv(bad_missing, index=False)
    with pytest.raises(ValueError, match="label_type"):
        eval_mod.compare_backends(
            stock_dir=stock_dir,
            nucleo_dir=nucleo_dir,
            out_dir=tmp_path / "out_err1",
            labels_csv=bad_missing,
        )

    bad_value = tmp_path / "invalid_type.csv"
    pd.DataFrame([{"id": "d1", "label": 1, "label_type": "mystery"}]).to_csv(
        bad_value, index=False
    )
    with pytest.raises(ValueError, match="Invalid label_type"):
        eval_mod.compare_backends(
            stock_dir=stock_dir,
            nucleo_dir=nucleo_dir,
            out_dir=tmp_path / "out_err2",
            labels_csv=bad_value,
        )
