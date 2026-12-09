"""Unit tests for Workstream 1: BoltzGen CLI, analysis, and filtering integration for Nucleo."""

# ruff: noqa: INP001

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import omegaconf
import pandas as pd
import pytest
import torch
from test_folding_export_consistency import _features

from boltzgen.cli import boltzgen as cli
from boltzgen.data import const
from boltzgen.data.data import Structure
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.analyze.analyze import Analyze
from boltzgen.task.analyze.analyze_utils import (
    NUCLEO_CONFIDENCE_KEYS,
    get_best_folding_sample,
    get_fold_metrics,
)
from boltzgen.task.filter.filter import Filter


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_saved_design_dir(base: Path) -> Path:
    src = base / "saved_designs"
    src.mkdir(parents=True)
    (src / "design_0.cif").write_text("data_design_0\n#\n")
    (src / "design_0.npz").write_bytes(b"npz-meta-0")
    (src / "design_1.cif").write_text("data_design_1\n#\n")
    (src / "design_1.npz").write_bytes(b"npz-meta-1")
    (src / "molecules_out_dir").mkdir()
    (src / "molecules_out_dir" / "ATP.pkl").write_bytes(b"mol-bytes")

    # Prior downstream outputs that must NOT be copied into the new run
    (src / const.folding_dirname).mkdir()
    (src / const.folding_dirname / "design_0.npz").write_bytes(b"stale-fold")
    (src / const.refold_cif_dirname).mkdir()
    (src / const.refold_cif_dirname / "design_0.cif").write_text("stale-refold")
    (src / const.metrics_dirname).mkdir()
    (src / const.metrics_dirname / "metrics_design_0.npz").write_bytes(b"stale-metric")
    (src / "aggregate_metrics_analyze.csv").write_text("id,rmsd\ndesign_0,1.0\n")
    return src


def _stub_cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    requested_artifacts: list[str] = []

    def fake_get_artifact_path(
        _args: Any, artifact: str, repo_type: str = "model", verbose: bool = True
    ) -> Path:
        requested_artifacts.append(artifact)
        p = tmp_path / "artifacts" / artifact.replace(":", "_").replace("/", "_")
        p.parent.mkdir(parents=True, exist_ok=True)
        if repo_type == "dataset":
            p.mkdir(exist_ok=True)
        else:
            p.write_text("stub")
        return p

    monkeypatch.setattr(cli, "get_artifact_path", fake_get_artifact_path)
    monkeypatch.setattr(cli, "load_canonicals", lambda **_kwargs: {})
    monkeypatch.setattr(cli, "check_design_specs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(cli.torch.cuda, "get_device_capability", lambda: (0, 0))
    return requested_artifacts


def test_cli_stock_boltz2_default_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = _stub_cli_env(monkeypatch, tmp_path)
    args = cli.build_parser().parse_args(
        [
            "configure",
            "spec.yaml",
            "--output",
            str(tmp_path / "out_stock"),
            "--protocol",
            "peptide-anything",
        ]
    )
    assert args.folding_backend == "boltz2"
    assert args.input_designs is None
    assert args.skip_esmfold2 is False

    pipeline = cli.BinderDesignPipeline(args, tmp_path / "moldir")
    step_map = {step.name: step for step in pipeline.steps}
    assert list(step_map) == [
        "design",
        "inverse_folding",
        "folding",
        "esmfold2_scoring",
        "analysis",
        "filtering",
    ]
    assert Path(step_map["folding"].config_path).name == "fold.yaml"
    assert cli.ARTIFACTS["folding"][0] in requested

    analysis_cfg = step_map["analysis"].get_config()
    assert analysis_cfg.esmfold2_metrics is True
    assert analysis_cfg.site_contact_cutoff == pytest.approx(5.0)

    filter_cfg = step_map["filtering"].get_config()
    assert filter_cfg.folding_backend == "boltz2"
    assert filter_cfg.use_esmfold2 is True


def test_cli_nucleo_backend_configure_and_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = _stub_cli_env(monkeypatch, tmp_path)
    out_dir = tmp_path / "out_nucleo"
    args = cli.build_parser().parse_args(
        [
            "configure",
            "spec.yaml",
            "--output",
            str(out_dir),
            "--protocol",
            "protein-anything",
            "--folding_backend",
            "nucleo",
            "--nucleo_python",
            "/opt/venv-nucleo/bin/python",
            "--nucleo_repo",
            "/opt/nucleo",
            "--nucleo_checkpoint_dir",
            "/opt/checkpoints",
            "--nucleo_model_name",
            "nucleo_post_casp",
            "--nucleo_seed",
            "777",
            "--nucleo_num_samples",
            "3",
            "--nucleo_use_msa",
            "true",
            "--nucleo_rna_msa",
            "B=/data/rna_b.a3m",
            "--site_residues",
            "B:10-18,B:22-25",
            "--site_contact_cutoff",
            "4.5",
        ]
    )

    cli.configure_command(args)

    # Stock Boltz-2 folding checkpoint must NOT be downloaded for Nucleo
    assert cli.ARTIFACTS["folding"][0] not in requested

    steps_manifest = omegaconf.OmegaConf.load(out_dir / "steps.yaml")
    step_names_written = [s["name"] for s in steps_manifest["steps"]]
    assert step_names_written == [
        "design",
        "inverse_folding",
        "folding",
        "analysis",
        "filtering",
    ]
    assert "design_folding" not in step_names_written
    assert "esmfold2_scoring" not in step_names_written

    fold_cfg = omegaconf.OmegaConf.load(out_dir / "config" / "folding.yaml")
    assert fold_cfg._target_ == "boltzgen.task.nucleo.task.NucleoFold"
    assert fold_cfg.nucleo_python == "/opt/venv-nucleo/bin/python"
    assert fold_cfg.nucleo_repo == "/opt/nucleo"
    assert fold_cfg.checkpoint_dir == "/opt/checkpoints"
    assert fold_cfg.model_name == "nucleo_post_casp"
    assert fold_cfg.seed == 777
    assert fold_cfg.num_samples == 3
    assert fold_cfg.use_msa is True
    assert dict(fold_cfg.rna_msa_map) == {"B": "/data/rna_b.a3m"}

    analysis_cfg = omegaconf.OmegaConf.load(out_dir / "config" / "analysis.yaml")
    assert analysis_cfg.esmfold2_metrics is False
    assert analysis_cfg.designfolding_metrics is False
    assert analysis_cfg.site_residues == "B:10-18,B:22-25"
    assert analysis_cfg.site_contact_cutoff == pytest.approx(4.5)

    filter_cfg = omegaconf.OmegaConf.load(out_dir / "config" / "filtering.yaml")
    assert filter_cfg.folding_backend == "nucleo"
    assert filter_cfg.use_esmfold2 is False
    assert filter_cfg.filter_designfolding is False


@pytest.mark.parametrize("backend", ["boltz2", "nucleo"])
def test_cli_input_designs_staging_and_step_skipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    requested = _stub_cli_env(monkeypatch, tmp_path)
    # Prevent configure_command from touching real ESM runtime for boltz2
    monkeypatch.setattr(
        "boltzgen.task.esmfold2.runtime.resolve_python",
        lambda *_args, **_kwargs: "/fake/esm/python",
    )

    src_dir = _make_saved_design_dir(tmp_path)
    before_snapshot = _snapshot_tree(src_dir)
    out_dir = tmp_path / f"rerun_{backend}"

    argv = [
        "configure",
        "--input_designs",
        str(src_dir),
        "--output",
        str(out_dir),
        "--protocol",
        "peptide-anything",
        "--folding_backend",
        backend,
    ]
    args = cli.build_parser().parse_args(argv)
    assert args.design_spec == []

    cli.configure_command(args)

    # Source directory must remain completely untouched
    assert _snapshot_tree(src_dir) == before_snapshot

    # Staged directory contains saved designs + molecules, without stale downstream outputs
    staged = out_dir / "intermediate_designs_inverse_folded"
    assert (staged / "design_0.cif").is_file()
    assert (staged / "design_0.npz").is_file()
    assert (staged / "design_1.cif").is_file()
    assert (staged / "molecules_out_dir" / "ATP.pkl").is_file()
    assert not (staged / const.folding_dirname).exists()
    assert not (staged / const.refold_cif_dirname).exists()
    assert not (staged / const.metrics_dirname).exists()
    assert not (staged / "aggregate_metrics_analyze.csv").exists()

    # Design and inverse-fold checkpoints must NOT be downloaded
    assert cli.ARTIFACTS["design-diverse"][0] not in requested
    assert cli.ARTIFACTS["design-adherence"][0] not in requested
    assert cli.ARTIFACTS["inverse-fold"][0] not in requested
    assert cli.ARTIFACTS["solublempnn"][0] not in requested

    steps_manifest = omegaconf.OmegaConf.load(out_dir / "steps.yaml")
    step_names_written = [s["name"] for s in steps_manifest["steps"]]
    assert "design" not in step_names_written
    assert "inverse_folding" not in step_names_written
    if backend == "nucleo":
        assert step_names_written == ["folding", "analysis", "filtering"]
        assert cli.ARTIFACTS["folding"][0] not in requested
    else:
        assert step_names_written == [
            "folding",
            "esmfold2_scoring",
            "analysis",
            "filtering",
        ]
        assert cli.ARTIFACTS["folding"][0] in requested


def test_cli_requires_design_spec_or_input_designs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_cli_env(monkeypatch, tmp_path)
    args = cli.build_parser().parse_args(
        ["configure", "--output", str(tmp_path / "empty")]
    )
    with pytest.raises(ValueError, match="Provide design_spec YAML\\(s\\) or --input_designs"):
        cli.configure_command(args)


def test_cli_skip_esmfold2_with_boltz2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_cli_env(monkeypatch, tmp_path)
    args = cli.build_parser().parse_args(
        [
            "configure",
            "spec.yaml",
            "--output",
            str(tmp_path / "out_no_esm"),
            "--protocol",
            "peptide-anything",
            "--skip_esmfold2",
        ]
    )
    pipeline = cli.BinderDesignPipeline(args, tmp_path / "moldir")
    step_map = {s.name: s.get_config() for s in pipeline.steps}
    assert "esmfold2_scoring" not in step_map
    assert step_map["analysis"].esmfold2_metrics is False
    assert step_map["filtering"].use_esmfold2 is False
    assert step_map["filtering"].folding_backend == "boltz2"


def test_get_best_folding_sample_and_fold_metrics_nucleo_vs_boltz2() -> None:
    feat = _features(padded=False, missing_atom=False, ligand=False)
    feat["design_mask"] = torch.tensor([True, False], dtype=torch.bool)
    feat["chain_design_mask"] = torch.tensor([True, False], dtype=torch.bool)
    base_coords = feat["coords"][0].numpy().astype(np.float32)

    # Nucleo NPZ with 3 samples: sample 1 has highest nucleo_plddt (0.91)
    nucleo_folded = {
        "folding_backend": np.array("nucleo"),
        "coords": np.stack([base_coords + 5.0, base_coords.copy(), base_coords + 2.0]),
        "nucleo_plddt": np.array([0.72, 0.91, 0.80], dtype=np.float32),
        "nucleo_ptm": np.array([0.60, 0.85, 0.70], dtype=np.float32),
        "nucleo_ptm_rna": np.array([0.55, 0.82, 0.65], dtype=np.float32),
        "nucleo_iptm": np.array([0.50, 0.78, 0.60], dtype=np.float32),
        "nucleo_gpde": np.array([3.5, 1.4, 2.2], dtype=np.float32),
        "nucleo_ranking_score": np.array([0.52, 0.81, 0.63], dtype=np.float32),
        "nucleo_has_clash": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "nucleo_design_plddt": np.array([0.70, 0.93, 0.79], dtype=np.float32),
        "nucleo_rna_plddt": np.array([0.74, 0.89, 0.81], dtype=np.float32),
        "nucleo_design_ptm": np.array([0.61, 0.86, 0.71], dtype=np.float32),
        "nucleo_target_ptm": np.array([0.58, 0.84, 0.68], dtype=np.float32),
        "nucleo_design_to_target_iptm": np.array([0.49, 0.77, 0.59], dtype=np.float32),
        "nucleo_design_to_target_gpde": np.array([3.8, 1.6, 2.5], dtype=np.float32),
        "nucleo_checkpoint": np.array("/ckpt/nucleo.pt"),
        "nucleo_model_name": np.array("nucleo_post_casp"),
        "nucleo_seed": np.array(101),
        "nucleo_num_samples": np.array(3),
        "nucleo_runtime_sec": np.array(12.5),
    }

    best_nucleo = get_best_folding_sample(nucleo_folded)
    assert best_nucleo["folding_backend"] == "nucleo"
    assert best_nucleo["nucleo_plddt"] == pytest.approx(0.91)
    assert best_nucleo["nucleo_gpde"] == pytest.approx(1.4)
    np.testing.assert_allclose(best_nucleo["coords"], base_coords)

    nucleo_metrics = get_fold_metrics(feat, nucleo_folded, compute_lddts=False, prefix="bb_")
    assert nucleo_metrics["folding_backend"] == "nucleo"
    assert nucleo_metrics["bb_rmsd"] == pytest.approx(0.0, abs=1e-4)
    for key in NUCLEO_CONFIDENCE_KEYS:
        assert key in nucleo_metrics
    assert nucleo_metrics["nucleo_plddt"] == pytest.approx(0.91)
    assert nucleo_metrics["nucleo_checkpoint"] == "/ckpt/nucleo.pt"
    assert nucleo_metrics["nucleo_model_name"] == "nucleo_post_casp"
    assert nucleo_metrics["nucleo_seed"] == 101
    assert nucleo_metrics["nucleo_num_samples"] == 3
    assert nucleo_metrics["nucleo_runtime_sec"] == pytest.approx(12.5)
    # Boltz-2 PAE / pTM / ipTM threshold booleans MUST NOT be fabricated!
    for forbidden in (
        "min_interaction_pae",
        "min_interaction_pae<1.5",
        "min_interaction_pae<5",
        "design_ptm",
        "design_ptm>80",
        "design_iptm",
        "design_iptm>80",
    ):
        assert forbidden not in nucleo_metrics

    # Stock Boltz-2 NPZ: selects by 0.8 * design_to_target_iptm + 0.2 * design_ptm
    boltz2_folded = {
        "coords": np.stack([base_coords + 4.0, base_coords.copy()]),
        "design_to_target_iptm": np.array([0.2, 0.85], dtype=np.float32),
        "design_ptm": np.array([0.9, 0.82], dtype=np.float32),
        "design_iptm": np.array([0.2, 0.84], dtype=np.float32),
        "min_interaction_pae": np.array([5.0, 1.8], dtype=np.float32),
    }
    best_b2 = get_best_folding_sample(boltz2_folded)
    assert "folding_backend" not in best_b2
    assert best_b2["design_to_target_iptm"] == pytest.approx(0.85)

    b2_metrics = get_fold_metrics(feat, boltz2_folded, compute_lddts=False)
    assert b2_metrics["folding_backend"] == "boltz2"
    assert b2_metrics["min_interaction_pae<1.5"] is False
    assert b2_metrics["min_interaction_pae<2"] is True
    assert b2_metrics["design_ptm>80"] is True
    assert b2_metrics["design_iptm>80"] is True


def test_filter_sort_df_raises_on_missing_or_all_nan_metric(tmp_path: Path) -> None:
    task = Filter(
        design_dir=str(tmp_path),
        folding_backend="nucleo",
        use_esmfold2=False,
        filter_designfolding=False,
        filter_cysteine=False,
        filter_biased=False,
    )
    assert "nucleo_design_to_target_iptm" in task.metrics
    assert "nucleo_plddt" in task.metrics
    assert "neg_nucleo_gpde" in task.metrics

    # Missing column raises ValueError
    task.df = pd.DataFrame(
        {
            "id": ["d0", "d1"],
            "num_filters_passed": [3, 3],
            "nucleo_plddt": [0.8, 0.9],
            "neg_nucleo_gpde": [-2.0, -1.5],
            "plip_hbonds_refolded": [2, 3],
            "plip_saltbridge_refolded": [1, 1],
            "delta_sasa_refolded": [300.0, 400.0],
        }
    )
    with pytest.raises(ValueError, match="nucleo_design_to_target_iptm"):
        task.sort_df()

    # All-NaN active ranking metric also raises ValueError
    task.df["nucleo_design_to_target_iptm"] = [np.nan, np.nan]
    with pytest.raises(ValueError, match="nucleo_design_to_target_iptm"):
        task.sort_df()


def test_filter_sort_df_partial_nan_gets_worst_rank_in_tier(tmp_path: Path) -> None:
    task = Filter(
        design_dir=str(tmp_path),
        folding_backend="nucleo",
        use_esmfold2=False,
        filter_designfolding=False,
        filter_cysteine=False,
        filter_biased=False,
        metrics_override={
            "nucleo_design_to_target_iptm": None,
            "neg_nucleo_gpde": None,
            "plip_hbonds_refolded": None,
            "plip_saltbridge_refolded": None,
            "delta_sasa_refolded": None,
            "nucleo_plddt": 1,
        },
    )
    task.df = pd.DataFrame(
        {
            "id": ["tier3_nan", "tier3_low", "tier3_high", "tier2_high"],
            "num_filters_passed": [3, 3, 3, 2],
            "nucleo_plddt": [np.nan, 0.70, 0.90, 0.99],
        }
    )
    task.sort_df()

    # tier3_high > tier3_low > tier3_nan (worst within tier 3) > tier2_high
    assert task.df["id"].tolist() == [
        "tier3_high",
        "tier3_low",
        "tier3_nan",
        "tier2_high",
    ]
    missing_by_id = dict(zip(task.df["id"], task.df["missing_ranking_metric_count"]))
    assert missing_by_id == {
        "tier3_high": 0,
        "tier3_low": 0,
        "tier3_nan": 1,
        "tier2_high": 0,
    }


def test_filter_single_row_nucleo_end_to_end(tmp_path: Path) -> None:
    design_dir = tmp_path / "designs"
    design_dir.mkdir()
    (design_dir / "refold_cif").mkdir()
    (design_dir / "d0.cif").write_text("data_d0\n#\n")
    (design_dir / "refold_cif" / "d0.cif").write_text("data_d0_refold\n#\n")

    df = pd.DataFrame(
        [
            {
                "id": "d0",
                "file_name": "d0.cif",
                "folding_backend": "nucleo",
                "designed_sequence": "ACDEFGHIK",
                "designed_chain_sequence": "ACDEFGHIK",
                "num_design": 9,
                "bb_rmsd": 1.2,
                "bb_rmsd_design": 0.9,
                "nucleo_design_to_target_iptm": 0.75,
                "nucleo_plddt": 0.88,
                "nucleo_iptm": 0.76,
                "nucleo_ptm": 0.82,
                "nucleo_ptm_rna": 0.80,
                "nucleo_gpde": 1.7,
                "nucleo_ranking_score": 0.79,
                "refolded_rna_aligned_peptide_bb_rmsd": 1.5,
                "refolded_rna_align_rmsd": 0.6,
                "refolded_site_rna_contact_fraction": 0.8,
                "refolded_site_contact_precision": 0.75,
                "plip_hbonds_refolded": 4,
                "plip_saltbridge_refolded": 1,
                "delta_sasa_refolded": 450.0,
                "CYS_fraction": 0.0,
                "ALA_fraction": 0.1,
                "GLY_fraction": 0.1,
                "GLU_fraction": 0.1,
                "LEU_fraction": 0.1,
                "VAL_fraction": 0.1,
            }
        ]
    )
    df.to_csv(design_dir / "aggregate_metrics_analyze.csv", index=False)
    pd.DataFrame([{"id": "d0", "sequence": "ACDEFGHIK"}]).to_pickle(
        design_dir / "ca_coords_sequences.pkl.gz", compression="gzip"
    )

    out_dir = tmp_path / "out"
    task = Filter(
        design_dir=str(design_dir),
        outdir=str(out_dir),
        budget=5,
        top_budget=5,
        folding_backend="nucleo",
        use_esmfold2=False,
        from_inverse_folded=True,
        filter_designfolding=False,
        filter_cysteine=False,
        filter_biased=True,
    )
    task.run(jupyter_nb=False)

    assert len(task.df) == 1
    assert task.df["quality_score"].iloc[0] == pytest.approx(1.0)
    assert task.df["neg_nucleo_gpde"].iloc[0] == pytest.approx(-1.7)
    assert task.df["neg_refolded_rna_aligned_peptide_bb_rmsd"].iloc[0] == pytest.approx(
        -1.5
    )
    assert (out_dir / "final_ranked_designs" / "all_designs_metrics.csv").is_file()
    assert (out_dir / "final_ranked_designs" / "final_designs_metrics_5.csv").is_file()
    assert (out_dir / "final_ranked_designs" / "results_overview.pdf").is_file()
    assert (
        out_dir / "final_ranked_designs" / "final_5_designs" / "rank1_d0.cif"
    ).is_file()


def test_analyze_nucleo_and_site_metrics_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    design_dir = tmp_path / "nucleo_design_dir"
    design_dir.mkdir()
    (design_dir / const.folding_dirname).mkdir()
    (design_dir / const.refold_cif_dirname).mkdir()

    feat = _features(padded=False, missing_atom=False, ligand=False)
    feat["id"] = "target1_0"
    feat["path"] = design_dir / "target1_0.cif"
    feat["exception"] = False
    feat["design_mask"] = torch.tensor([True, False], dtype=torch.bool)
    feat["chain_design_mask"] = torch.tensor([True, False], dtype=torch.bool)
    feat["binding_type"] = torch.tensor([0, 1], dtype=torch.long)
    feat["center_coords"] = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    feat["str_gen"], _, _ = Structure.from_feat(feat)
    feat["path"].write_text(to_mmcif(feat["str_gen"]))
    (design_dir / const.refold_cif_dirname / "target1_0.cif").write_text(
        to_mmcif(feat["str_gen"])
    )

    coords = feat["coords"][0].numpy().astype(np.float32)
    np.savez_compressed(
        design_dir / const.folding_dirname / "target1_0.npz",
        folding_backend=np.array("nucleo"),
        coords=coords[None, ...],
        res_type=feat["res_type"].numpy(),
        nucleo_plddt=np.array([0.87], dtype=np.float32),
        nucleo_iptm=np.array([0.74], dtype=np.float32),
        nucleo_design_to_target_iptm=np.array([0.72], dtype=np.float32),
        nucleo_gpde=np.array([1.9], dtype=np.float32),
        nucleo_model_name=np.array("nucleo_post_casp"),
        nucleo_seed=np.array(101),
    )

    data = SimpleNamespace(
        cfg=SimpleNamespace(target_id_regex=r"^([^_]+)"),
        predict_set=SimpleNamespace(
            generated_paths=[feat["path"]],
            get_sample=lambda **_: feat,
        ),
    )
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    task = Analyze(
        name="analyze",
        data=data,
        design_dir=str(design_dir),
        backbone_fold_metrics=True,
        allatom_fold_metrics=False,
        compute_lddts=False,
        site_residues="B:1",
        site_contact_cutoff=5.0,
    )
    assert task.compute_metrics(sample_id="target1_0") == "target1_0"
    task.aggregate_metrics()

    csv_path = design_dir / "aggregate_metrics_analyze.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    assert len(df) == 1
    assert df.loc[0, "folding_backend"] == "nucleo"
    assert df.loc[0, "nucleo_plddt"] == pytest.approx(0.87)
    assert df.loc[0, "nucleo_model_name"] == "nucleo_post_casp"
    assert df.loc[0, "nucleo_seed"] == 101
    assert "min_interaction_pae<1.5" not in df.columns
    assert "refolded_site_specified_count" in df.columns
    assert df.loc[0, "refolded_site_specified_count"] == 1

