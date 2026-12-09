"""Unit tests for BoltzGen's Nucleo RNA-peptide refolding adapter and task."""
# ruff: noqa: INP001

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import biotite.structure.io.pdbx as pdbx
import gemmi
import numpy as np
import pytest
import torch
from torch.nn.functional import one_hot

from boltzgen.data import const
from boltzgen.data.data import (
    Atom,
    Bond,
    Chain,
    Coords,
    Ensemble,
    Interface,
    Residue,
    Structure,
    convert_atom_name,
    convert_ccd,
)
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.nucleo import (
    FORBIDDEN_CONDITIONING_KEYS,
    NucleoFold,
    UnsupportedChemistryError,
    build_nucleo_env,
    build_nucleo_input_for_candidate,
    build_predict_rna_command,
    file_sha256,
    parse_nucleo_outputs_to_boltzgen,
    resolve_checkpoint_dir,
    resolve_nucleo_python,
    resolve_nucleo_repo,
    validate_nucleo_candidate,
)


def _make_rna_peptide_candidate(
    *,
    design_id: str = "rna_pep_0",
    rna_chain_name: str = "R",
    pep_chain_name: str = "P",
    rna_residues: list[tuple[str, int]] | None = None,
    pep_residues: list[tuple[str, int]] | None = None,
    padded_extra_atoms: int = 4,
    cyclic_flag: bool = False,
    cyclic_period: int = 0,
    add_peptide_bond: bool = False,
    modified_pep_residue: bool = False,
    add_ligand_chain: bool = False,
    include_rna: bool = True,
    include_design_peptide: bool = True,
) -> dict[str, Any]:
    """Construct a realistic synthetic BoltzGen RNA+peptide Structure and feature dict."""
    if rna_residues is None:
        # Deliberately nonconsecutive 0-based res_idx -> 1-based [10, 11, 15, 20]
        rna_residues = [("G", 9), ("C", 10), ("A", 14), ("U", 19)]
    if pep_residues is None:
        pep_residues = [("ALA", 0), ("GLY", 1), ("SER", 2)]

    atoms_list: list[tuple[Any, ...]] = []
    coords_list: list[tuple[np.ndarray]] = []
    residues_list: list[tuple[Any, ...]] = []
    chains_list: list[tuple[Any, ...]] = []

    token_asym_ids: list[int] = []
    token_mol_types: list[int] = []
    token_res_types: list[int] = []
    token_res_indices: list[int] = []
    token_design_mask: list[bool] = []
    token_chain_design_mask: list[bool] = []
    token_is_standard: list[bool] = []
    token_to_res: list[int] = []
    token_ccd: list[tuple[int, int, int, int, int]] = []
    atom_to_token_idx: list[int] = []
    atom_backbone_flags: list[bool] = []
    atom_names_all: list[str] = []

    atom_cursor = 0
    res_cursor = 0
    chain_cursor = 0
    token_cursor = 0

    def _add_polymer_chain(
        chain_name: str,
        mol_type_str: str,
        res_specs: list[tuple[str, int]],
        is_design: bool,
        chain_cyclic_period: int = 0,
        mark_first_modified: bool = False,
    ) -> None:
        nonlocal atom_cursor, res_cursor, chain_cursor, token_cursor
        chain_atom_start = atom_cursor
        chain_res_start = res_cursor
        mol_type_id = const.chain_type_ids[mol_type_str]

        for local_i, (rname, ridx0) in enumerate(res_specs):
            is_std = not (mark_first_modified and local_i == 0)
            actual_name = "SEP" if not is_std else rname
            ref_atom_list = (
                const.ref_atoms[rname]
                if rname in const.ref_atoms
                else ["N", "CA", "C", "O"]
            )
            res_atom_start = atom_cursor
            for a_i, aname in enumerate(ref_atom_list):
                xyz = np.array(
                    [
                        10.0 * chain_cursor + 2.0 * local_i + 0.3 * a_i,
                        1.5 * local_i + 0.2 * a_i,
                        0.5 * chain_cursor + 0.1 * a_i,
                    ],
                    dtype=np.float32,
                )
                atoms_list.append((aname, xyz, True, 0.0, 0.0))
                coords_list.append((xyz,))
                atom_to_token_idx.append(token_cursor)
                atom_names_all.append(aname)
                if mol_type_str == "PROTEIN":
                    atom_backbone_flags.append(a_i < 4)
                else:
                    atom_backbone_flags.append(a_i < 12)
                atom_cursor += 1

            center_off = (
                const.res_to_center_atom_id[rname]
                if rname in const.res_to_center_atom_id
                else 0
            )
            disto_off = (
                const.res_to_disto_atom_id[rname]
                if rname in const.res_to_disto_atom_id
                else 0
            )
            rt_id = (
                const.token_ids[actual_name]
                if actual_name in const.token_ids
                else const.token_ids["UNK"]
            )
            residues_list.append(
                (
                    actual_name,
                    rt_id,
                    ridx0,
                    res_atom_start,
                    len(ref_atom_list),
                    res_atom_start + center_off,
                    res_atom_start + disto_off,
                    is_std,
                    True,
                )
            )
            token_asym_ids.append(chain_cursor)
            token_mol_types.append(mol_type_id)
            token_res_types.append(rt_id)
            token_res_indices.append(ridx0)
            token_design_mask.append(is_design)
            token_chain_design_mask.append(is_design)
            token_is_standard.append(is_std)
            token_to_res.append(res_cursor)
            token_ccd.append(convert_ccd(actual_name))
            res_cursor += 1
            token_cursor += 1

        chains_list.append(
            (
                chain_name,
                mol_type_id,
                chain_cursor,
                0,
                chain_cursor,
                chain_atom_start,
                atom_cursor - chain_atom_start,
                chain_res_start,
                res_cursor - chain_res_start,
                chain_cyclic_period,
                0,
            )
        )
        chain_cursor += 1

    if include_rna:
        _add_polymer_chain(rna_chain_name, "RNA", rna_residues, is_design=False)

    pep_chain_idx: int | None = None
    pep_res_start: int | None = None
    if include_design_peptide:
        pep_chain_idx = chain_cursor
        pep_res_start = res_cursor
        _add_polymer_chain(
            pep_chain_name,
            "PROTEIN",
            pep_residues,
            is_design=True,
            chain_cyclic_period=cyclic_period,
            mark_first_modified=modified_pep_residue,
        )

    if add_ligand_chain:
        lig_atom_start = atom_cursor
        lig_res_start = res_cursor
        for a_i, aname in enumerate(["C1", "C2", "O1"]):
            xyz = np.array([25.0 + a_i, 3.0, 1.0], dtype=np.float32)
            atoms_list.append((aname, xyz, True, 0.0, 0.0))
            coords_list.append((xyz,))
            atom_to_token_idx.append(token_cursor)
            atom_names_all.append(aname)
            atom_backbone_flags.append(False)
            token_asym_ids.append(chain_cursor)
            token_mol_types.append(const.chain_type_ids["NONPOLYMER"])
            token_res_types.append(const.token_ids["UNK"])
            token_res_indices.append(0)
            token_design_mask.append(False)
            token_chain_design_mask.append(False)
            token_is_standard.append(False)
            token_to_res.append(lig_res_start)
            token_ccd.append(convert_ccd("GTP"))
            atom_cursor += 1
            token_cursor += 1
        residues_list.append(
            (
                "GTP",
                const.token_ids["UNK"],
                0,
                lig_atom_start,
                3,
                lig_atom_start,
                lig_atom_start,
                False,
                True,
            )
        )
        res_cursor += 1
        chains_list.append(
            (
                "L",
                const.chain_type_ids["NONPOLYMER"],
                chain_cursor,
                0,
                chain_cursor,
                lig_atom_start,
                3,
                lig_res_start,
                1,
                0,
                0,
            )
        )
        chain_cursor += 1

    bonds_list: list[tuple[Any, ...]] = []
    if add_peptide_bond and pep_chain_idx is not None and pep_res_start is not None:
        first_res = residues_list[pep_res_start]
        last_res = residues_list[pep_res_start + len(pep_residues) - 1]
        bonds_list.append(
            (
                pep_chain_idx,
                pep_chain_idx,
                pep_res_start,
                pep_res_start + len(pep_residues) - 1,
                first_res[3],  # N of first residue
                last_res[3] + 2,  # C of last residue
                const.bond_type_ids["COVALENT"],
            )
        )

    atoms_arr = np.array(atoms_list, dtype=Atom)
    coords_arr = np.array(coords_list, dtype=Coords)
    residues_arr = np.array(residues_list, dtype=Residue)
    chains_arr = np.array(chains_list, dtype=Chain)
    bonds_arr = np.array(bonds_list, dtype=Bond)
    structure = Structure(
        atoms=atoms_arr,
        bonds=bonds_arr,
        residues=residues_arr,
        chains=chains_arr,
        interfaces=np.array([], dtype=Interface),
        mask=np.ones(len(chains_arr), dtype=bool),
        coords=coords_arr,
        ensemble=np.array([(0, len(atoms_arr))], dtype=Ensemble),
    )

    n_real_atoms = len(atoms_arr)
    n_atoms_padded = n_real_atoms + padded_extra_atoms
    n_tokens = token_cursor

    padded_coords = np.zeros((1, n_atoms_padded, 3), dtype=np.float32)
    padded_coords[0, :n_real_atoms] = coords_arr["coords"]

    atom_pad_mask = torch.zeros(n_atoms_padded, dtype=torch.float32)
    atom_pad_mask[:n_real_atoms] = 1.0

    atom_resolved_mask = torch.zeros(n_atoms_padded, dtype=torch.bool)
    atom_resolved_mask[:n_real_atoms] = True

    backbone_mask = torch.zeros(n_atoms_padded, dtype=torch.float32)
    backbone_mask[:n_real_atoms] = torch.tensor(atom_backbone_flags, dtype=torch.float32)

    atom_to_token = torch.zeros((n_atoms_padded, n_tokens), dtype=torch.bool)
    for a_i, t_i in enumerate(atom_to_token_idx):
        atom_to_token[a_i, t_i] = True

    new_to_old = torch.full((n_atoms_padded,), -1, dtype=torch.long)
    new_to_old[:n_real_atoms] = torch.arange(n_real_atoms, dtype=torch.long)

    ref_atom_name_chars = one_hot(
        torch.tensor(
            [convert_atom_name(n) for n in atom_names_all]
            + [(0, 0, 0, 0)] * padded_extra_atoms,
            dtype=torch.long,
        ),
        64,
    )

    cyclic_tensor = torch.zeros(n_tokens, dtype=torch.bool)
    if cyclic_flag and any(token_design_mask):
        cyclic_tensor[torch.tensor(token_design_mask, dtype=torch.bool)] = True

    return {
        "id": design_id,
        "exception": False,
        "str_gen": structure,
        "structure_bonds": bonds_arr.copy(),
        "coords": torch.from_numpy(padded_coords),
        "res_type": one_hot(torch.tensor(token_res_types, dtype=torch.long), len(const.tokens)),
        "token_index": torch.arange(n_tokens, dtype=torch.long),
        "residue_index": torch.tensor(token_res_indices, dtype=torch.long),
        "asym_id": torch.tensor(token_asym_ids, dtype=torch.long),
        "mol_type": torch.tensor(token_mol_types, dtype=torch.long),
        "design_mask": torch.tensor(token_design_mask, dtype=torch.bool),
        "chain_design_mask": torch.tensor(token_chain_design_mask, dtype=torch.bool),
        "is_standard": torch.tensor(token_is_standard, dtype=torch.bool),
        "cyclic": cyclic_tensor,
        "token_to_res": torch.tensor(token_to_res, dtype=torch.long),
        "token_pad_mask": torch.ones(n_tokens, dtype=torch.float32),
        "atom_pad_mask": atom_pad_mask,
        "atom_resolved_mask": atom_resolved_mask,
        "atom_to_token": atom_to_token,
        "backbone_mask": backbone_mask,
        "new_to_old_atomidx": new_to_old,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ccd": torch.tensor(token_ccd, dtype=torch.long),
        "token_bonds": torch.zeros((n_tokens, n_tokens), dtype=torch.float32),
    }


def _write_synthetic_nucleo_sample(
    *,
    dump_dir: Path,
    design_id: str,
    seed: int,
    sample_idx: int,
    structure: Structure,
    chain_map: list[dict[str, Any]],
    rot_matrix: np.ndarray,
    translation: np.ndarray,
    atom_plddt_100: float,
    conf_json: dict[str, Any],
    inject_nan: bool = False,
    drop_atom: tuple[str, int, str] | None = None,
    use_o1p_alias: bool = False,
    add_extra_hydrogens_and_oxt: bool = False,
) -> tuple[Path, Path]:
    """Emit a synthetic Nucleo predicted CIF + summary_confidence JSON."""
    pred_dir = dump_dir / design_id / f"seed_{seed}" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    cif_path = pred_dir / f"{design_id}_seed_{seed}_sample_{sample_idx}.cif"
    conf_path = (
        pred_dir / f"{design_id}_seed_{seed}_summary_confidence_sample_{sample_idx}.json"
    )

    g_struct = gemmi.Structure()
    g_struct.name = design_id
    model = gemmi.Model(1)

    for chain_info in chain_map:
        b_chain = structure.chains[chain_info["boltz_chain_index"]]
        g_chain = gemmi.Chain(chain_info["nucleo_chain_letter"])
        res_start = int(b_chain["res_idx"])
        res_num = int(b_chain["res_num"])

        for local_i in range(res_num):
            b_res = structure.residues[res_start + local_i]
            res_name = str(b_res["name"].item()).strip()
            g_res = gemmi.Residue()
            g_res.name = res_name
            g_res.seqid = gemmi.SeqId(local_i + 1, " ")

            a_start = int(b_res["atom_idx"])
            a_end = a_start + int(b_res["atom_num"])
            for atom_idx in range(a_start, a_end):
                atom = structure.atoms[atom_idx]
                aname = str(atom["name"].item()).strip()
                if drop_atom is not None and drop_atom == (
                    chain_info["nucleo_chain_letter"],
                    local_i + 1,
                    aname,
                ):
                    continue
                if use_o1p_alias and aname == "OP1":
                    out_aname = "O1P"
                elif use_o1p_alias and aname == "OP2":
                    out_aname = "O2P"
                else:
                    out_aname = aname

                orig = structure.coords["coords"][atom_idx].astype(np.float64)
                transformed = orig @ rot_matrix.T + translation
                if inject_nan and atom_idx == 0:
                    transformed = np.array([np.nan, 0.0, 0.0], dtype=np.float64)

                g_atom = gemmi.Atom()
                g_atom.name = out_aname
                g_atom.pos = gemmi.Position(*transformed.tolist())
                g_atom.occ = 1.0
                g_atom.b_iso = float(atom_plddt_100)
                g_atom.element = gemmi.Element(aname[0])
                g_res.add_atom(g_atom)

            if add_extra_hydrogens_and_oxt:
                h_atom = gemmi.Atom()
                h_atom.name = "H1"
                h_atom.pos = gemmi.Position(99.0, 99.0, 99.0)
                h_atom.occ = 1.0
                h_atom.b_iso = float(atom_plddt_100)
                h_atom.element = gemmi.Element("H")
                g_res.add_atom(h_atom)
                if chain_info["mol_type"] == "PROTEIN" and local_i == res_num - 1:
                    oxt = gemmi.Atom()
                    oxt.name = "OXT"
                    oxt.pos = gemmi.Position(1.0, 2.0, 3.0)
                    oxt.occ = 1.0
                    oxt.b_iso = float(atom_plddt_100)
                    oxt.element = gemmi.Element("O")
                    g_res.add_atom(oxt)

            g_chain.add_residue(g_res)
        model.add_chain(g_chain)

    g_struct.add_model(model)
    cif_path.write_text(g_struct.make_mmcif_document().as_string(), encoding="utf-8")
    conf_path.write_text(json.dumps(conf_json, indent=2), encoding="utf-8")
    return cif_path, conf_path


# ---------------------------------------------------------------------------
# Runtime helper tests
# ---------------------------------------------------------------------------


def test_runtime_resolution_env_and_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n")
    fake_repo = tmp_path / "nucleo"
    (fake_repo / "runner").mkdir(parents=True)
    (fake_repo / "runner" / "predict_rna.py").write_text("# predict\n")
    fake_ckpt_dir = fake_repo / "release_data" / "checkpoints"
    fake_ckpt_dir.mkdir(parents=True)
    ckpt_file = fake_ckpt_dir / "nucleo_post_casp.pt"
    ckpt_file.write_bytes(b"nucleo-checkpoint-bytes")

    # Priority: explicit arg beats env var
    monkeypatch.setenv("BOLTZGEN_NUCLEO_PYTHON", "/nonexistent/py")
    monkeypatch.setenv("BOLTZGEN_NUCLEO_REPO", "/nonexistent/repo")
    monkeypatch.setenv("BOLTZGEN_NUCLEO_CHECKPOINT_DIR", "/nonexistent/ckpt")
    assert resolve_nucleo_python(fake_py) == fake_py.resolve()
    assert resolve_nucleo_repo(fake_repo) == fake_repo.resolve()
    assert resolve_checkpoint_dir(fake_ckpt_dir) == fake_ckpt_dir.resolve()

    # Symlink preservation for virtualenv python shims (must not dereference pyvenv.cfg)
    venv_bin = tmp_path / "venv_shim" / "bin"
    venv_bin.mkdir(parents=True)
    py_symlink = venv_bin / "python"
    py_symlink.symlink_to(fake_py)
    assert resolve_nucleo_python(py_symlink) == py_symlink
    assert resolve_nucleo_python(py_symlink) != fake_py.resolve()

    # Env var fallback
    monkeypatch.setenv("BOLTZGEN_NUCLEO_PYTHON", str(fake_py))
    monkeypatch.setenv("BOLTZGEN_NUCLEO_REPO", str(fake_repo))
    monkeypatch.delenv("BOLTZGEN_NUCLEO_CHECKPOINT_DIR", raising=False)
    assert resolve_nucleo_python() == fake_py.resolve()
    assert resolve_nucleo_repo() == fake_repo.resolve()
    assert resolve_checkpoint_dir(nucleo_repo=fake_repo) == fake_ckpt_dir.resolve()

    # Environment defaults (Blackwell-safe)
    fake_ptxas = tmp_path / "ptxas"
    fake_ptxas.write_text("")
    env = build_nucleo_env(base_env={}, ptxas_candidates=(fake_ptxas,))
    assert env["LAYERNORM_TYPE"] == "openfold"
    assert env["TRITON_PTXAS_PATH"] == str(fake_ptxas)

    # Explicit overrides preserved
    custom_env = build_nucleo_env(
        base_env={"LAYERNORM_TYPE": "torch", "TRITON_PTXAS_PATH": "/custom/ptxas"},
        ptxas_candidates=(fake_ptxas,),
    )
    assert custom_env["LAYERNORM_TYPE"] == "torch"
    assert custom_env["TRITON_PTXAS_PATH"] == "/custom/ptxas"

    # Exact predict_rna.py command
    cmd = build_predict_rna_command(
        nucleo_python=fake_py,
        nucleo_repo=fake_repo,
        input_json_path=tmp_path / "input.json",
        dump_dir=tmp_path / "dump",
        checkpoint_dir=fake_ckpt_dir,
        model_name="nucleo_post_casp",
        seed=101,
        num_samples=2,
        use_msa=False,
        use_target_template=True,
        allow_missing_protein_msa=True,
    )
    assert cmd == [
        str(fake_py),
        str(fake_repo / "runner" / "predict_rna.py"),
        "--use_wandb",
        "False",
        "--input_json_path",
        str(tmp_path / "input.json"),
        "--dump_dir",
        str(tmp_path / "dump"),
        "--load_checkpoint_dir",
        str(fake_ckpt_dir),
        "--model_name",
        "nucleo_post_casp",
        "--seeds",
        "101",
        "--sample_diffusion.N_sample",
        "2",
        "--use_msa",
        "False",
        "--data.template.enable_3D",
        "True",
        "--allow_missing_protein_msa",
        "True",
        "--ranking.top_n",
        "2",
        "--ranking.rank_by",
        "plddt",
    ]

    assert len(file_sha256(ckpt_file)) == 64


# ---------------------------------------------------------------------------
# Conversion & anti-leakage tests
# ---------------------------------------------------------------------------


def test_build_nucleo_input_rna_template_and_anti_leakage(tmp_path: Path) -> None:
    feat = _make_rna_peptide_candidate(
        design_id="cand_001",
        rna_chain_name="R",
        pep_chain_name="P",
        rna_residues=[("G", 9), ("C", 10), ("A", 14), ("U", 19)],
        pep_residues=[("ALA", 0), ("GLY", 1), ("SER", 2)],
    )
    out = build_nucleo_input_for_candidate(
        "cand_001",
        feat,
        tmp_path,
        use_target_template=True,
        use_msa=False,
    )

    # Exact sequences and chain order
    entry = out["nucleo_entry"]
    assert entry["name"] == "cand_001"
    assert entry["sequences"] == [
        {"rnaSequence": {"sequence": "GCAU", "count": 1}},
        {"proteinChain": {"sequence": "AGS", "count": 1}},
    ]
    assert "unpairedMsaPath" not in entry["sequences"][0]["rnaSequence"]

    # Chain map preserves original BoltzGen chain IDs & nonconsecutive res IDs
    chain_map = out["chain_map"]
    assert len(chain_map) == 2
    assert chain_map[0]["boltz_chain_name"] == "R"
    assert chain_map[0]["nucleo_chain_letter"] == "A"
    assert chain_map[0]["role"] == "target"
    assert chain_map[0]["res_indices"] == [10, 11, 15, 20]
    assert chain_map[1]["boltz_chain_name"] == "P"
    assert chain_map[1]["nucleo_chain_letter"] == "B"
    assert chain_map[1]["role"] == "design"
    assert chain_map[1]["sequence"] == "AGS"

    # Strict anti-leakage checks on conditioning block
    cond = entry["conditioning"]
    assert FORBIDDEN_CONDITIONING_KEYS.isdisjoint(cond.keys())
    assert cond["template_unified_slot"] is True
    assert cond["template_chain_mapping"] == {"A": "R"}
    assert cond["template_residue_map"] == {"A": {"1": 10, "2": 11, "3": 15, "4": 20}}

    # Verify RNA-only template CIF via Biotite with both author and label fields
    tmpl_path = Path(cond["template_cif"])
    assert tmpl_path.is_file()
    for use_author in (True, False):
        tmpl_atoms = pdbx.get_structure(
            pdbx.CIFFile.read(str(tmpl_path)),
            model=1,
            use_author_fields=use_author,
        )
        assert set(tmpl_atoms.chain_id.tolist()) == {"R"}
        assert set(tmpl_atoms.res_name.tolist()) == {"G", "C", "A", "U"}
        # Zero designed peptide residues/atoms in template CIF
        assert not any(rn in const.canonical_tokens for rn in tmpl_atoms.res_name.tolist())

        # 100% of RNA residues match C1' via template_chain_mapping + template_residue_map
        structure = feat["str_gen"]
        rna_chain = structure.chains[0]
        for q_idx_str, tmpl_res_id in cond["template_residue_map"]["A"].items():
            q_pos = int(q_idx_str) - 1
            mask = (
                (tmpl_atoms.chain_id == cond["template_chain_mapping"]["A"])
                & (tmpl_atoms.res_id == tmpl_res_id)
                & (tmpl_atoms.atom_name == "C1'")
            )
            assert int(mask.sum()) == 1
            boltz_res = structure.residues[int(rna_chain["res_idx"]) + q_pos]
            expected_c1 = structure.coords["coords"][int(boltz_res["atom_center"])]
            np.testing.assert_allclose(tmpl_atoms.coord[mask][0], expected_c1, atol=1e-3)


def test_nucleo_template_cif_verified_with_nucleo_runtime(tmp_path: Path) -> None:
    """Verify RNA-only template CIF maps 100% of RNA and 0% of peptide in Nucleo's template_cif.py."""
    try:
        nucleo_python = resolve_nucleo_python()
        nucleo_repo = resolve_nucleo_repo()
    except FileNotFoundError:
        pytest.skip("Sibling .venv-nucleo / nucleo checkout not present.")

    feat = _make_rna_peptide_candidate(
        design_id="nucleo_tmpl_check",
        rna_chain_name="R",
        pep_chain_name="P",
        rna_residues=[("G", 9), ("C", 10), ("A", 14), ("U", 19)],
        pep_residues=[("ALA", 0), ("GLY", 1), ("SER", 2)],
    )
    out = build_nucleo_input_for_candidate(
        "nucleo_tmpl_check",
        feat,
        tmp_path,
        use_target_template=True,
        use_msa=False,
    )
    cond_json = json.dumps(out["nucleo_entry"]["conditioning"])

    probe_code = """
import json, sys
import numpy as np
from nucleo.data.conditioning.spec import ConditioningSpec
from nucleo.data.conditioning.template_cif import template_slots_from_cif
from nucleo.data.conditioning.tokens import QueryTokens

cond = json.loads(sys.argv[1])
spec = ConditioningSpec.from_json(cond, strict=True)
tokens = QueryTokens(
    chain=np.array(["A", "A", "A", "A", "B", "B", "B"], dtype=object),
    auth_chain=np.array(["A", "A", "A", "A", "B", "B", "B"], dtype=object),
    res_id=np.array([1, 2, 3, 4, 1, 2, 3], dtype=int),
    mol_type=np.array(["rna", "rna", "rna", "rna", "protein", "protein", "protein"], dtype=object),
    centre_atom=np.arange(7, dtype=int),
    atom_name=np.array(["C1'", "C1'", "C1'", "C1'", "CA", "CA", "CA"], dtype=object),
    atom_token=np.arange(7, dtype=int),
)
slots = template_slots_from_cif(spec, tokens).compacted()
print(json.dumps({
    "n_filled": int(slots.n_filled),
    "mask_slot0": slots.mask[0].tolist(),
    "coords_slot0": slots.coords[0].tolist(),
}))
"""
    proc = subprocess.run(
        [str(nucleo_python), "-c", probe_code, cond_json],
        cwd=str(nucleo_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["n_filled"] == 1
    # 100% of RNA tokens (first 4) mapped, 0% of peptide tokens (last 3) mapped
    assert payload["mask_slot0"] == [1, 1, 1, 1, 0, 0, 0]

    structure = feat["str_gen"]
    rna_chain = structure.chains[0]
    for q_pos in range(4):
        boltz_res = structure.residues[int(rna_chain["res_idx"]) + q_pos]
        expected_c1 = structure.coords["coords"][int(boltz_res["atom_center"])]
        np.testing.assert_allclose(payload["coords_slot0"][q_pos], expected_c1, atol=1e-3)


def test_build_nucleo_input_template_off_and_msa_attachment(tmp_path: Path) -> None:
    feat = _make_rna_peptide_candidate()
    msa_file = tmp_path / "rna_R.a3m"
    msa_file.write_text(">query\nGCAU\n")

    out = build_nucleo_input_for_candidate(
        "cand_msa",
        feat,
        tmp_path,
        use_target_template=False,
        use_msa=True,
        rna_msa_map={"R": str(msa_file)},
    )
    assert "conditioning" not in out["nucleo_entry"]
    assert out["template_cif_path"] is None
    assert out["nucleo_entry"]["sequences"][0]["rnaSequence"]["unpairedMsaPath"] == str(
        msa_file.resolve()
    )


# ---------------------------------------------------------------------------
# Unsupported chemistry rejection tests
# ---------------------------------------------------------------------------


def test_reject_modified_residue() -> None:
    feat = _make_rna_peptide_candidate(modified_pep_residue=True)
    with pytest.raises(UnsupportedChemistryError, match="Non-standard|Modified"):
        validate_nucleo_candidate(feat, feat["str_gen"])


def test_reject_cyclic_flag() -> None:
    feat = _make_rna_peptide_candidate(cyclic_flag=True)
    with pytest.raises(UnsupportedChemistryError, match="[Cc]yclic"):
        validate_nucleo_candidate(feat, feat["str_gen"])


def test_reject_cyclic_period() -> None:
    feat = _make_rna_peptide_candidate(cyclic_period=3)
    with pytest.raises(UnsupportedChemistryError, match="cyclic_period"):
        validate_nucleo_candidate(feat, feat["str_gen"])


def test_reject_covalent_peptide_bond() -> None:
    feat = _make_rna_peptide_candidate(add_peptide_bond=True)
    with pytest.raises(UnsupportedChemistryError, match="Covalent bond"):
        validate_nucleo_candidate(feat, feat["str_gen"])


def test_reject_nonpolymer_ligand() -> None:
    feat = _make_rna_peptide_candidate(add_ligand_chain=True)
    with pytest.raises(UnsupportedChemistryError, match="[Nn]onpolymer|ligand"):
        validate_nucleo_candidate(feat, feat["str_gen"])


def test_reject_missing_rna_or_peptide() -> None:
    feat_no_rna = _make_rna_peptide_candidate(include_rna=False)
    with pytest.raises(UnsupportedChemistryError, match="no RNA"):
        validate_nucleo_candidate(feat_no_rna, feat_no_rna["str_gen"])

    feat_no_pep = _make_rna_peptide_candidate(include_design_peptide=False)
    with pytest.raises(UnsupportedChemistryError, match="no designed peptide"):
        validate_nucleo_candidate(feat_no_pep, feat_no_pep["str_gen"])


# ---------------------------------------------------------------------------
# Nucleo output parsing -> BoltzGen refold_cif + fold_out_npz tests
# ---------------------------------------------------------------------------


def test_parse_nucleo_outputs_roundtrip_and_confidences(tmp_path: Path) -> None:
    feat = _make_rna_peptide_candidate(
        design_id="roundtrip_1",
        rna_chain_name="R",
        pep_chain_name="P",
        rna_residues=[("G", 9), ("C", 10), ("A", 14), ("U", 19)],
        pep_residues=[("ALA", 0), ("GLY", 1), ("SER", 2)],
        padded_extra_atoms=6,
    )
    cand = build_nucleo_input_for_candidate("roundtrip_1", feat, tmp_path / "work")
    chain_map = cand["chain_map"]
    structure = feat["str_gen"]
    dump_dir = tmp_path / "dump"

    # Rotation by 90 deg around Z + distinct translations for 2 samples
    rot0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    trans0 = np.array([3.5, -2.0, 1.25], dtype=np.float64)
    rot1 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    trans1 = np.array([-4.0, 5.0, 2.0], dtype=np.float64)

    # Sample 1 has higher ranking_score than sample 0 -> should be chosen for refold_cif
    conf0 = {
        "plddt": 74.5,
        "ptm": 0.61,
        "ptm_rna": 0.65,
        "iptm": 0.42,
        "gpde": 4.2,
        "ranking_score": 0.458,
        "has_clash": 0.0,
        "chain_plddt": [0.78, 0.66],
        "chain_ptm": [0.64, 0.51],
        "chain_pair_iptm": [[0.0, 0.41], [0.41, 0.0]],
        "chain_pair_gpde": [[0.0, 5.1], [5.1, 0.0]],
    }
    conf1 = {
        "plddt": 86.2,
        "ptm": 0.77,
        "ptm_rna": 0.81,
        "iptm": 0.68,
        "gpde": 2.4,
        "ranking_score": 0.698,
        "has_clash": 0.0,
        "chain_plddt": [0.89, 0.80],
        "chain_ptm": [0.82, 0.71],
        "chain_pair_iptm": [[0.0, 0.69], [0.69, 0.0]],
        "chain_pair_gpde": [[0.0, 2.7], [2.7, 0.0]],
    }

    _write_synthetic_nucleo_sample(
        dump_dir=dump_dir,
        design_id="roundtrip_1",
        seed=101,
        sample_idx=0,
        structure=structure,
        chain_map=chain_map,
        rot_matrix=rot0,
        translation=trans0,
        atom_plddt_100=74.5,
        conf_json=conf0,
        use_o1p_alias=True,
        add_extra_hydrogens_and_oxt=True,
    )
    _write_synthetic_nucleo_sample(
        dump_dir=dump_dir,
        design_id="roundtrip_1",
        seed=101,
        sample_idx=1,
        structure=structure,
        chain_map=chain_map,
        rot_matrix=rot1,
        translation=trans1,
        atom_plddt_100=86.2,
        conf_json=conf1,
        use_o1p_alias=False,
        add_extra_hydrogens_and_oxt=True,
    )

    refold_struct, folded_coords, npz_dict, summary = parse_nucleo_outputs_to_boltzgen(
        design_id="roundtrip_1",
        feat=feat,
        chain_map=chain_map,
        nucleo_dump_dir=dump_dir,
        seed=101,
        num_samples=2,
        checkpoint_path="/fake/nucleo_post_casp.pt",
        model_name="nucleo_post_casp",
        runtime_sec=12.3,
    )

    # Best sample is index 1
    assert summary["best_sample_idx"] == 1
    assert summary["matched_resolved_atoms"] == len(structure.atoms)
    assert summary["total_resolved_atoms"] == len(structure.atoms)

    # Original BoltzGen chain IDs and residue numbering preserved in refold_struct & mmCIF
    assert [c["name"].item() for c in refold_struct.chains] == ["R", "P"]
    rna_res_slice = refold_struct.residues[
        refold_struct.chains[0]["res_idx"] : refold_struct.chains[0]["res_idx"]
        + refold_struct.chains[0]["res_num"]
    ]
    assert [int(r["res_idx"]) + 1 for r in rna_res_slice] == [10, 11, 15, 20]

    expected_s0 = (
        structure.coords["coords"].astype(np.float64) @ rot0.T + trans0
    ).astype(np.float32)
    expected_s1 = (
        structure.coords["coords"].astype(np.float64) @ rot1.T + trans1
    ).astype(np.float32)

    np.testing.assert_allclose(refold_struct.coords["coords"], expected_s1, atol=1e-3)
    np.testing.assert_allclose(refold_struct.atoms["coords"], expected_s1, atol=1e-3)
    np.testing.assert_allclose(refold_struct.atoms["bfactor"], 0.862, atol=1e-3)

    # Writing to mmCIF and re-reading preserves chains, numbering, and coords
    cif_text = to_mmcif(refold_struct)
    cif_out = tmp_path / "refold.cif"
    cif_out.write_text(cif_text, encoding="utf-8")
    reread = gemmi.read_structure(str(cif_out))[0]
    assert [ch.name for ch in reread] == ["R", "P"]
    assert [r.seqid.num for r in reread["R"]] == [10, 11, 15, 20]

    # Folded coords shape & exact padded layout
    n_real = len(structure.atoms)
    n_padded = feat["coords"].shape[-2]
    assert folded_coords.shape == (2, n_padded, 3)
    assert folded_coords.dtype == np.float32
    np.testing.assert_allclose(folded_coords[0, :n_real], expected_s0, atol=1e-3)
    np.testing.assert_allclose(folded_coords[1, :n_real], expected_s1, atol=1e-3)
    np.testing.assert_array_equal(folded_coords[:, n_real:], 0.0)
    np.testing.assert_array_equal(npz_dict["coords"], folded_coords)

    # Structural arrays carry leading batch dim (1, ...) matching FoldingWriter
    assert npz_dict["res_type"].shape == (1, *feat["res_type"].shape)
    assert npz_dict["input_coords"].shape == (1, 1, n_padded, 3)
    assert npz_dict["token_index"].shape == (1, *feat["token_index"].shape)
    assert npz_dict["atom_resolved_mask"].shape == (1, n_padded)
    assert npz_dict["atom_to_token"].shape == (1, *feat["atom_to_token"].shape)
    assert npz_dict["mol_type"].shape == (1, *feat["mol_type"].shape)
    assert npz_dict["backbone_mask"].shape == (1, n_padded)

    # Provenance & native Nucleo confidence keys
    assert str(npz_dict["folding_backend"]) == "nucleo"
    assert str(npz_dict["nucleo_checkpoint"]) == "/fake/nucleo_post_casp.pt"
    assert str(npz_dict["nucleo_model_name"]) == "nucleo_post_casp"
    assert int(npz_dict["nucleo_seed"]) == 101
    assert int(npz_dict["nucleo_num_samples"]) == 2
    assert float(npz_dict["nucleo_runtime_sec"]) == pytest.approx(12.3)

    np.testing.assert_allclose(npz_dict["nucleo_plddt"], [74.5, 86.2], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_ptm"], [0.61, 0.77], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_ptm_rna"], [0.65, 0.81], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_iptm"], [0.42, 0.68], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_gpde"], [4.2, 2.4], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_ranking_score"], [0.458, 0.698], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_has_clash"], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_design_plddt"], [0.66, 0.80], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_rna_plddt"], [0.78, 0.89], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_design_ptm"], [0.51, 0.71], atol=1e-5)
    np.testing.assert_allclose(npz_dict["nucleo_target_ptm"], [0.64, 0.82], atol=1e-5)
    np.testing.assert_allclose(
        npz_dict["nucleo_design_to_target_iptm"], [0.41, 0.69], atol=1e-5
    )
    np.testing.assert_allclose(
        npz_dict["nucleo_design_to_target_gpde"], [5.1, 2.7], atol=1e-5
    )

    # STRICT: Zero fabricated stock Boltz-2 PAE / iPTM confidence keys
    for stock_key in const.eval_keys_confidence:
        assert stock_key not in npz_dict, f"Unexpected fabricated Boltz-2 key: {stock_key}"

    # Verify BoltzGen's own get_true_coordinates computes ~0 RMSD on rigid transform
    from boltzgen.data.rmsd_computation import get_true_coordinates
    from boltzgen.task.predict.data_from_generated import collate

    batch = collate([feat])
    rmsd_out = get_true_coordinates(
        batch=batch,
        out={"sample_atom_coords": torch.from_numpy(npz_dict["coords"][1:2])},
        diffusion_samples=1,
        symmetry_correction=False,
        protein_lig_rmsd=True,
    )
    assert float(rmsd_out["rmsd"].item()) < 1e-2
    assert float(rmsd_out["rmsd_design"].item()) < 1e-2
    assert float(rmsd_out["rmsd_target"].item()) < 1e-2
    assert float(rmsd_out["target_aligned_rmsd_design"].item()) < 1e-2


def test_parse_nucleo_outputs_rejects_nan_and_missing_atoms(tmp_path: Path) -> None:
    feat = _make_rna_peptide_candidate(design_id="bad_out")
    cand = build_nucleo_input_for_candidate("bad_out", feat, tmp_path / "work")
    chain_map = cand["chain_map"]
    conf = {
        "plddt": 80.0,
        "ptm": 0.7,
        "ptm_rna": 0.7,
        "iptm": 0.6,
        "gpde": 3.0,
        "ranking_score": 0.62,
        "has_clash": 0.0,
        "chain_plddt": [0.8, 0.8],
        "chain_ptm": [0.7, 0.7],
        "chain_pair_iptm": [[0.0, 0.6], [0.6, 0.0]],
        "chain_pair_gpde": [[0.0, 3.0], [3.0, 0.0]],
    }

    # NaN coordinate rejection
    dump_nan = tmp_path / "dump_nan"
    _write_synthetic_nucleo_sample(
        dump_dir=dump_nan,
        design_id="bad_out",
        seed=101,
        sample_idx=0,
        structure=feat["str_gen"],
        chain_map=chain_map,
        rot_matrix=np.eye(3),
        translation=np.zeros(3),
        atom_plddt_100=80.0,
        conf_json=conf,
        inject_nan=True,
    )
    with pytest.raises(ValueError, match="Non-finite"):
        parse_nucleo_outputs_to_boltzgen(
            design_id="bad_out",
            feat=feat,
            chain_map=chain_map,
            nucleo_dump_dir=dump_nan,
            seed=101,
            num_samples=1,
            checkpoint_path="/fake/ckpt.pt",
            model_name="nucleo_post_casp",
            runtime_sec=1.0,
        )

    # Missing required backbone atom rejection
    dump_missing = tmp_path / "dump_missing"
    _write_synthetic_nucleo_sample(
        dump_dir=dump_missing,
        design_id="bad_out",
        seed=101,
        sample_idx=0,
        structure=feat["str_gen"],
        chain_map=chain_map,
        rot_matrix=np.eye(3),
        translation=np.zeros(3),
        atom_plddt_100=80.0,
        conf_json=conf,
        drop_atom=("B", 1, "CA"),
    )
    with pytest.raises(ValueError, match="failed to match"):
        parse_nucleo_outputs_to_boltzgen(
            design_id="bad_out",
            feat=feat,
            chain_map=chain_map,
            nucleo_dump_dir=dump_missing,
            seed=101,
            num_samples=1,
            checkpoint_path="/fake/ckpt.pt",
            model_name="nucleo_post_casp",
            runtime_sec=1.0,
        )


# ---------------------------------------------------------------------------
# NucleoFold.run() end-to-end mocked task tests
# ---------------------------------------------------------------------------


class _FakePredictSet:
    """Minimal stand-in for FromGeneratedDataset supporting getitem_from_paths."""

    def __init__(self, items: dict[str, dict[str, Any]], root: Path) -> None:
        self._items = items
        self.generated_paths = [root / f"{did}.cif" for did in items]
        self.metadata_paths = [root / f"{did}.npz" for did in items]
        self.native_paths = [root / f"{did}_native.cif" for did in items]

    def __getitem__(self, idx: int) -> dict[str, Any]:  # pragma: no cover
        raise AssertionError("NucleoFold must use getitem_from_paths, never __getitem__.")

    def getitem_from_paths(self, meta_path: Path, gen_path: Path, nat_path: Path) -> dict[str, Any]:
        return self._items[gen_path.stem]


def _setup_fake_nucleo_env(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    fake_py = tmp_path / "fake_nucleo_py"
    fake_py.write_text("#!/bin/sh\n")
    fake_repo = tmp_path / "fake_nucleo_repo"
    (fake_repo / "runner").mkdir(parents=True)
    (fake_repo / "runner" / "predict_rna.py").write_text("# fake\n")
    ckpt_dir = fake_repo / "release_data" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "nucleo_post_casp.pt"
    ckpt_path.write_bytes(b"fake-nucleo-weights-v1")
    return fake_py, fake_repo, ckpt_dir, ckpt_path


def test_nucleo_fold_task_batched_partial_success_and_skip_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_py, fake_repo, ckpt_dir, ckpt_path = _setup_fake_nucleo_env(tmp_path)
    design_dir = tmp_path / "designs"
    design_dir.mkdir()

    feat_ok = _make_rna_peptide_candidate(design_id="design_ok")
    feat_cyclic = _make_rna_peptide_candidate(design_id="design_cyclic", cyclic_flag=True)
    feat_err = _make_rna_peptide_candidate(design_id="design_nucleo_err")

    items = {
        "design_ok": feat_ok,
        "design_cyclic": feat_cyclic,
        "design_nucleo_err": feat_err,
    }
    datamodule = SimpleNamespace(predict_set=_FakePredictSet(items, design_dir))

    calls: list[list[str]] = []

    def _mock_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_sec: int):
        calls.append(cmd)
        assert Path(cwd) == fake_repo.resolve()
        assert env["LAYERNORM_TYPE"] == "openfold"

        input_json = Path(cmd[cmd.index("--input_json_path") + 1])
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        entries = json.loads(input_json.read_text(encoding="utf-8"))
        # Batched: valid candidates sent in a single call, cyclic rejected pre-subprocess
        assert [e["name"] for e in entries] == ["design_ok", "design_nucleo_err"]

        # Write prediction for design_ok
        chain_map_ok = validate_nucleo_candidate(feat_ok, feat_ok["str_gen"])["boltz_chains"]
        _write_synthetic_nucleo_sample(
            dump_dir=dump_dir,
            design_id="design_ok",
            seed=101,
            sample_idx=0,
            structure=feat_ok["str_gen"],
            chain_map=chain_map_ok,
            rot_matrix=np.eye(3),
            translation=np.array([1.0, 2.0, 3.0]),
            atom_plddt_100=84.0,
            conf_json={
                "plddt": 84.0,
                "ptm": 0.75,
                "ptm_rna": 0.79,
                "iptm": 0.63,
                "gpde": 2.9,
                "ranking_score": 0.654,
                "has_clash": 0.0,
                "chain_plddt": [0.87, 0.78],
                "chain_ptm": [0.78, 0.69],
                "chain_pair_iptm": [[0.0, 0.64], [0.64, 0.0]],
                "chain_pair_gpde": [[0.0, 3.1], [3.1, 0.0]],
            },
        )
        # Write Nucleo ERR log for design_nucleo_err
        err_dir = dump_dir / "ERR"
        err_dir.mkdir(parents=True, exist_ok=True)
        (err_dir / "design_nucleo_err.txt").write_text("CUDA OOM on sample\n", encoding="utf-8")

        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="[Rank 0] design_ok succeeded. Forward time: 4.2s. Results: dump\n",
            stderr="",
        )

    monkeypatch.setattr("boltzgen.task.nucleo.task.run_nucleo_subprocess", _mock_subprocess)

    task = NucleoFold(
        data=datamodule,  # type: ignore[arg-type]
        design_dir=str(design_dir),
        output=str(design_dir),
        nucleo_repo=str(fake_repo),
        nucleo_python=str(fake_py),
        checkpoint_dir=str(ckpt_dir),
        model_name="nucleo_post_casp",
        seed=101,
        num_samples=1,
        use_msa=False,
        use_target_template=True,
        skip_existing=False,
    )
    task.run()

    assert len(calls) == 1

    # Outputs created atomically for design_ok
    refold_cif = design_dir / const.refold_cif_dirname / "design_ok.cif"
    fold_npz = design_dir / const.folding_dirname / "design_ok.npz"
    manifest_path = design_dir / const.folding_dirname / "nucleo_run_manifest.json"
    assert refold_cif.is_file()
    assert fold_npz.is_file()
    assert manifest_path.is_file()

    with np.load(fold_npz) as loaded:
        assert str(loaded["folding_backend"]) == "nucleo"
        assert float(loaded["nucleo_runtime_sec"]) == pytest.approx(4.2)
        assert float(loaded["nucleo_design_to_target_iptm"][0]) == pytest.approx(0.64)
        for stock_key in const.eval_keys_confidence:
            assert stock_key not in loaded

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["checkpoint_path"] == str(ckpt_path.resolve())
    assert manifest["checkpoint_sha256"] == file_sha256(ckpt_path)
    assert manifest["seed"] == 101
    assert manifest["num_samples"] == 1
    assert manifest["succeeded_design_ids"] == ["design_ok"]
    assert set(manifest["failed_design_ids"].keys()) == {"design_cyclic", "design_nucleo_err"}
    assert "UnsupportedChemistryError" in manifest["failed_design_ids"]["design_cyclic"]
    assert "CUDA OOM on sample" in manifest["failed_design_ids"]["design_nucleo_err"]
    assert len(manifest["unavoidable_differences"]) >= 1

    # Re-run with skip_existing=True on only design_ok -> subprocess NOT called
    dm_existing = SimpleNamespace(
        predict_set=_FakePredictSet({"design_ok": feat_ok}, design_dir)
    )
    task_skip = NucleoFold(
        data=dm_existing,  # type: ignore[arg-type]
        design_dir=str(design_dir),
        output=str(design_dir),
        nucleo_repo=str(fake_repo),
        nucleo_python=str(fake_py),
        checkpoint_dir=str(ckpt_dir),
        skip_existing=True,
    )
    task_skip.run()
    assert len(calls) == 1


def test_nucleo_fold_task_raises_when_all_designs_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_py, fake_repo, ckpt_dir, _ = _setup_fake_nucleo_env(tmp_path)
    design_dir = tmp_path / "designs_fail"
    design_dir.mkdir()

    feat_cyclic = _make_rna_peptide_candidate(design_id="only_cyclic", cyclic_flag=True)
    datamodule = SimpleNamespace(
        predict_set=_FakePredictSet({"only_cyclic": feat_cyclic}, design_dir)
    )

    def _never_called(*args: Any, **kwargs: Any):  # pragma: no cover
        raise AssertionError("Subprocess should not be called when zero valid inputs remain.")

    monkeypatch.setattr("boltzgen.task.nucleo.task.run_nucleo_subprocess", _never_called)

    task = NucleoFold(
        data=datamodule,  # type: ignore[arg-type]
        design_dir=str(design_dir),
        output=str(design_dir),
        nucleo_repo=str(fake_repo),
        nucleo_python=str(fake_py),
        checkpoint_dir=str(ckpt_dir),
    )
    with pytest.raises(RuntimeError, match="only_cyclic"):
        task.run()

    manifest_path = design_dir / const.folding_dirname / "nucleo_run_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["succeeded_design_ids"] == []
    assert "only_cyclic" in manifest["failed_design_ids"]
