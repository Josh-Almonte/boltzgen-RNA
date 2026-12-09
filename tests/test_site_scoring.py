"""Regression and edge-case tests for site-aware RNA-peptide refolding metrics."""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pytest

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
)
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.analyze.site_scoring import (
    DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    PEPTIDE_BACKBONE_ATOMS,
    RNA_ALIGNMENT_ATOMS,
    SITE_METRIC_KEYS,
    apply_rigid_transform,
    compute_refolded_site_metrics_from_cifs,
    compute_refolded_site_metrics_from_structures,
    kabsch_align,
    parse_site_residues_spec,
)

# Relative local offsets (in Å) for synthetic RNA and peptide residues with
# non-collinear 3D geometry.
_RNA_LOCAL_OFFSETS: dict[str, np.ndarray] = {
    "P": np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "O5'": np.array([1.2, 0.4, 0.2], dtype=np.float64),
    "C5'": np.array([2.2, 0.9, -0.3], dtype=np.float64),
    "C4'": np.array([3.1, 0.2, -1.0], dtype=np.float64),
    "C3'": np.array([3.8, -0.8, -0.2], dtype=np.float64),
    "O3'": np.array([4.6, -1.5, -0.9], dtype=np.float64),
    "C1'": np.array([2.5, -0.6, -2.1], dtype=np.float64),
    "N9": np.array([1.8, -1.5, -2.9], dtype=np.float64),
}

_PEPTIDE_LOCAL_OFFSETS: dict[str, np.ndarray] = {
    "N": np.array([0.0, 0.0, 0.0], dtype=np.float64),
    "CA": np.array([1.45, 0.1, 0.2], dtype=np.float64),
    "C": np.array([2.1, 1.35, -0.2], dtype=np.float64),
    "O": np.array([1.6, 2.4, -0.5], dtype=np.float64),
    "CB": np.array([1.9, -0.9, 1.2], dtype=np.float64),
}


def _euler_rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Build a proper 3D rotation matrix R = Rz(gamma) @ Ry(beta) @ Rx(alpha)."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rz = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz @ ry @ rx
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-12)
    return rot


def _build_structure(
    chain_specs: list[dict],
) -> Structure:
    """Build a valid BoltzGen ``Structure`` from chain/residue/atom dictionaries.

    Each item in ``chain_specs`` has:
      - ``name``: str
      - ``mol_type``: int (from ``const.chain_type_ids``)
      - ``residues``: list of dicts with keys:
          ``name`` (str), ``res_num`` (1-based int), ``atoms`` (dict[str, np.ndarray]),
          optional ``is_present`` (bool, default True),
          optional ``is_standard`` (bool, default True),
          optional ``missing_atoms`` (set[str], default empty)
    """
    atom_rows: list[tuple] = []
    coord_rows: list[tuple] = []
    res_rows: list[tuple] = []
    chain_rows: list[tuple] = []

    atom_cursor = 0
    res_cursor = 0

    for asym_id, cspec in enumerate(chain_specs):
        chain_name = cspec["name"]
        mol_type = int(cspec["mol_type"])
        chain_atom_start = atom_cursor
        chain_res_start = res_cursor

        for rspec in cspec["residues"]:
            res_name = rspec["name"]
            res_idx_zero_based = int(rspec["res_num"]) - 1
            res_is_present = bool(rspec.get("is_present", True))
            is_standard = bool(rspec.get("is_standard", True))
            missing_atoms = set(rspec.get("missing_atoms", ()))
            atoms_dict: dict[str, np.ndarray] = rspec["atoms"]

            res_atom_start = atom_cursor
            for aname, xyz in atoms_dict.items():
                a_present = res_is_present and (aname not in missing_atoms)
                coord32 = np.asarray(xyz, dtype=np.float32)
                atom_rows.append((aname, coord32, a_present, 1.0, 1.0))
                coord_rows.append((coord32,))
                atom_cursor += 1

            atom_num = atom_cursor - res_atom_start
            res_type = const.token_ids.get(res_name, const.token_ids["UNK"])
            res_rows.append(
                (
                    res_name,
                    res_type,
                    res_idx_zero_based,
                    res_atom_start,
                    atom_num,
                    res_atom_start,
                    res_atom_start,
                    is_standard,
                    res_is_present,
                )
            )
            res_cursor += 1

        chain_rows.append(
            (
                chain_name,
                mol_type,
                asym_id,
                0,
                asym_id,
                chain_atom_start,
                atom_cursor - chain_atom_start,
                chain_res_start,
                res_cursor - chain_res_start,
                0,
                0,
            )
        )

    atoms = np.array(atom_rows, dtype=Atom)
    coords = np.array(coord_rows, dtype=Coords)
    residues = np.array(res_rows, dtype=Residue)
    chains = np.array(chain_rows, dtype=Chain)
    bonds = np.empty((0,), dtype=Bond)
    interfaces = np.empty((0,), dtype=Interface)
    mask = np.ones((len(chains),), dtype=bool)
    ensemble = np.array([(0, len(atoms))], dtype=Ensemble)

    return Structure(
        atoms=atoms,
        bonds=bonds,
        residues=residues,
        chains=chains,
        interfaces=interfaces,
        mask=mask,
        coords=coords,
        ensemble=ensemble,
    )


def _transform_structure(
    structure: Structure,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Structure:
    """Return a copy of ``structure`` with all coordinates rigidly transformed."""
    atoms = structure.atoms.copy()
    coords = structure.coords.copy()
    transformed = apply_rigid_transform(
        coords["coords"].astype(np.float64), rotation, translation
    ).astype(np.float32)
    coords["coords"] = transformed
    atoms["coords"] = transformed
    return Structure(
        atoms=atoms,
        bonds=structure.bonds.copy(),
        residues=structure.residues.copy(),
        chains=structure.chains.copy(),
        interfaces=structure.interfaces.copy(),
        mask=structure.mask.copy(),
        coords=coords,
        ensemble=structure.ensemble.copy(),
    )


def _make_two_surface_rna_peptide_specs(
    *,
    rna_res_nums: list[int] = (1, 2, 3, 4, 5, 6),
    peptide_shift: np.ndarray | None = None,
    peptide_rotation: np.ndarray | None = None,
    missing_rna_res_nums: set[int] | None = None,
    extra_rna_jitter: np.ndarray | None = None,
) -> list[dict]:
    """Build RNA with two well-separated surfaces (3 nt each) + 4-aa peptide.

    Surface A (first 3 RNA nucleotides) sits near x in [0, 8], y ~ 0.
    Surface B (last 3 RNA nucleotides) sits near x in [0, 8], y ~ 28.
    By default the peptide docks directly against Surface A (distance ~3.2 Å)
    and > 20 Å away from Surface B.
    """
    assert len(rna_res_nums) == 6
    missing_set = set(missing_rna_res_nums or ())

    surface_a_origins = [
        np.array([0.0, 0.0, 0.0]),
        np.array([4.0, 1.0, 3.0]),
        np.array([8.0, -0.5, 6.0]),
    ]
    surface_b_origins = [
        np.array([0.0, 28.0, 0.0]),
        np.array([4.0, 29.0, 3.0]),
        np.array([8.0, 27.5, 6.0]),
    ]
    rna_origins = surface_a_origins + surface_b_origins
    rna_names = ["A", "G", "C", "U", "A", "G"]

    rna_residues = []
    for idx, (rnum, rname, origin) in enumerate(
        zip(rna_res_nums, rna_names, rna_origins)
    ):
        atoms = {}
        for aname, offset in _RNA_LOCAL_OFFSETS.items():
            pos = origin + offset
            if extra_rna_jitter is not None:
                pos = pos + extra_rna_jitter[idx]
            atoms[aname] = pos
        rna_residues.append(
            {
                "name": rname,
                "res_num": rnum,
                "atoms": atoms,
                "is_present": rnum not in missing_set,
            }
        )

    # Peptide positioned ~3.2 Å from Surface A RNA residues (contacting all 3).
    pep_origins = [
        np.array([0.0, -3.4, 0.2]),
        np.array([3.6, -2.5, 2.8]),
        np.array([7.4, -3.7, 5.7]),
        np.array([10.5, -5.0, 8.0]),
    ]
    pep_names = ["ALA", "VAL", "LEU", "SER"]

    rot = np.eye(3) if peptide_rotation is None else peptide_rotation
    shift = np.zeros(3) if peptide_shift is None else peptide_shift

    # Rotate peptide rigidly around its own centroid if requested, then shift.
    all_pep_pts = np.stack(
        [
            origin + offset
            for origin in pep_origins
            for offset in _PEPTIDE_LOCAL_OFFSETS.values()
        ],
        axis=0,
    )
    pep_center = all_pep_pts.mean(axis=0)

    pep_residues = []
    for i, (pname, origin) in enumerate(zip(pep_names, pep_origins), start=1):
        atoms = {}
        for aname, offset in _PEPTIDE_LOCAL_OFFSETS.items():
            pos = origin + offset
            pos = (pos - pep_center) @ rot.T + pep_center + shift
            atoms[aname] = pos
        pep_residues.append({"name": pname, "res_num": i, "atoms": atoms})

    return [
        {
            "name": "R",
            "mol_type": const.chain_type_ids["RNA"],
            "residues": rna_residues,
        },
        {
            "name": "P",
            "mol_type": const.chain_type_ids["PROTEIN"],
            "residues": pep_residues,
        },
    ]


def _write_gemmi_cif(
    path: Path,
    chain_specs: list[dict],
    *,
    include_entities: bool = True,
) -> None:
    """Write a minimal mmCIF with arbitrary residue numbering and explicit elements."""
    st = gemmi.Structure()
    st.name = "synthetic"
    try:
        model = gemmi.Model(1)
    except TypeError:
        model = gemmi.Model("1")

    for ent_idx, cspec in enumerate(chain_specs, start=1):
        ent_id = str(ent_idx)
        if include_entities:
            ent = gemmi.Entity(ent_id)
            mol_type = int(cspec["mol_type"])
            if mol_type == const.chain_type_ids["RNA"]:
                ent.entity_type = gemmi.EntityType.Polymer
                ent.polymer_type = gemmi.PolymerType.Rna
            elif mol_type == const.chain_type_ids["PROTEIN"]:
                ent.entity_type = gemmi.EntityType.Polymer
                ent.polymer_type = gemmi.PolymerType.PeptideL
            else:
                ent.entity_type = gemmi.EntityType.NonPolymer
            ent.full_sequence = [r["name"] for r in cspec["residues"]]
            st.entities.append(ent)

        chain = gemmi.Chain(cspec["name"])
        for label_i, rspec in enumerate(cspec["residues"], start=1):
            if not rspec.get("is_present", True):
                continue
            res = gemmi.Residue()
            res.name = rspec["name"]
            res.seqid = gemmi.SeqId(int(rspec["res_num"]), " ")
            res.label_seq = label_i
            res.subchain = cspec["name"]
            if include_entities:
                res.entity_id = ent_id
            elem_overrides: dict[str, str] = rspec.get("elements", {})
            for aname, xyz in rspec["atoms"].items():
                atom = gemmi.Atom()
                atom.name = aname
                atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                atom.occ = 1.0
                atom.b_iso = 20.0
                elem_sym = elem_overrides.get(aname)
                if elem_sym is None:
                    # Simple deterministic element inference for test atoms
                    first = aname.lstrip("0123456789")[0].upper()
                    elem_sym = first
                atom.element = gemmi.Element(elem_sym)
                res.add_atom(atom)
            chain.add_residue(res)
        model.add_chain(chain)

    st.add_model(model)
    path.write_text(st.make_mmcif_document().as_string())


# ---------------------------------------------------------------------------
# Test 1: Surface move detection (RNA + peptide internal RMSDs = 0)
# ---------------------------------------------------------------------------


def test_surface_move_detected_without_peptide_refitting(tmp_path: Path) -> None:
    """Moving a rigid peptide to a different RNA surface must drop site scores
    and yield a large RNA-aligned peptide backbone RMSD even though internal
    RNA RMSD == 0 and internal peptide RMSD == 0.
    """
    design_specs = _make_two_surface_rna_peptide_specs()
    # Rigidly move ONLY the peptide by +28 Å along Y so it docks onto Surface B
    # (RNA residues 4, 5, 6) with zero internal deformation of RNA or peptide.
    moved_specs = _make_two_surface_rna_peptide_specs(
        peptide_shift=np.array([0.0, 28.0, 0.0]),
        peptide_rotation=_euler_rotation_matrix(0.25, -0.35, 0.4),
    )

    design_struct = _build_structure(design_specs)
    same_refold_struct = _build_structure(design_specs)
    moved_refold_struct = _build_structure(moved_specs)

    design_mask = np.array([False] * 6 + [True] * 4, dtype=bool)
    binding_type = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    # Sanity check: internal peptide-to-peptide Kabsch RMSD is indeed 0.0.
    pep_design_coords = np.stack(
        [
            xyz
            for r in design_specs[1]["residues"]
            for aname, xyz in r["atoms"].items()
            if aname in PEPTIDE_BACKBONE_ATOMS
        ],
        axis=0,
    )
    pep_moved_coords = np.stack(
        [
            xyz
            for r in moved_specs[1]["residues"]
            for aname, xyz in r["atoms"].items()
            if aname in PEPTIDE_BACKBONE_ATOMS
        ],
        axis=0,
    )
    r_pep, t_pep = kabsch_align(pep_moved_coords, pep_design_coords)
    internal_pep_rmsd = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (apply_rigid_transform(pep_moved_coords, r_pep, t_pep) - pep_design_coords)
                    ** 2,
                    axis=-1,
                )
            )
        )
    )
    assert internal_pep_rmsd == pytest.approx(0.0, abs=1e-10)

    # On-site identical refold
    on_site = compute_refolded_site_metrics_from_structures(
        design_struct,
        same_refold_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert tuple(on_site.keys()) == SITE_METRIC_KEYS
    assert on_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-6)
    assert on_site["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert on_site["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert on_site["refolded_site_contact_precision"] == pytest.approx(1.0)
    assert on_site["refolded_site_contact_count"] == 3
    assert on_site["refolded_rna_contact_count"] == 3
    assert on_site["refolded_site_specified_count"] == 3
    assert on_site["refolded_site_resolved_count"] == 3
    assert on_site["refolded_rna_align_atom_count"] == 6 * len(RNA_ALIGNMENT_ATOMS)
    assert on_site["refolded_peptide_bb_atom_count"] == 4 * len(PEPTIDE_BACKBONE_ATOMS)
    assert on_site["refolded_site_contact_cutoff_angstrom"] == DEFAULT_CONTACT_CUTOFF_ANGSTROM

    # Off-site moved refold (same internal geometries!)
    off_site = compute_refolded_site_metrics_from_structures(
        design_struct,
        moved_refold_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert off_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-6)
    assert off_site["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert off_site["refolded_site_contact_precision"] == pytest.approx(0.0)
    assert off_site["refolded_site_contact_count"] == 0
    assert off_site["refolded_rna_contact_count"] >= 2
    assert off_site["refolded_rna_aligned_peptide_bb_rmsd"] > 20.0

    # Verify identical behavior via mmCIF path as well.
    design_cif = tmp_path / "design.cif"
    moved_cif = tmp_path / "moved.cif"
    design_cif.write_text(to_mmcif(design_struct))
    moved_cif.write_text(to_mmcif(moved_refold_struct))

    cif_off_site = compute_refolded_site_metrics_from_cifs(
        design_cif,
        moved_cif,
        site_residues=parse_site_residues_spec("R:1-3"),
    )
    assert cif_off_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-3)
    assert cif_off_site["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert cif_off_site["refolded_site_contact_precision"] == pytest.approx(0.0)
    assert cif_off_site["refolded_rna_aligned_peptide_bb_rmsd"] > 20.0
    assert cif_off_site["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        off_site["refolded_rna_aligned_peptide_bb_rmsd"], abs=1e-2
    )


# ---------------------------------------------------------------------------
# Test 2: Whole-complex rigid transformation invariance
# ---------------------------------------------------------------------------


def test_whole_complex_rigid_transform_invariance() -> None:
    """Rotating and translating the entire refolded complex leaves every site
    metric strictly invariant, both for exact and perturbed refolds.
    """
    design_specs = _make_two_surface_rna_peptide_specs()
    rng = np.random.default_rng(42)
    rna_jitter = rng.normal(scale=0.3, size=(6, 3))
    perturbed_specs = _make_two_surface_rna_peptide_specs(
        peptide_shift=np.array([1.2, -0.8, 0.5]),
        peptide_rotation=_euler_rotation_matrix(0.15, -0.1, 0.2),
        extra_rna_jitter=rna_jitter,
    )

    design_struct = _build_structure(design_specs)
    exact_refold = _build_structure(design_specs)
    perturbed_refold = _build_structure(perturbed_specs)

    rot = _euler_rotation_matrix(0.73, -1.12, 2.05)
    trans = np.array([123.4, -56.7, 89.1], dtype=np.float64)

    exact_transformed = _transform_structure(exact_refold, rot, trans)
    perturbed_transformed = _transform_structure(perturbed_refold, rot, trans)

    design_mask = np.array([False] * 6 + [True] * 4, dtype=bool)
    binding_type = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    m_exact_0 = compute_refolded_site_metrics_from_structures(
        design_struct, exact_refold, design_mask=design_mask, binding_type=binding_type
    )
    m_exact_1 = compute_refolded_site_metrics_from_structures(
        design_struct,
        exact_transformed,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert m_exact_1["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert m_exact_1["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.0, abs=1e-4
    )
    for key in SITE_METRIC_KEYS:
        assert m_exact_1[key] == pytest.approx(m_exact_0[key], abs=1e-4)

    m_pert_0 = compute_refolded_site_metrics_from_structures(
        design_struct,
        perturbed_refold,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    m_pert_1 = compute_refolded_site_metrics_from_structures(
        design_struct,
        perturbed_transformed,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert m_pert_0["refolded_rna_align_rmsd"] > 0.05
    assert m_pert_0["refolded_rna_aligned_peptide_bb_rmsd"] > 1.0
    for key in SITE_METRIC_KEYS:
        assert m_pert_1[key] == pytest.approx(m_pert_0[key], abs=1e-4)


# ---------------------------------------------------------------------------
# Test 3: Nonconsecutive RNA residue numbers
# ---------------------------------------------------------------------------


def test_nonconsecutive_rna_residue_numbers_cif_and_structure(tmp_path: Path) -> None:
    """Support arbitrary nonconsecutive RNA residue numbers (gaps + offsets)."""
    # Surface A = (25, 26, 102), Surface B = (10, 11, 103)
    rna_res_nums = [25, 26, 102, 10, 11, 103]
    site_spec = "R:25-26,R:102"
    site_set = parse_site_residues_spec(site_spec)
    assert site_set == {("R", 25), ("R", 26), ("R", 102)}

    design_specs = _make_two_surface_rna_peptide_specs(rna_res_nums=rna_res_nums)
    moved_specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=rna_res_nums,
        peptide_shift=np.array([0.0, 28.0, 0.0]),
    )

    design_cif = tmp_path / "nonconsec_design.cif"
    same_cif = tmp_path / "nonconsec_same.cif"
    moved_cif = tmp_path / "nonconsec_moved.cif"
    _write_gemmi_cif(design_cif, design_specs)
    _write_gemmi_cif(same_cif, design_specs)
    _write_gemmi_cif(moved_cif, moved_specs)

    on_site = compute_refolded_site_metrics_from_cifs(
        design_cif, same_cif, site_residues=site_set
    )
    assert on_site["refolded_site_specified_count"] == 3
    assert on_site["refolded_site_resolved_count"] == 3
    assert on_site["refolded_site_contact_count"] == 3
    assert on_site["refolded_rna_contact_count"] == 3
    assert on_site["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert on_site["refolded_site_contact_precision"] == pytest.approx(1.0)
    assert on_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert on_site["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.0, abs=1e-4
    )

    off_site = compute_refolded_site_metrics_from_cifs(
        design_cif, moved_cif, site_residues=site_set
    )
    assert off_site["refolded_site_specified_count"] == 3
    assert off_site["refolded_site_resolved_count"] == 3
    assert off_site["refolded_site_contact_count"] == 0
    assert off_site["refolded_rna_contact_count"] == 3
    assert off_site["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert off_site["refolded_site_contact_precision"] == pytest.approx(0.0)
    assert off_site["refolded_rna_aligned_peptide_bb_rmsd"] > 25.0

    # Also verify Structure path preserves nonconsecutive res_idx + 1 keys.
    design_struct = _build_structure(design_specs)
    moved_struct = _build_structure(moved_specs)
    design_mask = np.array([False] * 6 + [True] * 4, dtype=bool)
    struct_off_site = compute_refolded_site_metrics_from_structures(
        design_struct,
        moved_struct,
        design_mask=design_mask,
        site_residues=site_set,
    )
    assert struct_off_site["refolded_site_contact_count"] == 0
    assert struct_off_site["refolded_rna_contact_count"] == 3
    assert struct_off_site["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        off_site["refolded_rna_aligned_peptide_bb_rmsd"], abs=1e-2
    )


# ---------------------------------------------------------------------------
# Test 4: Edge cases (zero-contact, missing site residue, cutoff boundary,
# hydrogen exclusion, Kabsch reflection guard, spec parser, fallback align)
# ---------------------------------------------------------------------------


def test_zero_contact_and_unspecified_site_behavior() -> None:
    """Zero-contact precision is 0.0 when site is specified, NaN when unspecified."""
    design_specs = _make_two_surface_rna_peptide_specs()
    far_specs = _make_two_surface_rna_peptide_specs(
        peptide_shift=np.array([0.0, -80.0, 0.0])
    )
    design_struct = _build_structure(design_specs)
    far_struct = _build_structure(far_specs)

    design_mask = np.array([False] * 6 + [True] * 4, dtype=bool)
    binding_type = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    # Specified site, zero contacts -> fraction = 0.0, precision = 0.0
    m_zero = compute_refolded_site_metrics_from_structures(
        design_struct,
        far_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert m_zero["refolded_rna_contact_count"] == 0
    assert m_zero["refolded_site_contact_count"] == 0
    assert m_zero["refolded_site_specified_count"] == 3
    assert m_zero["refolded_site_resolved_count"] == 3
    assert m_zero["refolded_site_rna_contact_fraction"] == 0.0
    assert m_zero["refolded_site_contact_precision"] == 0.0
    assert not math.isnan(m_zero["refolded_site_contact_precision"])

    # Unspecified site (no binding_type, no site_residues) -> NaN for both
    m_unspec_zero = compute_refolded_site_metrics_from_structures(
        design_struct,
        far_struct,
        design_mask=design_mask,
        binding_type=np.zeros(10, dtype=np.int64),
    )
    assert m_unspec_zero["refolded_site_specified_count"] == 0
    assert math.isnan(m_unspec_zero["refolded_site_rna_contact_fraction"])
    assert math.isnan(m_unspec_zero["refolded_site_contact_precision"])

    # Unspecified site with active RNA contacts -> still NaN (no site defined)
    m_unspec_contact = compute_refolded_site_metrics_from_structures(
        design_struct,
        design_struct,
        design_mask=design_mask,
        binding_type=None,
    )
    assert m_unspec_contact["refolded_rna_contact_count"] == 3
    assert m_unspec_contact["refolded_site_specified_count"] == 0
    assert math.isnan(m_unspec_contact["refolded_site_rna_contact_fraction"])
    assert math.isnan(m_unspec_contact["refolded_site_contact_precision"])


def test_missing_site_residue_stays_in_denominator() -> None:
    """An unresolved specified site nucleotide stays in the denominator so
    missing residues cannot artificially inflate recall.
    """
    design_specs = _make_two_surface_rna_peptide_specs()
    # Mark site residue 2 as unresolved in the refolded complex.
    refold_specs = _make_two_surface_rna_peptide_specs(missing_rna_res_nums={2})

    design_struct = _build_structure(design_specs)
    refold_struct = _build_structure(refold_specs)
    design_mask = np.array([False] * 6 + [True] * 4, dtype=bool)
    binding_type = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)

    metrics = compute_refolded_site_metrics_from_structures(
        design_struct,
        refold_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert metrics["refolded_site_specified_count"] == 3
    assert metrics["refolded_site_resolved_count"] == 2
    assert metrics["refolded_site_contact_count"] == 2
    assert metrics["refolded_rna_contact_count"] == 2
    assert metrics["refolded_site_rna_contact_fraction"] == pytest.approx(2.0 / 3.0)
    assert metrics["refolded_site_contact_precision"] == pytest.approx(1.0)
    assert metrics["refolded_rna_align_atom_count"] == 5 * len(RNA_ALIGNMENT_ATOMS)


def test_contact_cutoff_boundary_inclusive_and_hydrogen_exclusion(
    tmp_path: Path,
) -> None:
    """Verify <= 5.0 Å boundary is inclusive, > 5.0 Å is excluded, and H/D/HG
    hydrogens never count as contacts in either Structure or mmCIF scoring.
    """

    def _single_pair_specs(heavy_dist: float, h_dist: float) -> list[dict]:
        return [
            {
                "name": "R",
                "mol_type": const.chain_type_ids["RNA"],
                "residues": [
                    {
                        "name": "A",
                        "res_num": 1,
                        "atoms": {
                            "P": np.array([0.0, 0.0, 0.0]),
                            "O5'": np.array([0.0, 2.0, 0.0]),
                            "C5'": np.array([0.0, 0.0, 2.0]),
                        },
                        "elements": {"P": "P", "O5'": "O", "C5'": "C"},
                    }
                ],
            },
            {
                "name": "P",
                "mol_type": const.chain_type_ids["PROTEIN"],
                "residues": [
                    {
                        "name": "CYS",
                        "res_num": 1,
                        "atoms": {
                            "N": np.array([heavy_dist, 0.0, 0.0]),
                            "CA": np.array([heavy_dist + 1.5, 0.0, 0.0]),
                            "C": np.array([heavy_dist + 2.5, 1.0, 0.0]),
                            "O": np.array([heavy_dist + 2.5, 2.2, 0.0]),
                            # Hydrogens (including CYS HG gamma hydrogen & deuterium D)
                            "H": np.array([h_dist, 0.0, 0.0]),
                            "HG": np.array([h_dist, 0.1, 0.0]),
                            "D": np.array([h_dist, -0.1, 0.0]),
                        },
                        "elements": {
                            "N": "N",
                            "CA": "C",
                            "C": "C",
                            "O": "O",
                            "H": "H",
                            "HG": "H",
                            "D": "D",
                        },
                    }
                ],
            },
        ]

    design_mask = np.array([False, True], dtype=bool)
    binding_type = np.array([1, 0], dtype=np.int64)

    # Exactly 5.0 Å -> INCLUSIVE contact
    exact_struct = _build_structure(_single_pair_specs(heavy_dist=5.0, h_dist=1.5))
    m_exact = compute_refolded_site_metrics_from_structures(
        exact_struct,
        exact_struct,
        design_mask=design_mask,
        binding_type=binding_type,
        contact_cutoff=5.0,
    )
    assert m_exact["refolded_rna_contact_count"] == 1
    assert m_exact["refolded_site_contact_count"] == 1
    assert m_exact["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)

    # Just above 5.0 Å (5.001 Å) with H, HG, D at 1.5 Å -> NO contact
    over_specs = _single_pair_specs(heavy_dist=5.001, h_dist=1.5)
    over_struct = _build_structure(over_specs)
    m_over = compute_refolded_site_metrics_from_structures(
        over_struct,
        over_struct,
        design_mask=design_mask,
        binding_type=binding_type,
        contact_cutoff=5.0,
    )
    assert m_over["refolded_rna_contact_count"] == 0
    assert m_over["refolded_site_contact_count"] == 0
    assert m_over["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert m_over["refolded_site_contact_precision"] == pytest.approx(0.0)

    # Same hydrogen-exclusion check via mmCIF path
    over_cif = tmp_path / "over_h.cif"
    _write_gemmi_cif(over_cif, over_specs)
    m_over_cif = compute_refolded_site_metrics_from_cifs(
        over_cif,
        over_cif,
        site_residues={("R", 1)},
        contact_cutoff=5.0,
    )
    assert m_over_cif["refolded_rna_contact_count"] == 0
    assert m_over_cif["refolded_site_contact_count"] == 0

    # Custom cutoff 6.0 Å captures the 5.001 Å heavy-atom contact
    m_custom = compute_refolded_site_metrics_from_cifs(
        over_cif,
        over_cif,
        site_residues={("R", 1)},
        contact_cutoff=6.0,
    )
    assert m_custom["refolded_rna_contact_count"] == 1
    assert m_custom["refolded_site_contact_cutoff_angstrom"] == 6.0


def test_kabsch_reflection_guard_collinearity_and_errors() -> None:
    """Kabsch alignment never produces a reflection (det == +1 always) and
    validates input shapes/counts cleanly.
    """
    # Chiral asymmetric 3D tetrahedron
    chiral = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, 3.0, 0.0],
            [0.7, 0.8, 4.0],
        ],
        dtype=np.float64,
    )
    mirrored = chiral.copy()
    mirrored[:, 2] *= -1.0  # Improper reflection (det == -1)

    rot, trans = kabsch_align(chiral, mirrored)
    assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    aligned = apply_rigid_transform(chiral, rot, trans)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - mirrored) ** 2, axis=-1))))
    # A proper rotation cannot achieve 0 RMSD on a mirror-reflected chiral shape
    assert rmsd > 0.5

    # Collinear points: still proper rotation with det == +1 and ~0 RMSD
    line_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    line_b = np.array([[5.0, 1.0, 2.0], [5.0, 2.0, 2.0], [5.0, 4.0, 2.0]])
    rot_c, trans_c = kabsch_align(line_a, line_b)
    assert float(np.linalg.det(rot_c)) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(apply_rigid_transform(line_a, rot_c, trans_c), line_b, atol=1e-10)

    # Fewer than 3 points raises ValueError
    with pytest.raises(ValueError, match="at least 3"):
        kabsch_align(chiral[:2], mirrored[:2])

    # Mismatched shapes raises ValueError
    with pytest.raises(ValueError, match="identical shapes"):
        kabsch_align(chiral, mirrored[:3])


def test_parse_site_residues_spec_valid_and_invalid() -> None:
    """Test all accepted formats and malformed error handling."""
    assert parse_site_residues_spec(None) == set()
    assert parse_site_residues_spec("") == set()
    assert parse_site_residues_spec("   ") == set()

    assert parse_site_residues_spec("A:260-262,A:305; B:12-14") == {
        ("A", 260),
        ("A", 261),
        ("A", 262),
        ("A", 305),
        ("B", 12),
        ("B", 13),
        ("B", 14),
    }
    assert parse_site_residues_spec(["A:260-261", "A:305"]) == {
        ("A", 260),
        ("A", 261),
        ("A", 305),
    }
    assert parse_site_residues_spec({"A": [260, 261], "B": [12]}) == {
        ("A", 260),
        ("A", 261),
        ("B", 12),
    }
    original = {("R", 25), ("R", 102)}
    parsed_set = parse_site_residues_spec(original)
    assert parsed_set == original
    assert parsed_set is not original

    for bad in [
        "A:10-5",
        "A:abc",
        "A:10-xyz",
        "A:",
        ":10",
        "10",
        "A:10:20",
        "A:10-12-14",
        "A:10.5",
        {"A": [True]},
        {"": [10]},
        [123],
        123,
    ]:
        with pytest.raises(ValueError):
            parse_site_residues_spec(bad)  # type: ignore[arg-type]


def test_rna_alignment_fallback_and_insufficient_atoms() -> None:
    """When < 3 RNA backbone atoms match, fall back to common RNA heavy atoms;
    if still < 3, return NaN for alignment and peptide RMSDs.
    """
    base_only_specs = [
        {
            "name": "R",
            "mol_type": const.chain_type_ids["RNA"],
            "residues": [
                {
                    "name": "A",
                    "res_num": 1,
                    "atoms": {
                        "N9": np.array([0.0, 0.0, 0.0]),
                        "C8": np.array([1.4, 0.2, 0.0]),
                        "N7": np.array([2.0, 1.4, 0.5]),
                        "C5": np.array([0.9, 2.1, -0.3]),
                    },
                }
            ],
        },
        {
            "name": "P",
            "mol_type": const.chain_type_ids["PROTEIN"],
            "residues": [
                {
                    "name": "ALA",
                    "res_num": 1,
                    "atoms": {
                        "N": np.array([0.0, 0.0, 3.5]),
                        "CA": np.array([1.4, 0.0, 3.5]),
                        "C": np.array([2.0, 1.2, 3.5]),
                        "O": np.array([1.5, 2.3, 3.5]),
                    },
                }
            ],
        },
    ]
    design_struct = _build_structure(base_only_specs)
    rot = _euler_rotation_matrix(0.5, -0.4, 1.1)
    refold_struct = _transform_structure(
        design_struct, rot, np.array([10.0, -5.0, 3.0])
    )
    design_mask = np.array([False, True], dtype=bool)
    binding_type = np.array([1, 0], dtype=np.int64)

    m_fallback = compute_refolded_site_metrics_from_structures(
        design_struct,
        refold_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert m_fallback["refolded_rna_align_atom_count"] == 4
    assert m_fallback["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert m_fallback["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.0, abs=1e-4
    )

    # Only 2 common RNA heavy atoms -> NaN RMSDs
    two_atom_specs = [
        {
            "name": "R",
            "mol_type": const.chain_type_ids["RNA"],
            "residues": [
                {
                    "name": "A",
                    "res_num": 1,
                    "atoms": {
                        "P": np.array([0.0, 0.0, 0.0]),
                        "C1'": np.array([2.0, 0.0, 0.0]),
                    },
                }
            ],
        },
        base_only_specs[1],
    ]
    tiny_struct = _build_structure(two_atom_specs)
    m_tiny = compute_refolded_site_metrics_from_structures(
        tiny_struct,
        tiny_struct,
        design_mask=design_mask,
        binding_type=binding_type,
    )
    assert m_tiny["refolded_rna_align_atom_count"] == 2
    assert math.isnan(m_tiny["refolded_rna_align_rmsd"])
    assert math.isnan(m_tiny["refolded_rna_aligned_peptide_bb_rmsd"])


# ---------------------------------------------------------------------------
# Test 5: Consistency between Structure path and to_mmcif -> CIF path
# ---------------------------------------------------------------------------


def test_structure_and_cif_paths_match_identically_with_metadata(
    tmp_path: Path,
) -> None:
    """``compute_refolded_site_metrics_from_structures`` and
    ``compute_refolded_site_metrics_from_cifs(..., metadata_npz=...)`` must
    produce identical scores on the same complex written with ``to_mmcif``,
    including non-zero perturbations, a missing site residue, and a fixed
    non-designed target protein chain + nonpolymer ligand (atomized tokens).
    """
    base_design_specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=[10, 11, 25, 26, 102, 103]
    )
    rng = np.random.default_rng(7)
    rna_jitter = rng.normal(scale=0.25, size=(6, 3))
    base_refold_specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=[10, 11, 25, 26, 102, 103],
        peptide_shift=np.array([0.8, -1.1, 0.6]),
        peptide_rotation=_euler_rotation_matrix(0.12, -0.08, 0.15),
        missing_rna_res_nums={25},
        extra_rna_jitter=rna_jitter,
    )

    # Add a fixed (non-designed) target protein chain ("T") and a 3-atom ligand ("L")
    # to test both RNP protein separation and atomized non-polymer token arrays.
    target_protein_chain = {
        "name": "T",
        "mol_type": const.chain_type_ids["PROTEIN"],
        "residues": [
            {
                "name": "GLY",
                "res_num": 1,
                "atoms": {
                    "N": np.array([50.0, 50.0, 50.0]),
                    "CA": np.array([51.4, 50.0, 50.0]),
                    "C": np.array([52.1, 51.2, 50.0]),
                    "O": np.array([51.6, 52.3, 50.0]),
                },
            }
        ],
    }
    ligand_chain = {
        "name": "L",
        "mol_type": const.chain_type_ids["NONPOLYMER"],
        "residues": [
            {
                "name": "ATP",
                "res_num": 1,
                "is_standard": False,
                "atoms": {
                    "C1": np.array([-30.0, 0.0, 0.0]),
                    "C2": np.array([-31.4, 0.0, 0.0]),
                    "O1": np.array([-32.0, 1.2, 0.0]),
                },
            }
        ],
    }

    design_specs = [*base_design_specs, target_protein_chain, ligand_chain]
    refold_specs = [*base_refold_specs, target_protein_chain, ligand_chain]

    design_struct = _build_structure(design_specs)
    refold_struct = _transform_structure(
        _build_structure(refold_specs),
        _euler_rotation_matrix(-0.6, 0.9, -1.4),
        np.array([-42.0, 17.5, 63.2]),
    )

    # Token-level masks: 6 RNA + 4 designed peptide + 1 fixed protein + 3 ligand atoms = 14 tokens
    design_mask_tokens = np.array(
        [False] * 6 + [True] * 4 + [False] * 1 + [False] * 3, dtype=bool
    )
    binding_type_tokens = np.array(
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64
    )

    design_cif = tmp_path / "design.cif"
    refold_cif = tmp_path / "refold.cif"
    metadata_npz = tmp_path / "design.npz"
    design_cif.write_text(to_mmcif(design_struct))
    refold_cif.write_text(to_mmcif(refold_struct))
    np.savez(
        metadata_npz,
        design_mask=design_mask_tokens,
        binding_type=binding_type_tokens,
    )

    from_struct = compute_refolded_site_metrics_from_structures(
        design_struct,
        refold_struct,
        design_mask=design_mask_tokens,
        binding_type=binding_type_tokens,
    )
    from_cif = compute_refolded_site_metrics_from_cifs(
        design_cif,
        refold_cif,
        metadata_npz=metadata_npz,
    )

    assert tuple(from_struct.keys()) == SITE_METRIC_KEYS
    assert tuple(from_cif.keys()) == SITE_METRIC_KEYS

    # Exact equality on integer counts, fraction, precision, cutoff
    for key in (
        "refolded_site_contact_count",
        "refolded_rna_contact_count",
        "refolded_site_specified_count",
        "refolded_site_resolved_count",
        "refolded_rna_align_atom_count",
        "refolded_peptide_bb_atom_count",
        "refolded_site_rna_contact_fraction",
        "refolded_site_contact_precision",
        "refolded_site_contact_cutoff_angstrom",
    ):
        assert from_cif[key] == from_struct[key], f"Mismatch on {key}"

    # Verify missing site residue (25) stayed in denominator (3 specified, 2 resolved)
    assert from_struct["refolded_site_specified_count"] == 3
    assert from_struct["refolded_site_resolved_count"] == 2
    # Verify fixed target protein chain T was NOT included in peptide BB atom count
    assert from_struct["refolded_peptide_bb_atom_count"] == 4 * len(
        PEPTIDE_BACKBONE_ATOMS
    )
    # RMSDs match within mmCIF 3-decimal coordinate precision
    assert from_cif["refolded_rna_align_rmsd"] == pytest.approx(
        from_struct["refolded_rna_align_rmsd"], abs=1e-3
    )
    assert from_cif["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        from_struct["refolded_rna_aligned_peptide_bb_rmsd"], abs=1e-3
    )


def test_cif_without_entities_ignores_waters_ions_and_supports_label_fields(
    tmp_path: Path,
) -> None:
    """Minimal mmCIFs without _entity tables still auto-detect RNA/protein,
    ignore co-chained HOH/MG heteroatoms, and support use_author_fields=False.
    """
    specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=[10, 11, 12, 20, 21, 22]
    )
    # Add a water (HOH) and Mg2+ ion (MG) right next to the peptide on chain R.
    specs[0]["residues"].extend(
        [
            {
                "name": "MG",
                "res_num": 501,
                "atoms": {"MG": np.array([0.0, -3.0, 0.2])},
                "elements": {"MG": "MG"},
            },
            {
                "name": "HOH",
                "res_num": 502,
                "atoms": {"O": np.array([0.5, -3.0, 0.2])},
                "elements": {"O": "O"},
            },
        ]
    )

    cif_path = tmp_path / "no_entities.cif"
    _write_gemmi_cif(cif_path, specs, include_entities=False)

    # Author numbering: residues 10, 11, 12 are the contacted site (MG/HOH ignored).
    m_auth = compute_refolded_site_metrics_from_cifs(
        cif_path,
        cif_path,
        site_residues=parse_site_residues_spec("R:10-12"),
        use_author_fields=True,
    )
    assert m_auth["refolded_rna_contact_count"] == 3
    assert m_auth["refolded_site_contact_count"] == 3
    assert m_auth["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert m_auth["refolded_site_contact_precision"] == pytest.approx(1.0)

    # Label numbering: label_seq is 1..6 for the 6 RNA nucleotides.
    m_label = compute_refolded_site_metrics_from_cifs(
        cif_path,
        cif_path,
        site_residues=parse_site_residues_spec("R:1-3"),
        use_author_fields=False,
    )
    assert m_label["refolded_rna_contact_count"] == 3
    assert m_label["refolded_site_contact_count"] == 3
    assert m_label["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert m_label["refolded_site_contact_precision"] == pytest.approx(1.0)


def test_torch_tensor_masks_and_missing_design_site_residue(tmp_path: Path) -> None:
    """PyTorch tensor masks work seamlessly and missing site residues in the
    design structure stay aligned with metadata_npz via _pdbx_poly_seq_scheme.
    """
    torch = pytest.importorskip("torch")

    design_specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=[10, 11, 25, 26, 102, 103],
        missing_rna_res_nums={11},
    )
    refold_specs = _make_two_surface_rna_peptide_specs(
        rna_res_nums=[10, 11, 25, 26, 102, 103],
    )
    design_struct = _build_structure(design_specs)
    refold_struct = _build_structure(refold_specs)

    design_mask_t = torch.tensor([False] * 6 + [True] * 4, dtype=torch.bool)
    binding_type_t = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=torch.long)

    m_struct = compute_refolded_site_metrics_from_structures(
        design_struct,
        refold_struct,
        design_mask=design_mask_t,
        binding_type=binding_type_t,
    )

    design_cif = tmp_path / "missing_design.cif"
    refold_cif = tmp_path / "complete_refold.cif"
    meta_npz = tmp_path / "missing_design.npz"
    design_cif.write_text(to_mmcif(design_struct))
    refold_cif.write_text(to_mmcif(refold_struct))
    np.savez(
        meta_npz,
        design_mask=design_mask_t.numpy(),
        binding_type=binding_type_t.numpy(),
    )

    m_cif = compute_refolded_site_metrics_from_cifs(
        design_cif,
        refold_cif,
        metadata_npz=meta_npz,
    )
    assert m_struct["refolded_site_specified_count"] == 3
    assert m_struct["refolded_site_resolved_count"] == 3
    assert m_struct["refolded_site_contact_count"] == 3
    assert m_struct["refolded_rna_align_atom_count"] == 5 * len(RNA_ALIGNMENT_ATOMS)
    for key in SITE_METRIC_KEYS:
        assert m_cif[key] == pytest.approx(m_struct[key], abs=1e-3)


def test_stock_boltz2_chain_renaming_reconciled_by_sequence(tmp_path: Path) -> None:
    """Stock BoltzGen FoldingWriter renames arbitrary design chain IDs (e.g. R/P)
    to A/B in asym_id order. Site scoring must reconcile them unambiguously by
    exact sequence so stock and Nucleo refolds are scored identically.
    """
    design_specs = _make_two_surface_rna_peptide_specs()
    # Same coordinates, but chains renamed R->A and P->B (as Structure.from_feat does)
    renamed_refold_specs = _make_two_surface_rna_peptide_specs()
    renamed_refold_specs[0]["name"] = "A"
    renamed_refold_specs[1]["name"] = "B"
    moved_renamed_specs = _make_two_surface_rna_peptide_specs(
        peptide_shift=np.array([0.0, 28.0, 0.0]),
    )
    moved_renamed_specs[0]["name"] = "A"
    moved_renamed_specs[1]["name"] = "B"

    design_struct = _build_structure(design_specs)
    renamed_refold_struct = _build_structure(renamed_refold_specs)
    moved_renamed_struct = _build_structure(moved_renamed_specs)

    design_cif = tmp_path / "design_RP.cif"
    refold_ab_cif = tmp_path / "refold_AB.cif"
    moved_ab_cif = tmp_path / "moved_AB.cif"
    meta_npz = tmp_path / "design_RP.npz"

    design_cif.write_text(to_mmcif(design_struct))
    refold_ab_cif.write_text(to_mmcif(renamed_refold_struct))
    moved_ab_cif.write_text(to_mmcif(moved_renamed_struct))
    np.savez(
        meta_npz,
        design_mask=np.array([False] * 6 + [True] * 4, dtype=bool),
        binding_type=np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64),
    )

    on_site = compute_refolded_site_metrics_from_cifs(
        design_cif,
        refold_ab_cif,
        metadata_npz=meta_npz,
    )
    assert on_site["refolded_site_rna_contact_fraction"] == pytest.approx(1.0)
    assert on_site["refolded_site_contact_precision"] == pytest.approx(1.0)
    assert on_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert on_site["refolded_rna_aligned_peptide_bb_rmsd"] == pytest.approx(
        0.0, abs=1e-4
    )

    off_site = compute_refolded_site_metrics_from_cifs(
        design_cif,
        moved_ab_cif,
        metadata_npz=meta_npz,
    )
    assert off_site["refolded_site_rna_contact_fraction"] == pytest.approx(0.0)
    assert off_site["refolded_site_contact_precision"] == pytest.approx(0.0)
    assert off_site["refolded_rna_align_rmsd"] == pytest.approx(0.0, abs=1e-4)
    assert off_site["refolded_rna_aligned_peptide_bb_rmsd"] > 20.0


