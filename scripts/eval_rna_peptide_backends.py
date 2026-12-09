#!/usr/bin/env python3
"""Independent evaluation harness for BoltzGen stock (Boltz-2) vs Nucleo RNA-peptide refolding.

Subcommands
-----------
prepare-experimental
    Curate leakage-free experimental RNA-peptide / RNA-protein recovery inputs
    from public RCSB mmCIF structures (or a ``panel_manifest.json``). Writes:
      - ``<out>/groundtruth/<id>.cif`` and ``<id>_site.json`` (true experimental
        complex, kept strictly separate for post-prediction evaluation)
      - ``<out>/saved_candidates/<id>.cif`` and ``<id>.npz`` where the binder
        coordinates are replaced by a distant synthetic extended decoy (>= 100 Å
        from the RNA) so native binder coordinates cannot leak into either backend.

verify-ranked-cif
    Independently verify a completed BoltzGen run directory:
      1. Every final ranked CIF in ``final_ranked_designs/final_*_designs/``
         matches ``refold_cif/<file_name>`` and is NOT an accidental copy of
         ``before_refolding/``.
      2. Independently recomputed site metrics from the final ranked CIF match
         ``final_ranked_designs/all_designs_metrics.csv`` within tolerance.

compare-backends
    Generate a paired CSV + JSON + Markdown comparison between ``--stock_dir``
    (Boltz-2) and ``--nucleo_dir`` (Nucleo), supporting:
      - Experimental recovery (``--groundtruth_dir``): contact recall/precision/F1
        at <= 5 Å, RNA-aligned binder backbone RMSD, RNA fold RMSD, confidence,
        runtime, and failures.
      - Unlabeled designs: cross-backend pose agreement (RNA-aligned peptide BB
        RMSD between stock and Nucleo refolds), site retention to design, rank
        correlations (Spearman / Kendall), top-k overlap, largest disagreements,
        failure counts, and runtime per candidate (explicitly labeled as
        structural comparison metrics, NOT binding hit-rate claims).
      - Labeled designs (``--labels_csv``): top-k enrichment and precision at the
        selection budget, explicitly distinguishing ``binding`` vs
        ``site_specific`` evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from scipy import stats

from boltzgen.data import const
from boltzgen.task.analyze.site_scoring import (
    DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    SITE_METRIC_KEYS,
    compute_refolded_site_metrics_from_cifs,
    parse_site_residues_spec,
)

_CANONICAL_RNA = frozenset({"A", "C", "G", "U"})
_CANONICAL_PROTEIN = frozenset(const.canonical_tokens)
_PRIMARY_ALTLOCS = frozenset({"", "\x00", " ", "A"})
_VALID_LABEL_TYPES = frozenset({"binding", "site_specific"})

_RANK_FILENAME_RE = re.compile(r"^rank\d+_(.+)$")

# Deterministic local offsets (Å) for synthetic extended decoy residues.
_BACKBONE_LOCAL_OFFSETS: dict[str, tuple[float, float, float]] = {
    "N": (-1.20, 0.55, 0.00),
    "CA": (0.00, 0.00, 0.00),
    "C": (1.25, 0.50, 0.00),
    "O": (1.45, 1.70, 0.00),
    "CB": (0.00, -1.45, 0.45),
}


# ---------------------------------------------------------------------------
# Shared structural & directory helpers
# ---------------------------------------------------------------------------


def _is_heavy_atom(atom: gemmi.Atom) -> bool:
    elem = atom.element.name.strip().upper()
    return elem not in {"H", "D"}


def _residue_heavy_coords(res: gemmi.Residue) -> np.ndarray:
    pts: list[list[float]] = []
    for atom in res:
        if atom.altloc not in _PRIMARY_ALTLOCS:
            continue
        if not _is_heavy_atom(atom):
            continue
        pts.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _find_polymer_chain(
    model: gemmi.Model,
    chain_id: str,
    expected_kind: str,
) -> gemmi.Chain:
    """Locate a polymer chain by auth_asym_id or label_asym_id (subchain)."""
    # 1. Direct match by auth_asym_id (gemmi Chain.name)
    for ch in model:
        if ch.name == chain_id:
            poly = ch.get_polymer()
            if len(poly) > 0:
                return ch
    # 2. Match by subchain / label_asym_id
    for ch in model:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        if any(r.subchain == chain_id for r in poly):
            return ch
    available = [
        f"{c.name}({len(c.get_polymer())})" for c in model if len(c.get_polymer()) > 0
    ]
    raise ValueError(
        f"Could not find {expected_kind} polymer chain '{chain_id}'. "
        f"Available polymer chains: {', '.join(available)}"
    )


def _extract_clean_chain_residues(
    src_chain: gemmi.Chain,
    kind: str,
) -> list[gemmi.Residue]:
    """Extract canonical resolved polymer residues, normalizing MSE -> MET."""
    poly = src_chain.get_polymer()
    cleaned: list[gemmi.Residue] = []
    allowed = _CANONICAL_RNA if kind == "RNA" else _CANONICAL_PROTEIN

    for src_res in poly:
        res_name = src_res.name.strip().upper()
        is_mse = kind == "PROTEIN" and res_name == "MSE"
        if is_mse:
            res_name = "MET"
        if res_name not in allowed:
            raise ValueError(
                f"Non-canonical {kind} residue '{src_res.name}' at "
                f"{src_chain.name}:{src_res.seqid.num}. "
                "Only canonical residues (plus MSE->MET) are supported."
            )

        dst_res = gemmi.Residue()
        dst_res.name = res_name
        dst_res.het_flag = "A"
        seen_atoms: set[str] = set()
        for atom in src_res:
            if atom.altloc not in _PRIMARY_ALTLOCS:
                continue
            if not _is_heavy_atom(atom):
                continue
            atom_name = atom.name.strip()
            elem = atom.element
            if is_mse and atom_name == "SE":
                atom_name = "SD"
                elem = gemmi.Element("S")
            if atom_name in seen_atoms:
                continue
            seen_atoms.add(atom_name)
            new_atom = gemmi.Atom()
            new_atom.name = atom_name
            new_atom.element = elem
            new_atom.pos = gemmi.Position(atom.pos.x, atom.pos.y, atom.pos.z)
            new_atom.occ = 1.0
            new_atom.b_iso = float(atom.b_iso)
            new_atom.altloc = "\x00"
            dst_res.add_atom(new_atom)

        if len(dst_res) == 0:
            continue
        cleaned.append(dst_res)

    if not cleaned:
        raise ValueError(
            f"No resolved canonical {kind} residues found in chain '{src_chain.name}'."
        )
    return cleaned


def _build_two_chain_structure(
    rna_chain_id: str,
    rna_residues: list[gemmi.Residue],
    binder_chain_id: str,
    binder_residues: list[gemmi.Residue],
    entry_name: str,
) -> gemmi.Structure:
    """Build a clean 2-chain canonical mmCIF Structure with contiguous 1-based numbering."""
    if rna_chain_id == binder_chain_id:
        raise ValueError(
            f"RNA chain ID and binder chain ID must differ (both '{rna_chain_id}')."
        )

    st = gemmi.Structure()
    st.name = entry_name
    try:
        model = gemmi.Model(1)
    except TypeError:
        model = gemmi.Model("1")

    chain_specs = (
        (rna_chain_id, rna_residues, gemmi.PolymerType.Rna),
        (binder_chain_id, binder_residues, gemmi.PolymerType.PeptideL),
    )
    for ent_idx, (ch_id, residues, ptype) in enumerate(chain_specs, start=1):
        ch = gemmi.Chain(ch_id)
        for idx, res in enumerate(residues, start=1):
            res_copy = res.clone()
            res_copy.seqid = gemmi.SeqId(idx, " ")
            res_copy.label_seq = idx
            res_copy.subchain = ch_id
            res_copy.entity_id = str(ent_idx)
            res_copy.entity_type = gemmi.EntityType.Polymer
            ch.add_residue(res_copy)
        model.add_chain(ch)

    st.add_model(model)
    for ent_idx, (ch_id, residues, ptype) in enumerate(chain_specs, start=1):
        ent = gemmi.Entity(str(ent_idx))
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = ptype
        ent.subchains = [ch_id]
        ent.full_sequence = [r.name for r in residues]
        st.entities.append(ent)
    return st


def _make_decoy_binder_residues(
    binder_residues: list[gemmi.Residue],
    rna_residues: list[gemmi.Residue],
    displacement_angstrom: float = 120.0,
) -> list[gemmi.Residue]:
    """Replace all binder coordinates with a deterministic extended decoy far from the RNA.

    Guarantees structurally impossible leakage of native binder coordinates into
    either Boltz-2 or Nucleo while preserving exact residue and atom identities.
    """
    rna_pts = np.vstack([_residue_heavy_coords(r) for r in rna_residues])
    rna_max_x = float(rna_pts[:, 0].max())
    rna_cy = float(rna_pts[:, 1].mean())
    rna_cz = float(rna_pts[:, 2].mean())

    origin_x = rna_max_x + float(displacement_angstrom)
    decoy_residues: list[gemmi.Residue] = []

    for res_idx, src_res in enumerate(binder_residues):
        dst_res = src_res.clone()
        cx = origin_x + 3.8 * float(res_idx)
        cy = rna_cy + (0.6 if (res_idx % 2 == 0) else -0.6)
        cz = rna_cz

        extra_idx = 0
        for atom in dst_res:
            name = atom.name.strip()
            if name in _BACKBONE_LOCAL_OFFSETS:
                dx, dy, dz = _BACKBONE_LOCAL_OFFSETS[name]
            else:
                extra_idx += 1
                angle = 0.7 * float(extra_idx)
                radius = 1.5 + 0.35 * float(extra_idx)
                dx = 0.25 * math.cos(angle)
                dy = -1.5 - radius * math.cos(angle)
                dz = radius * math.sin(angle)
            atom.pos = gemmi.Position(cx + dx, cy + dy, cz + dz)
            atom.b_iso = 0.0
        decoy_residues.append(dst_res)

    # Hard anti-leakage assertion: decoy binder must be far from the RNA.
    decoy_pts = np.vstack([_residue_heavy_coords(r) for r in decoy_residues])
    min_dist = float(
        np.sqrt(((rna_pts[:, None, :] - decoy_pts[None, :, :]) ** 2).sum(axis=-1)).min()
    )
    if min_dist < 50.0:
        raise RuntimeError(
            f"Decoy binder anti-leakage check failed: min distance to RNA is {min_dist:.2f} Å (< 50 Å)."
        )
    return decoy_residues


def _compute_rna_contact_indices(
    rna_residues: list[gemmi.Residue],
    binder_residues: list[gemmi.Residue],
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
) -> list[int]:
    """Return 1-based indices of RNA residues with heavy-atom contact <= cutoff to binder."""
    binder_pts = np.vstack([_residue_heavy_coords(r) for r in binder_residues])
    contacts: list[int] = []
    cutoff_sq = float(contact_cutoff) ** 2
    for idx, r_res in enumerate(rna_residues, start=1):
        r_pts = _residue_heavy_coords(r_res)
        if len(r_pts) == 0:
            continue
        dist_sq = ((r_pts[:, None, :] - binder_pts[None, :, :]) ** 2).sum(axis=-1)
        if float(dist_sq.min()) <= cutoff_sq:
            contacts.append(idx)
    return contacts


def _format_site_spec(chain_id: str, res_ids: list[int]) -> str:
    """Format sorted 1-based residue indices into a compact site spec like 'B:1-5,7-8'."""
    if not res_ids:
        return ""
    sorted_ids = sorted(set(res_ids))
    ranges: list[str] = []
    start = prev = sorted_ids[0]
    for r in sorted_ids[1:]:
        if r == prev + 1:
            prev = r
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = r
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return f"{chain_id}:{','.join(ranges)}"


def _build_candidate_npz_metadata(
    rna_chain_id: str,
    rna_residues: list[gemmi.Residue],
    binder_chain_id: str,
    binder_residues: list[gemmi.Residue],
    rna_contact_1idx: list[int],
    source_path: str,
) -> dict[str, np.ndarray]:
    """Build BoltzGen-compatible candidate .npz metadata arrays."""
    n_rna = len(rna_residues)
    n_binder = len(binder_residues)
    n_total = n_rna + n_binder

    design_mask = np.zeros(n_total, dtype=np.float32)
    design_mask[n_rna:] = 1.0

    binding_type = np.full(
        n_total, const.binding_type_ids["UNSPECIFIED"], dtype=np.int64
    )
    for r_idx in rna_contact_1idx:
        binding_type[r_idx - 1] = const.binding_type_ids["BINDING"]

    mol_type = np.empty(n_total, dtype=np.int64)
    mol_type[:n_rna] = const.chain_type_ids["RNA"]
    mol_type[n_rna:] = const.chain_type_ids["PROTEIN"]

    token_resolved_mask = np.ones(n_total, dtype=np.float32)
    ss_type = np.full(n_total, const.ss_type_ids["UNSPECIFIED"], dtype=np.int64)
    symmetric_group = np.zeros(n_total, dtype=np.int64)

    source_context = {
        "version": 1,
        "chains": [
            {
                "source_chain": rna_chain_id,
                "source": source_path,
                "mol_type": int(const.chain_type_ids["RNA"]),
                "residue_names": [r.name for r in rna_residues],
                "indices": list(range(n_rna)),
                "complete": True,
            },
            {
                "source_chain": binder_chain_id,
                "source": source_path,
                "mol_type": int(const.chain_type_ids["PROTEIN"]),
                "residue_names": [r.name for r in binder_residues],
                "indices": list(range(n_binder)),
                "complete": True,
            },
        ],
    }

    return {
        "source_context": np.asarray(json.dumps(source_context)),
        "design_mask": design_mask,
        "binding_type": binding_type,
        "mol_type": mol_type,
        "token_resolved_mask": token_resolved_mask,
        "ss_type": ss_type,
        "symmetric_group": symmetric_group,
    }


def _write_gemmi_cif(structure: gemmi.Structure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = structure.make_mmcif_document()
    doc.write_file(str(path))


def prepare_single_experimental_target(
    *,
    target_id: str,
    raw_cif: Path,
    rna_chain: str,
    binder_chain: str,
    out_dir: Path,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    displacement_angstrom: float = 120.0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare one experimental RNA-protein/peptide complex for leakage-free recovery."""
    doc = gemmi.cif.read(str(raw_cif))
    raw_struct = gemmi.make_structure_from_block(doc.sole_block())
    if len(raw_struct) == 0:
        raise ValueError(f"No models found in mmCIF: {raw_cif}")
    model = raw_struct[0]

    src_rna = _find_polymer_chain(model, rna_chain, expected_kind="RNA")
    src_binder = _find_polymer_chain(model, binder_chain, expected_kind="PROTEIN")

    rna_residues = _extract_clean_chain_residues(src_rna, kind="RNA")
    binder_residues = _extract_clean_chain_residues(src_binder, kind="PROTEIN")

    # Preserve clean single-letter chain IDs; avoid collision if auth IDs collided.
    out_rna_chain = src_rna.name
    out_binder_chain = src_binder.name
    if out_rna_chain == out_binder_chain:
        out_rna_chain = "A"
        out_binder_chain = "B"

    gt_struct = _build_two_chain_structure(
        rna_chain_id=out_rna_chain,
        rna_residues=rna_residues,
        binder_chain_id=out_binder_chain,
        binder_residues=binder_residues,
        entry_name=target_id,
    )
    decoy_binder = _make_decoy_binder_residues(
        binder_residues=binder_residues,
        rna_residues=rna_residues,
        displacement_angstrom=displacement_angstrom,
    )
    cand_struct = _build_two_chain_structure(
        rna_chain_id=out_rna_chain,
        rna_residues=rna_residues,
        binder_chain_id=out_binder_chain,
        binder_residues=decoy_binder,
        entry_name=target_id,
    )

    rna_contacts = _compute_rna_contact_indices(
        rna_residues=rna_residues,
        binder_residues=binder_residues,
        contact_cutoff=contact_cutoff,
    )
    site_spec = _format_site_spec(out_rna_chain, rna_contacts)

    gt_dir = out_dir / "groundtruth"
    cand_dir = out_dir / "saved_candidates"
    gt_cif_path = gt_dir / f"{target_id}.cif"
    gt_site_path = gt_dir / f"{target_id}_site.json"
    cand_cif_path = cand_dir / f"{target_id}.cif"
    cand_npz_path = cand_dir / f"{target_id}.npz"

    _write_gemmi_cif(gt_struct, gt_cif_path)
    _write_gemmi_cif(cand_struct, cand_cif_path)

    npz_meta = _build_candidate_npz_metadata(
        rna_chain_id=out_rna_chain,
        rna_residues=rna_residues,
        binder_chain_id=out_binder_chain,
        binder_residues=decoy_binder,
        rna_contact_1idx=rna_contacts,
        source_path=str(raw_cif.resolve()),
    )
    cand_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cand_npz_path, **npz_meta)

    site_record: dict[str, Any] = {
        "id": target_id,
        "source_cif": str(raw_cif.resolve()),
        "groundtruth_cif": str(gt_cif_path.resolve()),
        "candidate_cif": str(cand_cif_path.resolve()),
        "candidate_npz": str(cand_npz_path.resolve()),
        "rna_chain": out_rna_chain,
        "binder_chain": out_binder_chain,
        "rna_length": len(rna_residues),
        "binder_length": len(binder_residues),
        "contact_cutoff_angstrom": float(contact_cutoff),
        "site_residues": [[out_rna_chain, idx] for idx in rna_contacts],
        "site_spec": site_spec,
        "decoy_displacement_angstrom": float(displacement_angstrom),
        "anti_leakage_note": (
            "Binder coordinates in saved_candidates/<id>.cif are replaced with a "
            "deterministic synthetic extended decoy >= 100 A from the RNA."
        ),
    }
    if extra_meta:
        for k in (
            "pdb_id",
            "category",
            "release_date",
            "experimental_method",
            "resolution_angstrom",
            "cutoff_relation",
            "rna_family",
            "training_overlap_notes",
        ):
            if k in extra_meta:
                site_record[k] = extra_meta[k]

    gt_site_path.write_text(json.dumps(site_record, indent=2) + "\n", encoding="utf-8")
    return site_record


def cmd_prepare_experimental(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    if args.manifest is not None:
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_dir = manifest_path.parent
        allowed_ids = set(args.targets) if args.targets else None
        allowed_cats = set(args.categories) if args.categories else None

        for entry in manifest.get("targets", []):
            tid = str(entry["id"])
            if allowed_ids is not None and tid not in allowed_ids:
                continue
            if allowed_cats is not None and entry.get("category") not in allowed_cats:
                continue
            if not entry.get("binder_chain"):
                # Skip apo design-only targets such as 7EZ0
                continue
            raw_cif = (base_dir / entry["raw_cif"]).resolve()
            rec = prepare_single_experimental_target(
                target_id=tid,
                raw_cif=raw_cif,
                rna_chain=str(entry.get("rna_chain_auth", entry["rna_chain"])),
                binder_chain=str(entry["binder_chain"]),
                out_dir=out_dir,
                contact_cutoff=float(args.contact_cutoff),
                displacement_angstrom=float(args.decoy_displacement),
                extra_meta=entry,
            )
            records.append(rec)
    else:
        if not args.cif or not args.rna_chain or not args.binder_chain:
            raise ValueError(
                "Provide either --manifest <panel_manifest.json> or "
                "--cif <path> --rna_chain <id> --binder_chain <id>."
            )
        raw_cif = Path(args.cif).expanduser().resolve()
        tid = args.target_id or raw_cif.stem
        rec = prepare_single_experimental_target(
            target_id=tid,
            raw_cif=raw_cif,
            rna_chain=args.rna_chain,
            binder_chain=args.binder_chain,
            out_dir=out_dir,
            contact_cutoff=float(args.contact_cutoff),
            displacement_angstrom=float(args.decoy_displacement),
        )
        records.append(rec)

    if not records:
        raise ValueError("No experimental targets were selected to prepare.")

    summary_path = out_dir / "prepared_manifest.json"
    summary_path.write_text(
        json.dumps({"targets": records}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(records)} experimental target(s) in {out_dir}")
    for rec in records:
        print(
            f"  - {rec['id']}: RNA {rec['rna_chain']}({rec['rna_length']} nt) + "
            f"Binder {rec['binder_chain']}({rec['binder_length']} aa), "
            f"{len(rec['site_residues'])} site contacts ({rec['site_spec']})"
        )
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: verify-ranked-cif
# ---------------------------------------------------------------------------


def _locate_design_dir(run_dir: Path) -> Path:
    """Locate the BoltzGen design directory containing refold_cif/ and candidate CIFs."""
    for name in ("intermediate_designs_inverse_folded", "intermediate_designs"):
        cand = run_dir / name
        if cand.is_dir():
            return cand
    if (run_dir / "refold_cif").is_dir():
        return run_dir
    raise FileNotFoundError(
        f"Could not locate design directory (intermediate_designs_inverse_folded/, "
        f"intermediate_designs/, or refold_cif/) under {run_dir}."
    )


def _extract_chain_atom_coord_dict(
    cif_path: Path,
    chain_filter: set[str] | None = None,
) -> dict[tuple[str, int, str], np.ndarray]:
    """Extract {(chain_id, seq_id, atom_name): xyz} for resolved heavy atoms."""
    doc = gemmi.cif.read(str(cif_path))
    st = gemmi.make_structure_from_block(doc.sole_block())
    if len(st) == 0:
        return {}
    coords: dict[tuple[str, int, str], np.ndarray] = {}
    for ch in st[0]:
        if chain_filter is not None and ch.name not in chain_filter:
            continue
        for res in ch:
            if res.is_water():
                continue
            for atom in res:
                if atom.altloc not in _PRIMARY_ALTLOCS:
                    continue
                if not _is_heavy_atom(atom):
                    continue
                key = (ch.name, int(res.seqid.num), atom.name.strip())
                if key not in coords:
                    coords[key] = np.asarray(
                        [atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64
                    )
    return coords


def _max_coordinate_diff(
    coords_a: dict[tuple[str, int, str], np.ndarray],
    coords_b: dict[tuple[str, int, str], np.ndarray],
) -> tuple[float, int]:
    """Return (max Euclidean atom displacement, matched atom count) across shared keys."""
    shared = sorted(set(coords_a.keys()) & set(coords_b.keys()))
    if not shared:
        return float("nan"), 0
    arr_a = np.vstack([coords_a[k] for k in shared])
    arr_b = np.vstack([coords_b[k] for k in shared])
    dists = np.linalg.norm(arr_a - arr_b, axis=-1)
    return float(dists.max()), len(shared)


def _detect_peptide_chains_from_cif_and_npz(
    cif_path: Path,
    metadata_npz: Path | None,
) -> set[str]:
    """Determine designed peptide chain IDs from metadata_npz if present, else protein chains."""
    doc = gemmi.cif.read(str(cif_path))
    st = gemmi.make_structure_from_block(doc.sole_block())
    if len(st) == 0:
        return set()
    protein_chains: set[str] = set()
    ordered_chains: list[tuple[str, int]] = []
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        ptype = poly.check_polymer_type()
        if ptype == gemmi.PolymerType.PeptideL:
            protein_chains.add(ch.name)
        ordered_chains.append((ch.name, len(poly)))

    if metadata_npz is not None and metadata_npz.is_file():
        with np.load(metadata_npz) as meta:
            if "design_mask" in meta:
                dm = np.asarray(meta["design_mask"]).astype(bool)
                total_res = sum(n for _, n in ordered_chains)
                if dm.shape == (total_res,):
                    designed_chains: set[str] = set()
                    offset = 0
                    for ch_name, count in ordered_chains:
                        if dm[offset : offset + count].any():
                            designed_chains.add(ch_name)
                        offset += count
                    if designed_chains:
                        return designed_chains
    return protein_chains


def _values_match(a: float, b: float, atol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= atol


def verify_ranked_cifs(
    *,
    run_dir: Path,
    ranked_subdir: str | None = None,
    site_residues_spec: str | None = None,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    metric_atol: float = 1e-4,
    coord_atol: float = 1e-3,
) -> dict[str, Any]:
    """Independently verify ranked CIF poses and recomputed site metrics against CSV."""
    run_dir = Path(run_dir).expanduser().resolve()
    final_root = run_dir / "final_ranked_designs"
    metrics_csv = final_root / "all_designs_metrics.csv"
    if not metrics_csv.is_file():
        raise FileNotFoundError(f"Expected metrics CSV not found: {metrics_csv}")

    design_dir = _locate_design_dir(run_dir)
    refold_cif_dir = design_dir / "refold_cif"
    if not refold_cif_dir.is_dir():
        raise FileNotFoundError(f"Expected refold_cif directory not found: {refold_cif_dir}")

    if ranked_subdir is not None:
        ranked_dirs = [final_root / ranked_subdir]
    else:
        ranked_dirs = sorted(
            p for p in final_root.glob("final_*_designs") if p.is_dir()
        )
        if not ranked_dirs:
            ranked_dirs = sorted(
                p
                for p in final_root.glob("intermediate_ranked_*_designs")
                if p.is_dir()
            )
    if not ranked_dirs:
        raise FileNotFoundError(
            f"No ranked CIF directory (final_*_designs) found under {final_root}."
        )

    df = pd.read_csv(metrics_csv)
    if "id" not in df.columns:
        raise ValueError(f"Metrics CSV {metrics_csv} is missing required 'id' column.")
    by_id: dict[str, pd.Series] = {
        str(row["id"]): row for _, row in df.iterrows()
    }
    by_file: dict[str, pd.Series] = {}
    if "file_name" in df.columns:
        by_file = {str(row["file_name"]): row for _, row in df.iterrows()}

    parsed_site = (
        parse_site_residues_spec(site_residues_spec)
        if site_residues_spec is not None
        else None
    )

    metrics_to_check = (
        "refolded_site_rna_contact_fraction",
        "refolded_site_contact_precision",
        "refolded_rna_aligned_peptide_bb_rmsd",
        "refolded_rna_align_rmsd",
    )

    checked_entries: list[dict[str, Any]] = []
    failures: list[str] = []

    for rdir in ranked_dirs:
        ranked_cifs = sorted(rdir.glob("rank*_*.cif"))
        if not ranked_cifs:
            failures.append(f"No rank*_*.cif files found in {rdir}.")
            continue

        before_dir = rdir / "before_refolding"
        for ranked_cif in ranked_cifs:
            m = _RANK_FILENAME_RE.match(ranked_cif.name)
            if not m:
                continue
            orig_filename = m.group(1)
            design_id = Path(orig_filename).stem

            row = by_file.get(orig_filename)
            if row is None:
                row = by_id.get(design_id)
            if row is None:
                failures.append(
                    f"{ranked_cif.name}: could not match file_name='{orig_filename}' "
                    f"or id='{design_id}' in {metrics_csv.name}."
                )
                continue

            before_cif = before_dir / ranked_cif.name
            if not before_cif.is_file():
                before_cif = design_dir / orig_filename
            refold_cif = refold_cif_dir / orig_filename
            meta_npz = design_dir / f"{design_id}.npz"
            meta_npz_arg = meta_npz if meta_npz.is_file() else None

            entry_errors: list[str] = []
            if not refold_cif.is_file():
                entry_errors.append(f"Missing refold_cif file: {refold_cif}")
            if not before_cif.is_file():
                entry_errors.append(f"Missing before_refolding CIF: {before_cif}")

            max_diff_refold = float("nan")
            max_diff_before = float("nan")
            refold_vs_before_diff = float("nan")
            recomputed: dict[str, float | int] = {}
            metric_diffs: dict[str, dict[str, float | bool]] = {}

            if not entry_errors:
                pep_chains = _detect_peptide_chains_from_cif_and_npz(
                    before_cif, meta_npz_arg
                )
                chain_filter = pep_chains if pep_chains else None

                ranked_coords = _extract_chain_atom_coord_dict(ranked_cif, chain_filter)
                refold_coords = _extract_chain_atom_coord_dict(refold_cif, chain_filter)
                before_coords = _extract_chain_atom_coord_dict(before_cif, chain_filter)

                max_diff_refold, n_refold_atoms = _max_coordinate_diff(
                    ranked_coords, refold_coords
                )
                max_diff_before, n_before_atoms = _max_coordinate_diff(
                    ranked_coords, before_coords
                )
                refold_vs_before_diff, _ = _max_coordinate_diff(
                    refold_coords, before_coords
                )

                if n_refold_atoms == 0 or math.isnan(max_diff_refold):
                    entry_errors.append(
                        "No matching designed-peptide heavy atoms between ranked CIF and refold_cif."
                    )
                elif max_diff_refold > coord_atol:
                    entry_errors.append(
                        f"Ranked CIF peptide pose differs from refold_cif by "
                        f"{max_diff_refold:.6f} A (> {coord_atol} A)."
                    )

                if (
                    n_before_atoms > 0
                    and not math.isnan(refold_vs_before_diff)
                    and refold_vs_before_diff > 1e-2
                    and max_diff_before <= coord_atol
                ):
                    entry_errors.append(
                        "Ranked CIF peptide coordinates match before_refolding instead of "
                        f"refold_cif (diff_to_before={max_diff_before:.6f} A, "
                        f"refold_vs_before={refold_vs_before_diff:.6f} A)."
                    )

                recomputed = compute_refolded_site_metrics_from_cifs(
                    design_cif=before_cif,
                    refolded_cif=ranked_cif,
                    site_residues=parsed_site,
                    metadata_npz=meta_npz_arg,
                    contact_cutoff=contact_cutoff,
                )

                for col in metrics_to_check:
                    if col not in row.index:
                        continue
                    csv_val = float(row[col]) if pd.notna(row[col]) else float("nan")
                    rec_val = float(recomputed[col])
                    ok = _values_match(csv_val, rec_val, metric_atol)
                    metric_diffs[col] = {
                        "csv": csv_val,
                        "recomputed": rec_val,
                        "abs_diff": (
                            0.0
                            if (math.isnan(csv_val) and math.isnan(rec_val))
                            else abs(csv_val - rec_val)
                        ),
                        "ok": ok,
                    }
                    if not ok:
                        entry_errors.append(
                            f"Metric mismatch for {col}: csv={csv_val:.6f} vs "
                            f"recomputed={rec_val:.6f} (tol={metric_atol})."
                        )

            checked_entries.append(
                {
                    "ranked_cif": str(ranked_cif),
                    "design_id": design_id,
                    "max_peptide_diff_to_refold_cif_angstrom": max_diff_refold,
                    "max_peptide_diff_to_before_refolding_angstrom": max_diff_before,
                    "refold_vs_before_diff_angstrom": refold_vs_before_diff,
                    "metric_checks": metric_diffs,
                    "passed": len(entry_errors) == 0,
                    "errors": entry_errors,
                }
            )
            for err in entry_errors:
                failures.append(f"{ranked_cif.name}: {err}")

    passed = len(failures) == 0 and len(checked_entries) > 0
    return {
        "run_dir": str(run_dir),
        "metrics_csv": str(metrics_csv),
        "checked_count": len(checked_entries),
        "passed_count": sum(1 for e in checked_entries if e["passed"]),
        "failed_count": sum(1 for e in checked_entries if not e["passed"]),
        "passed": passed,
        "failures": failures,
        "entries": checked_entries,
    }


def cmd_verify_ranked_cif(args: argparse.Namespace) -> int:
    report = verify_ranked_cifs(
        run_dir=Path(args.run_dir),
        ranked_subdir=args.ranked_subdir,
        site_residues_spec=args.site_residues,
        contact_cutoff=float(args.contact_cutoff),
        metric_atol=float(args.atol),
        coord_atol=float(args.coord_atol),
    )
    if args.out_json is not None:
        out_path = Path(args.out_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[{status}] Verified {report['checked_count']} ranked CIF(s): "
        f"{report['passed_count']} passed, {report['failed_count']} failed."
    )
    for err in report["failures"]:
        print(f"  ERROR: {err}")
    return 0 if report["passed"] else 1


# ---------------------------------------------------------------------------
# Subcommand 3: compare-backends
# ---------------------------------------------------------------------------


def _load_backend_run_info(run_dir: Path, backend_label: str) -> dict[str, Any]:
    """Load metrics table, refold CIF directory, and optional manifest/runtime info."""
    run_dir = Path(run_dir).expanduser().resolve()
    design_dir: Path | None = None
    try:
        design_dir = _locate_design_dir(run_dir)
    except FileNotFoundError:
        design_dir = None

    metrics_df: pd.DataFrame | None = None
    metrics_source: Path | None = None
    candidates = [
        run_dir / "final_ranked_designs" / "all_designs_metrics.csv",
    ]
    if design_dir is not None:
        candidates.append(design_dir / "aggregate_metrics_analyze.csv")
    candidates.append(run_dir / "aggregate_metrics_analyze.csv")

    for path in candidates:
        if path.is_file():
            metrics_df = pd.read_csv(path)
            metrics_source = path
            break

    refold_cif_dir: Path | None = None
    if design_dir is not None and (design_dir / "refold_cif").is_dir():
        refold_cif_dir = design_dir / "refold_cif"
    elif (run_dir / "refold_cif").is_dir():
        refold_cif_dir = run_dir / "refold_cif"

    manifest: dict[str, Any] | None = None
    manifest_candidates = []
    if design_dir is not None:
        manifest_candidates.append(design_dir / "fold_out_npz" / "nucleo_run_manifest.json")
        manifest_candidates.append(design_dir / "fold_out_npz" / "run_manifest.json")
    manifest_candidates.append(run_dir / "fold_out_npz" / "nucleo_run_manifest.json")
    for mpath in manifest_candidates:
        if mpath.is_file():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            break

    return {
        "label": backend_label,
        "run_dir": run_dir,
        "design_dir": design_dir,
        "metrics_df": metrics_df,
        "metrics_source": metrics_source,
        "refold_cif_dir": refold_cif_dir,
        "manifest": manifest,
    }


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f


def _f1_score(precision: float, recall: float) -> float:
    if math.isnan(precision) or math.isnan(recall):
        return float("nan")
    denom = precision + recall
    if denom <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / denom)


def _rank_series_from_df(
    df: pd.DataFrame,
    preferred_score_cols: tuple[str, ...],
) -> pd.Series:
    """Return 1-based rank (lower is better) for a backend DataFrame indexed by id."""
    if "final_rank" in df.columns and df["final_rank"].notna().any():
        return pd.to_numeric(df["final_rank"], errors="coerce")
    for col in preferred_score_cols:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            vals = pd.to_numeric(df[col], errors="coerce")
            return vals.rank(ascending=False, method="average")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _compute_labeled_evaluation(
    *,
    labels_csv: Path,
    stock_df: pd.DataFrame | None,
    nucleo_df: pd.DataFrame | None,
    top_k: int,
    label_type_override: str | None = None,
) -> dict[str, Any]:
    """Compute top-k precision and enrichment per backend and label_type."""
    ldf = pd.read_csv(labels_csv)
    if "id" not in ldf.columns or "label" not in ldf.columns:
        raise ValueError(
            f"Labels CSV {labels_csv} must contain 'id' and 'label' columns."
        )
    if "label_type" not in ldf.columns:
        if label_type_override is None:
            raise ValueError(
                f"Labels CSV {labels_csv} is missing required 'label_type' column "
                f"(valid values: {sorted(_VALID_LABEL_TYPES)}). Provide the column or "
                "pass --label_type explicitly so binding vs site_specific evidence is "
                "never conflated."
            )
        ldf["label_type"] = label_type_override

    ldf["id"] = ldf["id"].astype(str)
    ldf["label_type"] = ldf["label_type"].astype(str).str.strip().str.lower()
    invalid_types = set(ldf["label_type"].unique()) - _VALID_LABEL_TYPES
    if invalid_types:
        raise ValueError(
            f"Invalid label_type value(s) in {labels_csv}: {sorted(invalid_types)}. "
            f"Allowed values: {sorted(_VALID_LABEL_TYPES)}."
        )

    # Parse binary labels strictly
    def _parse_binary(v: Any) -> int:
        if isinstance(v, (bool, np.bool_)):
            return int(v)
        if isinstance(v, (int, np.integer)) and int(v) in (0, 1):
            return int(v)
        if isinstance(v, (float, np.floating)) and v in (0.0, 1.0):
            return int(v)
        s = str(v).strip().lower()
        if s in {"1", "true", "yes", "hit", "positive"}:
            return 1
        if s in {"0", "false", "no", "miss", "negative"}:
            return 0
        raise ValueError(f"Non-binary label value encountered: {v!r}")

    ldf["label_bin"] = [_parse_binary(v) for v in ldf["label"]]

    def _eval_one_backend(
        bdf: pd.DataFrame | None,
        sub_labels: pd.DataFrame,
        score_cols: tuple[str, ...],
    ) -> dict[str, Any] | None:
        if bdf is None or bdf.empty:
            return None
        indexed = bdf.copy()
        indexed["id"] = indexed["id"].astype(str)
        indexed = indexed.drop_duplicates(subset=["id"]).set_index("id")
        ranks = _rank_series_from_df(indexed, score_cols)

        merged = sub_labels.copy()
        merged["rank"] = merged["id"].map(ranks)
        scored = merged.dropna(subset=["rank"]).sort_values("rank", ascending=True)
        n_total = len(scored)
        if n_total == 0:
            return {
                "n_labeled_scored": 0,
                "k": 0,
                "n_positives_total": 0,
                "base_rate": float("nan"),
                "top_k_hits": 0,
                "top_k_precision": float("nan"),
                "top_k_recall": float("nan"),
                "top_k_enrichment": float("nan"),
            }

        eff_k = min(int(top_k), n_total)
        top_slice = scored.iloc[:eff_k]
        n_pos = int(scored["label_bin"].sum())
        base_rate = float(n_pos / n_total)
        top_hits = int(top_slice["label_bin"].sum())
        precision = float(top_hits / eff_k) if eff_k > 0 else float("nan")
        recall = float(top_hits / n_pos) if n_pos > 0 else float("nan")
        enrichment = float(precision / base_rate) if base_rate > 0.0 else float("nan")
        return {
            "n_labeled_scored": n_total,
            "requested_k": int(top_k),
            "effective_k": eff_k,
            "n_positives_total": n_pos,
            "base_rate": base_rate,
            "top_k_hits": top_hits,
            "top_k_precision": precision,
            "top_k_recall": recall,
            "top_k_enrichment": enrichment,
        }

    results_by_type: dict[str, Any] = {}
    for ltype in sorted(ldf["label_type"].unique()):
        sub = ldf[ldf["label_type"] == ltype]
        scope_desc = (
            "site_specific_binding (experimental evidence of binding at the target site)"
            if ltype == "site_specific"
            else "general_binding_only (experimental binding without site-specificity confirmation)"
        )
        results_by_type[ltype] = {
            "evidence_scope": scope_desc,
            "n_labels_in_csv": int(len(sub)),
            "stock": _eval_one_backend(
                stock_df,
                sub,
                ("design_to_target_iptm", "design_iptm", "design_ptm"),
            ),
            "nucleo": _eval_one_backend(
                nucleo_df,
                sub,
                (
                    "nucleo_ranking_score",
                    "nucleo_design_to_target_iptm",
                    "nucleo_iptm",
                    "nucleo_ptm",
                ),
            ),
        }

    return {
        "labels_csv": str(labels_csv.resolve()),
        "top_k_budget": int(top_k),
        "by_label_type": results_by_type,
    }


def compare_backends(
    *,
    stock_dir: Path,
    nucleo_dir: Path,
    out_dir: Path,
    groundtruth_dir: Path | None = None,
    labels_csv: Path | None = None,
    label_type: str | None = None,
    site_residues_spec: str | None = None,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare paired stock (Boltz-2) and Nucleo backend outputs."""
    stock_info = _load_backend_run_info(stock_dir, "stock_boltz2")
    nucleo_info = _load_backend_run_info(nucleo_dir, "nucleo")

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stock_df: pd.DataFrame | None = stock_info["metrics_df"]
    nucleo_df: pd.DataFrame | None = nucleo_info["metrics_df"]

    stock_by_id: dict[str, pd.Series] = {}
    if stock_df is not None and "id" in stock_df.columns:
        stock_by_id = {str(r["id"]): r for _, r in stock_df.iterrows()}

    nucleo_by_id: dict[str, pd.Series] = {}
    if nucleo_df is not None and "id" in nucleo_df.columns:
        nucleo_by_id = {str(r["id"]): r for _, r in nucleo_df.iterrows()}

    # Collect union of all design IDs across CSVs, refold CIFs, manifests, and groundtruth
    all_ids: set[str] = set(stock_by_id.keys()) | set(nucleo_by_id.keys())
    for info in (stock_info, nucleo_info):
        if info["refold_cif_dir"] is not None:
            all_ids.update(p.stem for p in info["refold_cif_dir"].glob("*.cif"))
        if info["manifest"] is not None:
            all_ids.update(info["manifest"].get("succeeded_design_ids", []))
            all_ids.update(info["manifest"].get("failed_design_ids", {}).keys())

    gt_dir_resolved = (
        Path(groundtruth_dir).expanduser().resolve()
        if groundtruth_dir is not None
        else None
    )
    if gt_dir_resolved is not None:
        all_ids.update(p.stem for p in gt_dir_resolved.glob("*.cif"))

    sorted_ids = sorted(all_ids)
    parsed_site_override = (
        parse_site_residues_spec(site_residues_spec)
        if site_residues_spec is not None
        else None
    )

    nucleo_manifest = nucleo_info["manifest"] or {}
    nucleo_runtimes = nucleo_manifest.get("per_design_runtime_sec", {})
    nucleo_failed_map = nucleo_manifest.get("failed_design_ids", {})
    stock_manifest = stock_info["manifest"] or {}
    stock_runtimes = stock_manifest.get("per_design_runtime_sec", {})
    stock_failed_map = stock_manifest.get("failed_design_ids", {})

    rows: list[dict[str, Any]] = []
    for did in sorted_ids:
        s_row = stock_by_id.get(did)
        n_row = nucleo_by_id.get(did)

        s_cif = (
            stock_info["refold_cif_dir"] / f"{did}.cif"
            if stock_info["refold_cif_dir"] is not None
            else None
        )
        if s_cif is not None and not s_cif.is_file():
            s_cif = None

        n_cif = (
            nucleo_info["refold_cif_dir"] / f"{did}.cif"
            if nucleo_info["refold_cif_dir"] is not None
            else None
        )
        if n_cif is not None and not n_cif.is_file():
            n_cif = None

        meta_npz: Path | None = None
        for info in (stock_info, nucleo_info):
            if info["design_dir"] is not None:
                cand_npz = info["design_dir"] / f"{did}.npz"
                if cand_npz.is_file():
                    meta_npz = cand_npz
                    break

        rec: dict[str, Any] = {
            "id": did,
            "stock_succeeded": bool(s_cif is not None or s_row is not None)
            and did not in stock_failed_map,
            "nucleo_succeeded": bool(n_cif is not None or n_row is not None)
            and did not in nucleo_failed_map,
        }

        # Pull stock metrics
        for col in (
            "final_rank",
            "design_to_target_iptm",
            "design_iptm",
            "design_ptm",
            "min_design_to_target_pae",
            "filter_rmsd",
            "refolded_site_rna_contact_fraction",
            "refolded_site_contact_precision",
            "refolded_rna_aligned_peptide_bb_rmsd",
            "refolded_rna_align_rmsd",
        ):
            rec[f"stock_{col}"] = (
                _safe_float(s_row[col])
                if (s_row is not None and col in s_row.index)
                else float("nan")
            )

        # Pull nucleo metrics
        for col in (
            "final_rank",
            "nucleo_ranking_score",
            "nucleo_iptm",
            "nucleo_design_to_target_iptm",
            "nucleo_ptm",
            "nucleo_ptm_rna",
            "nucleo_plddt",
            "nucleo_gpde",
            "nucleo_has_clash",
            "filter_rmsd",
            "refolded_site_rna_contact_fraction",
            "refolded_site_contact_precision",
            "refolded_rna_aligned_peptide_bb_rmsd",
            "refolded_rna_align_rmsd",
        ):
            out_col = col if col.startswith("nucleo_") else f"nucleo_{col}"
            rec[out_col] = (
                _safe_float(n_row[col])
                if (n_row is not None and col in n_row.index)
                else float("nan")
            )

        # Runtime per candidate
        s_rt = _safe_float(stock_runtimes.get(did))
        if math.isnan(s_rt) and s_row is not None:
            for rt_col in ("folding_runtime_sec", "runtime_sec"):
                if rt_col in s_row.index:
                    s_rt = _safe_float(s_row[rt_col])
                    break
        rec["stock_runtime_sec"] = s_rt

        n_rt = _safe_float(nucleo_runtimes.get(did))
        if math.isnan(n_rt) and n_row is not None and "nucleo_runtime_sec" in n_row.index:
            n_rt = _safe_float(n_row["nucleo_runtime_sec"])
        rec["nucleo_runtime_sec"] = n_rt

        # Cross-backend pose agreement (RNA-aligned peptide BB RMSD between stock refold and Nucleo refold)
        cross_pep_rmsd = float("nan")
        cross_rna_rmsd = float("nan")
        if s_cif is not None and n_cif is not None:
            cross_metrics = compute_refolded_site_metrics_from_cifs(
                design_cif=s_cif,
                refolded_cif=n_cif,
                site_residues=parsed_site_override,
                metadata_npz=meta_npz,
                contact_cutoff=contact_cutoff,
            )
            cross_pep_rmsd = float(cross_metrics["refolded_rna_aligned_peptide_bb_rmsd"])
            cross_rna_rmsd = float(cross_metrics["refolded_rna_align_rmsd"])
        rec["cross_backend_rna_aligned_peptide_bb_rmsd"] = cross_pep_rmsd
        rec["cross_backend_rna_align_rmsd"] = cross_rna_rmsd

        # Experimental recovery against groundtruth/<id>.cif if provided
        if gt_dir_resolved is not None:
            gt_cif = gt_dir_resolved / f"{did}.cif"
            gt_site_json = gt_dir_resolved / f"{did}_site.json"
            if gt_cif.is_file():
                gt_site_residues: set[tuple[str, int]] | None = parsed_site_override
                rna_chains_gt: set[str] | None = None
                binder_chains_gt: set[str] | None = None
                if gt_site_json.is_file():
                    smeta = json.loads(gt_site_json.read_text(encoding="utf-8"))
                    if gt_site_residues is None and smeta.get("site_residues"):
                        gt_site_residues = {
                            (str(ch), int(r)) for ch, r in smeta["site_residues"]
                        }
                    if smeta.get("rna_chain"):
                        rna_chains_gt = {str(smeta["rna_chain"])}
                    if smeta.get("binder_chain"):
                        binder_chains_gt = {str(smeta["binder_chain"])}
                elif gt_site_residues is None:
                    # Derive ground-truth <= cutoff RNA contacts directly from groundtruth CIF
                    gt_doc = gemmi.cif.read(str(gt_cif))
                    gt_st = gemmi.make_structure_from_block(gt_doc.sole_block())
                    rna_ch_obj = next(
                        (
                            c
                            for c in gt_st[0]
                            if len(c.get_polymer()) > 0
                            and c.get_polymer().check_polymer_type()
                            == gemmi.PolymerType.Rna
                        ),
                        None,
                    )
                    pep_ch_obj = next(
                        (
                            c
                            for c in gt_st[0]
                            if len(c.get_polymer()) > 0
                            and c.get_polymer().check_polymer_type()
                            == gemmi.PolymerType.PeptideL
                        ),
                        None,
                    )
                    if rna_ch_obj is not None and pep_ch_obj is not None:
                        r_res = list(rna_ch_obj.get_polymer())
                        p_res = list(pep_ch_obj.get_polymer())
                        c_idx = _compute_rna_contact_indices(
                            r_res, p_res, contact_cutoff=contact_cutoff
                        )
                        gt_site_residues = {
                            (rna_ch_obj.name, int(r_res[i - 1].seqid.num))
                            for i in c_idx
                        }
                        rna_chains_gt = {rna_ch_obj.name}
                        binder_chains_gt = {pep_ch_obj.name}

                for prefix, pred_cif in (("stock", s_cif), ("nucleo", n_cif)):
                    if pred_cif is not None:
                        gm = compute_refolded_site_metrics_from_cifs(
                            design_cif=gt_cif,
                            refolded_cif=pred_cif,
                            rna_chains=rna_chains_gt,
                            peptide_chains=binder_chains_gt,
                            site_residues=gt_site_residues,
                            contact_cutoff=contact_cutoff,
                        )
                        recall = float(gm["refolded_site_rna_contact_fraction"])
                        prec = float(gm["refolded_site_contact_precision"])
                        rec[f"{prefix}_exp_contact_recall"] = recall
                        rec[f"{prefix}_exp_contact_precision"] = prec
                        rec[f"{prefix}_exp_contact_f1"] = _f1_score(prec, recall)
                        rec[f"{prefix}_exp_rna_aligned_binder_bb_rmsd"] = float(
                            gm["refolded_rna_aligned_peptide_bb_rmsd"]
                        )
                        rec[f"{prefix}_exp_rna_align_rmsd"] = float(
                            gm["refolded_rna_align_rmsd"]
                        )
                    else:
                        rec[f"{prefix}_exp_contact_recall"] = float("nan")
                        rec[f"{prefix}_exp_contact_precision"] = float("nan")
                        rec[f"{prefix}_exp_contact_f1"] = float("nan")
                        rec[f"{prefix}_exp_rna_aligned_binder_bb_rmsd"] = float("nan")
                        rec[f"{prefix}_exp_rna_align_rmsd"] = float("nan")

        rows.append(rec)

    paired_df = pd.DataFrame(rows)

    # Compute rank correlations, top-k overlap, and largest disagreements
    if not paired_df.empty:
        s_indexed = (
            stock_df.assign(id=stock_df["id"].astype(str))
            .drop_duplicates(subset=["id"])
            .set_index("id")
            if (stock_df is not None and "id" in stock_df.columns)
            else pd.DataFrame()
        )
        n_indexed = (
            nucleo_df.assign(id=nucleo_df["id"].astype(str))
            .drop_duplicates(subset=["id"])
            .set_index("id")
            if (nucleo_df is not None and "id" in nucleo_df.columns)
            else pd.DataFrame()
        )
        s_rank_map = _rank_series_from_df(
            s_indexed, ("design_to_target_iptm", "design_iptm", "design_ptm")
        )
        n_rank_map = _rank_series_from_df(
            n_indexed,
            (
                "nucleo_ranking_score",
                "nucleo_design_to_target_iptm",
                "nucleo_iptm",
                "nucleo_ptm",
            ),
        )
        paired_df["stock_eval_rank"] = paired_df["id"].map(s_rank_map)
        paired_df["nucleo_eval_rank"] = paired_df["id"].map(n_rank_map)
        paired_df["abs_rank_disagreement"] = (
            paired_df["stock_eval_rank"] - paired_df["nucleo_eval_rank"]
        ).abs()
    else:
        paired_df["stock_eval_rank"] = pd.Series(dtype=float)
        paired_df["nucleo_eval_rank"] = pd.Series(dtype=float)
        paired_df["abs_rank_disagreement"] = pd.Series(dtype=float)

    both_ranked = paired_df.dropna(subset=["stock_eval_rank", "nucleo_eval_rank"])
    spearman_r = spearman_p = kendall_tau = kendall_p = float("nan")
    if len(both_ranked) >= 2:
        sr = stats.spearmanr(
            both_ranked["stock_eval_rank"], both_ranked["nucleo_eval_rank"]
        )
        kt = stats.kendalltau(
            both_ranked["stock_eval_rank"], both_ranked["nucleo_eval_rank"]
        )
        spearman_r = float(sr.statistic)
        spearman_p = float(sr.pvalue)
        kendall_tau = float(kt.statistic)
        kendall_p = float(kt.pvalue)

    eff_top_k = min(int(top_k), len(both_ranked))
    top_k_overlap = 0
    top_k_jaccard = float("nan")
    if eff_top_k > 0:
        stock_top = set(
            both_ranked.sort_values("stock_eval_rank").iloc[:eff_top_k]["id"]
        )
        nucleo_top = set(
            both_ranked.sort_values("nucleo_eval_rank").iloc[:eff_top_k]["id"]
        )
        top_k_overlap = len(stock_top & nucleo_top)
        union_n = len(stock_top | nucleo_top)
        top_k_jaccard = float(top_k_overlap / union_n) if union_n > 0 else float("nan")

    # Largest disagreements (by rank difference, then cross-backend pose RMSD)
    disagreements: list[dict[str, Any]] = []
    if not paired_df.empty:
        sort_df = paired_df.copy()
        sort_df["_rank_sort"] = sort_df["abs_rank_disagreement"].fillna(-1.0)
        sort_df["_pose_sort"] = sort_df[
            "cross_backend_rna_aligned_peptide_bb_rmsd"
        ].fillna(-1.0)
        for _, r in (
            sort_df.sort_values(
                by=["_rank_sort", "_pose_sort"], ascending=[False, False]
            )
            .head(10)
            .iterrows()
        ):
            disagreements.append(
                {
                    "id": str(r["id"]),
                    "stock_eval_rank": _safe_float(r["stock_eval_rank"]),
                    "nucleo_eval_rank": _safe_float(r["nucleo_eval_rank"]),
                    "abs_rank_disagreement": _safe_float(r["abs_rank_disagreement"]),
                    "cross_backend_rna_aligned_peptide_bb_rmsd": _safe_float(
                        r["cross_backend_rna_aligned_peptide_bb_rmsd"]
                    ),
                }
            )

    def _col_summary(col: str) -> dict[str, float | int]:
        if col not in paired_df.columns:
            return {"count": 0, "mean": float("nan"), "median": float("nan")}
        vals = pd.to_numeric(paired_df[col], errors="coerce").dropna()
        if vals.empty:
            return {"count": 0, "mean": float("nan"), "median": float("nan")}
        return {
            "count": int(len(vals)),
            "mean": float(vals.mean()),
            "median": float(vals.median()),
        }

    # Experimental recovery aggregate summary (when groundtruth provided)
    experimental_summary: dict[str, Any] | None = None
    if gt_dir_resolved is not None:
        experimental_summary = {
            "groundtruth_dir": str(gt_dir_resolved),
            "stock": {
                "exp_contact_recall": _col_summary("stock_exp_contact_recall"),
                "exp_contact_precision": _col_summary("stock_exp_contact_precision"),
                "exp_contact_f1": _col_summary("stock_exp_contact_f1"),
                "exp_rna_aligned_binder_bb_rmsd": _col_summary(
                    "stock_exp_rna_aligned_binder_bb_rmsd"
                ),
                "exp_rna_align_rmsd": _col_summary("stock_exp_rna_align_rmsd"),
            },
            "nucleo": {
                "exp_contact_recall": _col_summary("nucleo_exp_contact_recall"),
                "exp_contact_precision": _col_summary("nucleo_exp_contact_precision"),
                "exp_contact_f1": _col_summary("nucleo_exp_contact_f1"),
                "exp_rna_aligned_binder_bb_rmsd": _col_summary(
                    "nucleo_exp_rna_aligned_binder_bb_rmsd"
                ),
                "exp_rna_align_rmsd": _col_summary("nucleo_exp_rna_align_rmsd"),
            },
        }

    # Labeled evaluation (when labels CSV provided)
    labeled_summary: dict[str, Any] | None = None
    if labels_csv is not None:
        labeled_summary = _compute_labeled_evaluation(
            labels_csv=Path(labels_csv),
            stock_df=stock_df,
            nucleo_df=nucleo_df,
            top_k=int(top_k),
            label_type_override=label_type,
        )

    summary: dict[str, Any] = {
        "evaluation_disclaimer": (
            "Unlabeled structural comparison metrics measure cross-backend pose "
            "agreement and design site retention; they are NOT experimental "
            "binding hit-rate claims."
        ),
        "stock_dir": str(stock_info["run_dir"]),
        "nucleo_dir": str(nucleo_info["run_dir"]),
        "n_designs_total": int(len(paired_df)),
        "stock_succeeded_count": int(paired_df["stock_succeeded"].sum())
        if not paired_df.empty
        else 0,
        "stock_failed_count": int((~paired_df["stock_succeeded"]).sum())
        if not paired_df.empty
        else 0,
        "nucleo_succeeded_count": int(paired_df["nucleo_succeeded"].sum())
        if not paired_df.empty
        else 0,
        "nucleo_failed_count": int((~paired_df["nucleo_succeeded"]).sum())
        if not paired_df.empty
        else 0,
        "unlabeled_structural_comparison": {
            "cross_backend_rna_aligned_peptide_bb_rmsd": _col_summary(
                "cross_backend_rna_aligned_peptide_bb_rmsd"
            ),
            "cross_backend_rna_align_rmsd": _col_summary(
                "cross_backend_rna_align_rmsd"
            ),
            "stock_site_retention": {
                "refolded_site_rna_contact_fraction": _col_summary(
                    "stock_refolded_site_rna_contact_fraction"
                ),
                "refolded_site_contact_precision": _col_summary(
                    "stock_refolded_site_contact_precision"
                ),
                "refolded_rna_aligned_peptide_bb_rmsd": _col_summary(
                    "stock_refolded_rna_aligned_peptide_bb_rmsd"
                ),
            },
            "nucleo_site_retention": {
                "refolded_site_rna_contact_fraction": _col_summary(
                    "nucleo_refolded_site_rna_contact_fraction"
                ),
                "refolded_site_contact_precision": _col_summary(
                    "nucleo_refolded_site_contact_precision"
                ),
                "refolded_rna_aligned_peptide_bb_rmsd": _col_summary(
                    "nucleo_refolded_rna_aligned_peptide_bb_rmsd"
                ),
            },
            "rank_agreement": {
                "n_both_ranked": int(len(both_ranked)),
                "spearman_r": spearman_r,
                "spearman_p": spearman_p,
                "kendall_tau": kendall_tau,
                "kendall_p": kendall_p,
                "top_k": eff_top_k,
                "top_k_overlap_count": top_k_overlap,
                "top_k_jaccard": top_k_jaccard,
            },
            "largest_disagreements": disagreements,
        },
        "runtime_sec_per_candidate": {
            "stock": _col_summary("stock_runtime_sec"),
            "nucleo": _col_summary("nucleo_runtime_sec"),
        },
        "experimental_recovery": experimental_summary,
        "labeled_evaluation": labeled_summary,
    }

    # Write CSV, JSON, and Markdown outputs
    csv_path = out_dir / "paired_comparison.csv"
    json_path = out_dir / "comparison_summary.json"
    md_path = out_dir / "comparison_summary.md"

    paired_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_summary(summary), encoding="utf-8")

    return {
        "summary": summary,
        "paired_csv": str(csv_path),
        "summary_json": str(json_path),
        "summary_md": str(md_path),
    }


def _fmt_num(val: float, digits: int = 3) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:.{digits}f}"


def _render_markdown_summary(summary: dict[str, Any]) -> str:
    """Render a concise Markdown report for stock vs Nucleo comparison."""
    lines: list[str] = [
        "# Stock (Boltz-2) vs Nucleo Refolding Backend Comparison",
        "",
        f"> **Scope note:** {summary['evaluation_disclaimer']}",
        "",
        "## Run Overview",
        "",
        "| Metric | Stock (Boltz-2) | Nucleo |",
        "| --- | ---: | ---: |",
        f"| Total designs | {summary['n_designs_total']} | {summary['n_designs_total']} |",
        f"| Succeeded | {summary['stock_succeeded_count']} | {summary['nucleo_succeeded_count']} |",
        f"| Failed | {summary['stock_failed_count']} | {summary['nucleo_failed_count']} |",
        f"| Mean runtime / candidate (s) | {_fmt_num(summary['runtime_sec_per_candidate']['stock']['mean'], 2)} | {_fmt_num(summary['runtime_sec_per_candidate']['nucleo']['mean'], 2)} |",
        "",
    ]

    unlab = summary["unlabeled_structural_comparison"]
    ra = unlab["rank_agreement"]
    lines.extend(
        [
            "## Unlabeled Structural Comparison (Not Experimental Binding Hit-Rate)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Cross-backend RNA-aligned peptide BB RMSD (mean / median, Å) | {_fmt_num(unlab['cross_backend_rna_aligned_peptide_bb_rmsd']['mean'])} / {_fmt_num(unlab['cross_backend_rna_aligned_peptide_bb_rmsd']['median'])} |",
            f"| Cross-backend RNA fold align RMSD (mean / median, Å) | {_fmt_num(unlab['cross_backend_rna_align_rmsd']['mean'])} / {_fmt_num(unlab['cross_backend_rna_align_rmsd']['median'])} |",
            f"| Rank correlation Spearman r (n={ra['n_both_ranked']}) | {_fmt_num(ra['spearman_r'])} (p={_fmt_num(ra['spearman_p'], 4)}) |",
            f"| Rank correlation Kendall tau | {_fmt_num(ra['kendall_tau'])} (p={_fmt_num(ra['kendall_p'], 4)}) |",
            f"| Top-{ra['top_k']} overlap / Jaccard | {ra['top_k_overlap_count']}/{ra['top_k']} ({_fmt_num(ra['top_k_jaccard'])}) |",
            "",
            "### Site Retention to Design (Mean / Median)",
            "",
            "| Site Metric | Stock (Boltz-2) | Nucleo |",
            "| --- | ---: | ---: |",
            f"| `refolded_site_rna_contact_fraction` | {_fmt_num(unlab['stock_site_retention']['refolded_site_rna_contact_fraction']['mean'])} / {_fmt_num(unlab['stock_site_retention']['refolded_site_rna_contact_fraction']['median'])} | {_fmt_num(unlab['nucleo_site_retention']['refolded_site_rna_contact_fraction']['mean'])} / {_fmt_num(unlab['nucleo_site_retention']['refolded_site_rna_contact_fraction']['median'])} |",
            f"| `refolded_site_contact_precision` | {_fmt_num(unlab['stock_site_retention']['refolded_site_contact_precision']['mean'])} / {_fmt_num(unlab['stock_site_retention']['refolded_site_contact_precision']['median'])} | {_fmt_num(unlab['nucleo_site_retention']['refolded_site_contact_precision']['mean'])} / {_fmt_num(unlab['nucleo_site_retention']['refolded_site_contact_precision']['median'])} |",
            f"| `refolded_rna_aligned_peptide_bb_rmsd` (Å) | {_fmt_num(unlab['stock_site_retention']['refolded_rna_aligned_peptide_bb_rmsd']['mean'])} / {_fmt_num(unlab['stock_site_retention']['refolded_rna_aligned_peptide_bb_rmsd']['median'])} | {_fmt_num(unlab['nucleo_site_retention']['refolded_rna_aligned_peptide_bb_rmsd']['mean'])} / {_fmt_num(unlab['nucleo_site_retention']['refolded_rna_aligned_peptide_bb_rmsd']['median'])} |",
            "",
        ]
    )

    exp = summary.get("experimental_recovery")
    if exp is not None:
        lines.extend(
            [
                "## Experimental Recovery Against Ground Truth",
                "",
                "| Metric (Mean / Median) | Stock (Boltz-2) | Nucleo |",
                "| --- | ---: | ---: |",
                f"| Experimental RNA contact recall (<= 5 Å) | {_fmt_num(exp['stock']['exp_contact_recall']['mean'])} / {_fmt_num(exp['stock']['exp_contact_recall']['median'])} | {_fmt_num(exp['nucleo']['exp_contact_recall']['mean'])} / {_fmt_num(exp['nucleo']['exp_contact_recall']['median'])} |",
                f"| Experimental RNA contact precision (<= 5 Å) | {_fmt_num(exp['stock']['exp_contact_precision']['mean'])} / {_fmt_num(exp['stock']['exp_contact_precision']['median'])} | {_fmt_num(exp['nucleo']['exp_contact_precision']['mean'])} / {_fmt_num(exp['nucleo']['exp_contact_precision']['median'])} |",
                f"| Experimental RNA contact F1 | {_fmt_num(exp['stock']['exp_contact_f1']['mean'])} / {_fmt_num(exp['stock']['exp_contact_f1']['median'])} | {_fmt_num(exp['nucleo']['exp_contact_f1']['mean'])} / {_fmt_num(exp['nucleo']['exp_contact_f1']['median'])} |",
                f"| RNA-aligned binder BB RMSD to ground truth (Å) | {_fmt_num(exp['stock']['exp_rna_aligned_binder_bb_rmsd']['mean'])} / {_fmt_num(exp['stock']['exp_rna_aligned_binder_bb_rmsd']['median'])} | {_fmt_num(exp['nucleo']['exp_rna_aligned_binder_bb_rmsd']['mean'])} / {_fmt_num(exp['nucleo']['exp_rna_aligned_binder_bb_rmsd']['median'])} |",
                f"| RNA fold alignment RMSD (Å) | {_fmt_num(exp['stock']['exp_rna_align_rmsd']['mean'])} / {_fmt_num(exp['stock']['exp_rna_align_rmsd']['median'])} | {_fmt_num(exp['nucleo']['exp_rna_align_rmsd']['mean'])} / {_fmt_num(exp['nucleo']['exp_rna_align_rmsd']['median'])} |",
                "",
            ]
        )

    lab = summary.get("labeled_evaluation")
    if lab is not None:
        lines.extend(
            [
                f"## Labeled Experimental Evaluation (Budget k={lab['top_k_budget']})",
                "",
            ]
        )
        for ltype, info in lab["by_label_type"].items():
            lines.append(f"### Label Type: `{ltype}` — {info['evidence_scope']}")
            lines.append("")
            lines.append("| Backend | Scored | Positives | Base Rate | Top-k Hits | Top-k Precision | Top-k Enrichment |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for bname in ("stock", "nucleo"):
                b = info.get(bname)
                if b is None:
                    lines.append(f"| {bname} | N/A | N/A | N/A | N/A | N/A | N/A |")
                else:
                    lines.append(
                        f"| {bname} | {b['n_labeled_scored']} | {b['n_positives_total']} | "
                        f"{_fmt_num(b['base_rate'])} | {b['top_k_hits']}/{b.get('effective_k', 0)} | "
                        f"{_fmt_num(b['top_k_precision'])} | {_fmt_num(b['top_k_enrichment'], 2)}x |"
                    )
            lines.append("")

    return "\n".join(lines) + "\n"


def cmd_compare_backends(args: argparse.Namespace) -> int:
    result = compare_backends(
        stock_dir=Path(args.stock_dir),
        nucleo_dir=Path(args.nucleo_dir),
        out_dir=Path(args.out_dir),
        groundtruth_dir=Path(args.groundtruth_dir) if args.groundtruth_dir else None,
        labels_csv=Path(args.labels_csv) if args.labels_csv else None,
        label_type=args.label_type,
        site_residues_spec=args.site_residues,
        contact_cutoff=float(args.contact_cutoff),
        top_k=int(args.top_k),
    )
    print(f"Wrote paired CSV:      {result['paired_csv']}")
    print(f"Wrote JSON summary:    {result['summary_json']}")
    print(f"Wrote Markdown report: {result['summary_md']}")
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate BoltzGen stock (Boltz-2) vs Nucleo RNA-peptide refolding backends."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare-experimental
    p_prep = subparsers.add_parser(
        "prepare-experimental",
        help="Prepare leakage-free experimental RNA-peptide/protein recovery candidates.",
    )
    p_prep.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to panel_manifest.json describing curated PDB complexes.",
    )
    p_prep.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional subset of target IDs from --manifest to prepare.",
    )
    p_prep.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Optional subset of manifest categories (e.g. post_cutoff_experimental).",
    )
    p_prep.add_argument("--cif", type=Path, default=None, help="Single input mmCIF path.")
    p_prep.add_argument("--target_id", type=str, default=None, help="ID for single input CIF.")
    p_prep.add_argument("--rna_chain", type=str, default=None, help="RNA chain ID for single CIF.")
    p_prep.add_argument("--binder_chain", type=str, default=None, help="Peptide/protein chain ID.")
    p_prep.add_argument(
        "--out_dir",
        type=Path,
        required=True,
        help="Output directory for groundtruth/ and saved_candidates/.",
    )
    p_prep.add_argument(
        "--contact_cutoff",
        type=float,
        default=DEFAULT_CONTACT_CUTOFF_ANGSTROM,
        help="Heavy-atom contact cutoff in Å for ground-truth RNA site definition (default: 5.0).",
    )
    p_prep.add_argument(
        "--decoy_displacement",
        type=float,
        default=120.0,
        help="Minimum displacement in Å for synthetic decoy binder coordinates (default: 120.0).",
    )
    p_prep.set_defaults(func=cmd_prepare_experimental)

    # verify-ranked-cif
    p_ver = subparsers.add_parser(
        "verify-ranked-cif",
        help="Independently verify final ranked CIF poses and recomputed site metrics.",
    )
    p_ver.add_argument(
        "--run_dir",
        type=Path,
        required=True,
        help="Completed BoltzGen output directory.",
    )
    p_ver.add_argument(
        "--ranked_subdir",
        type=str,
        default=None,
        help="Optional specific subdirectory under final_ranked_designs/ to check.",
    )
    p_ver.add_argument(
        "--site_residues",
        type=str,
        default=None,
        help="Optional explicit RNA site residues spec (e.g. 'A:4-10,21-30').",
    )
    p_ver.add_argument(
        "--contact_cutoff",
        type=float,
        default=DEFAULT_CONTACT_CUTOFF_ANGSTROM,
        help="Heavy-atom contact distance cutoff in Å (default: 5.0).",
    )
    p_ver.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Absolute tolerance for CSV vs recomputed site metrics (default: 1e-4).",
    )
    p_ver.add_argument(
        "--coord_atol",
        type=float,
        default=1e-3,
        help="Coordinate match tolerance in Å for ranked CIF vs refold_cif (default: 1e-3).",
    )
    p_ver.add_argument(
        "--out_json",
        type=Path,
        default=None,
        help="Optional path to save detailed JSON verification report.",
    )
    p_ver.set_defaults(func=cmd_verify_ranked_cif)

    # compare-backends
    p_cmp = subparsers.add_parser(
        "compare-backends",
        help="Compare paired stock (Boltz-2) and Nucleo backend output directories.",
    )
    p_cmp.add_argument("--stock_dir", type=Path, required=True, help="Stock Boltz-2 run dir.")
    p_cmp.add_argument("--nucleo_dir", type=Path, required=True, help="Nucleo run dir.")
    p_cmp.add_argument("--out_dir", type=Path, required=True, help="Comparison output dir.")
    p_cmp.add_argument(
        "--groundtruth_dir",
        type=Path,
        default=None,
        help="Optional groundtruth/ directory from prepare-experimental for experimental recovery.",
    )
    p_cmp.add_argument(
        "--labels_csv",
        type=Path,
        default=None,
        help="Optional CSV with columns id, label, label_type ('binding' or 'site_specific').",
    )
    p_cmp.add_argument(
        "--label_type",
        choices=sorted(_VALID_LABEL_TYPES),
        default=None,
        help="Optional explicit label_type if labels_csv omits the column.",
    )
    p_cmp.add_argument(
        "--site_residues",
        type=str,
        default=None,
        help="Optional explicit RNA site residues spec (e.g. 'A:4-10,21-30').",
    )
    p_cmp.add_argument(
        "--contact_cutoff",
        type=float,
        default=DEFAULT_CONTACT_CUTOFF_ANGSTROM,
        help="Heavy-atom contact cutoff in Å (default: 5.0).",
    )
    p_cmp.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Selection budget k for top-k overlap and labeled precision/enrichment (default: 10).",
    )
    p_cmp.set_defaults(func=cmd_compare_backends)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
