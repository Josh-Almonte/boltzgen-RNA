"""Site-aware refolding metrics for RNA-peptide complexes.

This module scores refolded RNA-peptide complexes identically across folding
backends (including stock Boltz-2 and Nucleo). All ``refolded_*`` metrics
defined here are evaluated strictly on the **refolded** complex, in contrast to
BoltzGen's ``bindsite_under_*rmsd`` metrics which measure binding-site
adherence on the pre-refold generated pose.

Metric definitions and edge-case conventions
--------------------------------------------
Contact cutoff
    Two residues are in contact iff the minimum Euclidean distance between any
    resolved heavy atom of the refolded RNA nucleotide and any resolved heavy
    atom of the refolded designed peptide is ``<= contact_cutoff`` (default
    ``5.0`` Å, inclusive). Hydrogen and deuterium atoms (atomic number 1,
    element ``H``/``D``) and BoltzGen fake/mask placeholder atoms (``LV``/``FL``)
    are excluded.

Alignment atom selection and RNA-aligned peptide backbone RMSD
    A proper rigid-body transformation ``(R, t)`` with ``det(R) == +1``
    (no reflections) is fitted via Kabsch alignment strictly on corresponding
    resolved RNA alignment atoms present in both the design and refolded
    structures, keyed by ``(chain_id, res_id, atom_name)``.

    Primary RNA alignment atoms are the 7 RNA backbone/sugar atoms:
    ``("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'")``. If fewer than 3
    primary RNA alignment atoms match between design and refold, alignment
    falls back to all corresponding resolved RNA heavy atoms present in both
    structures. If fewer than 3 RNA atoms match even after fallback,
    ``refolded_rna_align_rmsd`` and ``refolded_rna_aligned_peptide_bb_rmsd``
    are ``NaN``.

    The exact RNA-fitted ``(R, t)`` is then applied to the refolded designed
    peptide's corresponding resolved backbone heavy atoms
    ``("N", "CA", "C", "O")`` **without refitting the peptide**, measuring
    whether the peptide remains docked in the designed pose relative to the
    RNA frame.

Denominator definitions and missing-residue handling
    * ``refolded_site_specified_count`` is the total number of specified RNA
      site nucleotides. Missing or unresolved specified site nucleotides in the
      refolded structure remain in this denominator so that unresolved site
      residues can never artificially inflate recall.
    * ``refolded_site_resolved_count`` reports how many specified site
      nucleotides have at least one resolved heavy atom in the refolded
      structure.
    * ``refolded_site_rna_contact_fraction`` (site recall) is
      ``refolded_site_contact_count / refolded_site_specified_count`` when
      ``refolded_site_specified_count > 0``, else ``NaN``.
    * ``refolded_site_contact_precision`` is
      ``refolded_site_contact_count / refolded_rna_contact_count`` when
      ``refolded_site_specified_count > 0`` and
      ``refolded_rna_contact_count > 0``.
    * Missing atoms are excluded from the alignment atom intersection and
      reported via ``refolded_rna_align_atom_count`` and
      ``refolded_peptide_bb_atom_count``.

Zero-contact behavior
    * When a site is specified (``refolded_site_specified_count > 0``) and the
      refolded peptide makes zero heavy-atom contacts with the RNA
      (``refolded_rna_contact_count == 0``),
      ``refolded_site_contact_precision`` is ``0.0`` (and
      ``refolded_site_rna_contact_fraction`` is ``0.0``).
    * When no site is specified (``refolded_site_specified_count == 0``), both
      ``refolded_site_rna_contact_fraction`` and
      ``refolded_site_contact_precision`` are ``NaN``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
import re
from typing import Any

import gemmi
import numpy as np

from boltzgen.data import const
from boltzgen.data.data import Structure, elem_from_name

DEFAULT_CONTACT_CUTOFF_ANGSTROM: float = 5.0
RNA_ALIGNMENT_ATOMS: tuple[str, ...] = ("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'")
PEPTIDE_BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")
SITE_METRIC_KEYS: tuple[str, ...] = (
    "refolded_site_rna_contact_fraction",
    "refolded_site_contact_precision",
    "refolded_rna_aligned_peptide_bb_rmsd",
    "refolded_rna_align_rmsd",
    "refolded_site_contact_count",
    "refolded_rna_contact_count",
    "refolded_site_specified_count",
    "refolded_site_resolved_count",
    "refolded_rna_align_atom_count",
    "refolded_peptide_bb_atom_count",
    "refolded_site_contact_cutoff_angstrom",
)

__all__ = [
    "DEFAULT_CONTACT_CUTOFF_ANGSTROM",
    "PEPTIDE_BACKBONE_ATOMS",
    "RNA_ALIGNMENT_ATOMS",
    "SITE_METRIC_KEYS",
    "apply_rigid_transform",
    "compute_refolded_site_metrics_from_cifs",
    "compute_refolded_site_metrics_from_structures",
    "kabsch_align",
    "parse_site_residues_spec",
]

_SINGLE_INT_RE = re.compile(r"^(-?\d+)$")
_RANGE_INT_RE = re.compile(r"^(-?\d+)\s*-\s*(-?\d+)$")

_RNA_RESNAMES: frozenset[str] = frozenset({"A", "C", "G", "U", "N", "RA", "RC", "RG", "RU"})
_DNA_RESNAMES: frozenset[str] = frozenset({"DA", "DC", "DG", "DT", "DN"})
_PROTEIN_RESNAMES: frozenset[str] = frozenset(const.canonical_tokens) | {"UNK"}
_STANDARD_POLYMER_RESNAMES: frozenset[str] = (
    _RNA_RESNAMES | _DNA_RESNAMES | _PROTEIN_RESNAMES
)
_FAKE_OR_MASK_ELEMENTS: frozenset[str] = frozenset(
    {const.fake_element.upper(), const.mask_element.upper()}
)

ResidueKey = tuple[str, int]
AtomCoordMap = dict[str, np.ndarray]
ResidueAtomMap = dict[ResidueKey, AtomCoordMap]


def kabsch_align(
    mobile: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal proper rigid-body transform ``(R, t)`` mapping mobile to target.

    Finds a proper rotation matrix ``R`` (shape ``(3, 3)``, ``det(R) == +1``)
    and translation vector ``t`` (shape ``(3,)``) minimizing::

        sum_i ||(mobile[i] @ R.T + t) - target[i]||^2

    Reflections are strictly disallowed by enforcing ``det(R) == +1``.

    Parameters
    ----------
    mobile : np.ndarray
        Mobile 3D coordinates of shape ``(N, 3)`` with ``N >= 3``.
    target : np.ndarray
        Target 3D coordinates of shape ``(N, 3)`` with ``N >= 3``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(rotation, translation)`` where ``rotation`` has shape ``(3, 3)``
        and ``translation`` has shape ``(3,)``, both float64.

    Raises
    ------
    ValueError
        If coordinate shapes are invalid, mismatched, non-finite, or have fewer
        than 3 points.
    """
    mobile_arr = np.asarray(mobile, dtype=np.float64)
    target_arr = np.asarray(target, dtype=np.float64)

    if mobile_arr.ndim != 2 or mobile_arr.shape[1] != 3:
        msg = f"Expected mobile coordinates of shape (N, 3), got {mobile_arr.shape}."
        raise ValueError(msg)
    if target_arr.ndim != 2 or target_arr.shape[1] != 3:
        msg = f"Expected target coordinates of shape (N, 3), got {target_arr.shape}."
        raise ValueError(msg)
    if mobile_arr.shape != target_arr.shape:
        msg = (
            "Mobile and target coordinate arrays must have identical shapes; "
            f"got {mobile_arr.shape} vs {target_arr.shape}."
        )
        raise ValueError(msg)
    if mobile_arr.shape[0] < 3:
        msg = f"Kabsch alignment requires at least 3 points, got {mobile_arr.shape[0]}."
        raise ValueError(msg)
    if not (np.all(np.isfinite(mobile_arr)) and np.all(np.isfinite(target_arr))):
        msg = "Mobile and target coordinates must be finite."
        raise ValueError(msg)

    mobile_centroid = mobile_arr.mean(axis=0)
    target_centroid = target_arr.mean(axis=0)

    p = mobile_arr - mobile_centroid
    q = target_arr - target_centroid

    covariance = p.T @ q
    u, _, vt = np.linalg.svd(covariance)
    v = vt.T

    det_sign = float(np.linalg.det(v @ u.T))
    if det_sign < 0.0:
        v = v.copy()
        v[:, -1] *= -1.0

    rotation = v @ u.T
    translation = target_centroid - mobile_centroid @ rotation.T
    return rotation, translation


def apply_rigid_transform(
    coords: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply a rigid-body transform ``coords @ rotation.T + translation``.

    Parameters
    ----------
    coords : np.ndarray
        Coordinates of shape ``(N, 3)``.
    rotation : np.ndarray
        Rotation matrix of shape ``(3, 3)``.
    translation : np.ndarray
        Translation vector of shape ``(3,)``.

    Returns
    -------
    np.ndarray
        Transformed float64 coordinates of shape ``(N, 3)``.
    """
    coords_arr = np.asarray(coords, dtype=np.float64)
    rot_arr = np.asarray(rotation, dtype=np.float64)
    trans_arr = np.asarray(translation, dtype=np.float64)

    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        msg = f"Expected coords of shape (N, 3), got {coords_arr.shape}."
        raise ValueError(msg)
    if rot_arr.shape != (3, 3):
        msg = f"Expected rotation of shape (3, 3), got {rot_arr.shape}."
        raise ValueError(msg)
    if trans_arr.shape != (3,):
        msg = f"Expected translation of shape (3,), got {trans_arr.shape}."
        raise ValueError(msg)

    return coords_arr @ rot_arr.T + trans_arr


def _validate_int_res_id(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"Invalid residue ID {value!r} in {context}; expected an integer."
        raise ValueError(msg)
    return int(value)


def _parse_single_spec_token(token: str) -> set[ResidueKey]:
    parts = token.split(":")
    if len(parts) != 2:
        msg = (
            f"Malformed site residue specification {token!r}; expected "
            "'<chain>:<res_id>' or '<chain>:<start>-<end>'."
        )
        raise ValueError(msg)

    chain_id = parts[0].strip()
    res_part = parts[1].strip()
    if not chain_id:
        msg = f"Empty chain identifier in site residue specification {token!r}."
        raise ValueError(msg)
    if not res_part:
        msg = f"Empty residue selector in site residue specification {token!r}."
        raise ValueError(msg)

    single_match = _SINGLE_INT_RE.match(res_part)
    if single_match is not None:
        return {(chain_id, int(single_match.group(1)))}

    range_match = _RANGE_INT_RE.match(res_part)
    if range_match is not None:
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        if start > end:
            msg = (
                f"Inverted residue range {res_part!r} in site specification {token!r} "
                f"(start {start} > end {end})."
            )
            raise ValueError(msg)
        return {(chain_id, res_id) for res_id in range(start, end + 1)}

    msg = (
        f"Invalid residue number or range {res_part!r} in site specification {token!r}."
    )
    raise ValueError(msg)


def parse_site_residues_spec(
    spec: str | list[str] | dict[str, list[int]] | set[tuple[str, int]] | None,
) -> set[tuple[str, int]]:
    """Parse an RNA binding-site specification into ``set[(chain_id, res_id)]``.

    Supported formats
    -----------------
    * ``None`` -> empty set.
    * ``str``: comma- and/or semicolon-separated chain:residue specs such as
      ``"A:260-266,A:305,B:12-14"`` (whitespace tolerated; ranges are
      inclusive).
    * ``list[str]``: list of string specs whose parsed residues are unioned.
    * ``dict[str, list[int]]``: mapping from chain ID to residue IDs.
    * ``set[tuple[str, int]]``: validated and returned as a fresh set of
      ``(str, int)`` pairs.

    Raises
    ------
    ValueError
        On malformed syntax, inverted ranges, empty chain IDs, or non-integer
        residue numbers.
    """
    if spec is None:
        return set()

    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped:
            return set()
        parsed: set[ResidueKey] = set()
        for raw_token in re.split(r"[,;]", stripped):
            token = raw_token.strip()
            if not token:
                continue
            parsed.update(_parse_single_spec_token(token))
        return parsed

    if isinstance(spec, set):
        parsed = set()
        for item in spec:
            if not (isinstance(item, tuple) and len(item) == 2):
                msg = (
                    f"Invalid site residue entry {item!r}; expected a "
                    "(chain_id, res_id) 2-tuple."
                )
                raise ValueError(msg)
            raw_chain, raw_res = item
            if not isinstance(raw_chain, str) or not raw_chain.strip():
                msg = f"Invalid chain ID {raw_chain!r} in site residue entry {item!r}."
                raise ValueError(msg)
            res_id = _validate_int_res_id(raw_res, f"site residue entry {item!r}")
            parsed.add((raw_chain.strip(), res_id))
        return parsed

    if isinstance(spec, dict):
        parsed = set()
        for raw_chain, res_list in spec.items():
            if not isinstance(raw_chain, str) or not raw_chain.strip():
                msg = f"Invalid chain ID {raw_chain!r} in site specification dict."
                raise ValueError(msg)
            chain_id = raw_chain.strip()
            if isinstance(res_list, (str, bytes)) or not isinstance(res_list, Iterable):
                msg = (
                    f"Expected an iterable of integer residue IDs for chain "
                    f"{chain_id!r}, got {type(res_list).__name__}."
                )
                raise ValueError(msg)
            for raw_res in res_list:
                res_id = _validate_int_res_id(
                    raw_res, f"chain {chain_id!r} site specification"
                )
                parsed.add((chain_id, res_id))
        return parsed

    if isinstance(spec, list):
        parsed = set()
        for entry in spec:
            if not isinstance(entry, str):
                msg = (
                    "List site specification must contain strings; "
                    f"got element of type {type(entry).__name__}: {entry!r}."
                )
                raise ValueError(msg)
            parsed.update(parse_site_residues_spec(entry))
        return parsed

    msg = f"Unsupported site residue specification type: {type(spec).__name__}."
    raise ValueError(msg)


def _to_numpy_1d(arr: Any, name: str) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr)
    if out.ndim != 1:
        msg = f"Expected 1D array for {name}, got shape {out.shape}."
        raise ValueError(msg)
    return out


def _is_hydrogen_or_fake_from_name(atom_name: str, res_name: str) -> bool:
    name = atom_name.strip().upper()
    res = res_name.strip().upper()
    if not name:
        return True
    if any(tok in name for tok in _FAKE_OR_MASK_ELEMENTS):
        return True

    # For standard polymer residues (canonical amino acids and RNA/DNA), heavy
    # atoms are strictly C, N, O, S, P; any atom name whose first non-digit
    # character is H or D is hydrogen/deuterium (e.g. HG in CYS/SER, H1' in RNA).
    if res in _STANDARD_POLYMER_RESNAMES:
        stripped = re.sub(r"^\d+", "", name)
        return bool(stripped) and stripped[0] in {"H", "D"}

    elem = elem_from_name(name, res).strip().upper()
    return elem in {"H", "D"} or elem in _FAKE_OR_MASK_ELEMENTS


def _is_hydrogen_or_fake_structure_atom(
    atom: np.void,
    res_name: str,
    has_element_field: bool,
) -> bool:
    atom_name = str(atom["name"]).strip().upper()
    if not atom_name or any(tok in atom_name for tok in _FAKE_OR_MASK_ELEMENTS):
        return True

    if has_element_field:
        raw_elem = atom["element"]
        if isinstance(raw_elem, (int, np.integer)):
            if int(raw_elem) == 1:
                return True
            if int(raw_elem) > 0:
                return False
        else:
            elem_str = str(raw_elem).strip().upper()
            if elem_str in {"H", "D"} or elem_str in _FAKE_OR_MASK_ELEMENTS:
                return True
            if elem_str:
                return False

    return _is_hydrogen_or_fake_from_name(atom_name, res_name)


def _is_hydrogen_or_fake_gemmi_atom(atom: gemmi.Atom, res_name: str) -> bool:
    atom_name = atom.name.strip().upper()
    if not atom_name or any(tok in atom_name for tok in _FAKE_OR_MASK_ELEMENTS):
        return True

    elem = atom.element
    elem_name = elem.name.strip().upper()
    if elem_name in _FAKE_OR_MASK_ELEMENTS:
        return True
    if elem.atomic_number == 1 or elem_name in {"H", "D"}:
        return True

    is_h_attr = getattr(elem, "is_hydrogen", False)
    is_h = is_h_attr() if callable(is_h_attr) else bool(is_h_attr)
    if is_h:
        return True

    if elem.atomic_number == 0:
        return _is_hydrogen_or_fake_from_name(atom_name, res_name)
    return False


def _get_structure_coords(structure: Structure) -> np.ndarray:
    num_atoms = len(structure.atoms)
    if num_atoms == 0:
        return np.empty((0, 3), dtype=np.float64)

    offset = (
        int(structure.ensemble[0]["atom_coord_idx"])
        if len(structure.ensemble) > 0
        else 0
    )
    if (
        structure.coords is not None
        and len(structure.coords) >= offset + num_atoms
    ):
        return np.asarray(
            structure.coords["coords"][offset : offset + num_atoms],
            dtype=np.float64,
        )
    return np.asarray(structure.atoms["coords"], dtype=np.float64)


def _resolve_structure_per_residue_array(
    structure: Structure,
    array: np.ndarray,
    *,
    name: str,
    reducer: str,
) -> np.ndarray:
    """Map a residue-level or token-level array to length ``len(structure.residues)``.

    Parameters
    ----------
    structure : Structure
        BoltzGen ``Structure`` object.
    array : np.ndarray
        1D array of residue-level or token-level values.
    name : str
        Name of the array for error messages.
    reducer : str
        ``"any_bool"`` for boolean masks, or ``"binding"`` for binding types.
    """
    arr = _to_numpy_1d(array, name)
    num_residues = len(structure.residues)
    if len(arr) == num_residues:
        return arr

    has_chain_mask = len(structure.mask) == len(structure.chains)
    candidate_modes = (
        (False, False),  # all chains, atomize nonpolymer only
        (True, False),   # masked chains, atomize nonpolymer only
        (False, True),   # all chains, atomize all !is_standard
        (True, True),    # masked chains, atomize all !is_standard
        (True, None),    # masked chains, 1 token per residue
    )

    for use_mask, atomize_modified in candidate_modes:
        if use_mask and not has_chain_mask:
            continue
        res_indices: list[int] = []
        token_counts: list[int] = []
        for chain_i, chain in enumerate(structure.chains):
            if use_mask and not bool(structure.mask[chain_i]):
                continue
            res_start = int(chain["res_idx"])
            res_end = res_start + int(chain["res_num"])
            is_nonpoly = int(chain["mol_type"]) == const.chain_type_ids["NONPOLYMER"]
            for global_res_idx in range(res_start, res_end):
                res = structure.residues[global_res_idx]
                if atomize_modified is None:
                    n_tok = 1
                elif is_nonpoly or (atomize_modified and not bool(res["is_standard"])):
                    n_tok = int(res["atom_num"])
                else:
                    n_tok = 1
                res_indices.append(global_res_idx)
                token_counts.append(n_tok)

        if sum(token_counts) == len(arr):
            if reducer == "any_bool":
                out = np.zeros(num_residues, dtype=bool)
                cursor = 0
                for global_res_idx, n_tok in zip(res_indices, token_counts):
                    if n_tok > 0:
                        out[global_res_idx] = bool(np.any(arr[cursor : cursor + n_tok]))
                    cursor += n_tok
                return out

            out = np.full(
                num_residues,
                const.binding_type_ids["UNSPECIFIED"],
                dtype=np.int64,
            )
            cursor = 0
            binding_id = const.binding_type_ids["BINDING"]
            for global_res_idx, n_tok in zip(res_indices, token_counts):
                if n_tok > 0:
                    slice_vals = arr[cursor : cursor + n_tok]
                    if np.any(slice_vals == binding_id):
                        out[global_res_idx] = binding_id
                    else:
                        out[global_res_idx] = int(slice_vals[0])
                cursor += n_tok
            return out

    msg = (
        f"Length mismatch for {name}: got {len(arr)}, which does not match "
        f"residue count ({num_residues}) or any valid token count for the structure."
    )
    raise ValueError(msg)


def _extract_structure_atom_maps(
    structure: Structure,
    *,
    designed_peptide_keys: set[ResidueKey] | None = None,
    designed_rna_keys: set[ResidueKey] | None = None,
    res_design_mask: np.ndarray | None = None,
    res_binding_type: np.ndarray | None = None,
) -> tuple[
    ResidueAtomMap,
    ResidueAtomMap,
    set[ResidueKey],
    set[ResidueKey],
    set[ResidueKey],
]:
    """Extract resolved heavy-atom maps from a BoltzGen ``Structure``.

    Returns
    -------
    tuple
        ``(rna_atoms, peptide_atoms, derived_site_keys,
        derived_designed_peptide_keys, derived_designed_rna_keys)``.
    """
    rna_type = const.chain_type_ids["RNA"]
    protein_type = const.chain_type_ids["PROTEIN"]
    binding_id = const.binding_type_ids["BINDING"]

    coords_all = _get_structure_coords(structure)
    has_element_field = "element" in (structure.atoms.dtype.names or ())

    rna_atoms: ResidueAtomMap = {}
    peptide_atoms: ResidueAtomMap = {}
    derived_site_keys: set[ResidueKey] = set()
    derived_designed_peptide_keys: set[ResidueKey] = set()
    derived_designed_rna_keys: set[ResidueKey] = set()

    for chain in structure.chains:
        chain_name = str(chain["name"]).strip()
        mol_type = int(chain["mol_type"])
        if mol_type not in (rna_type, protein_type):
            continue

        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])

        for global_res_idx in range(res_start, res_end):
            res = structure.residues[global_res_idx]
            res_key: ResidueKey = (chain_name, int(res["res_idx"]) + 1)

            if res_design_mask is not None:
                is_designed = bool(res_design_mask[global_res_idx])
            elif mol_type == protein_type and designed_peptide_keys is not None:
                is_designed = res_key in designed_peptide_keys
            elif mol_type == rna_type and designed_rna_keys is not None:
                is_designed = res_key in designed_rna_keys
            else:
                is_designed = False

            if mol_type == rna_type:
                if is_designed:
                    derived_designed_rna_keys.add(res_key)
                    continue
                if (
                    res_binding_type is not None
                    and int(res_binding_type[global_res_idx]) == binding_id
                ):
                    derived_site_keys.add(res_key)
            else:  # protein_type
                if not is_designed:
                    continue
                derived_designed_peptide_keys.add(res_key)

            if not bool(res["is_present"]):
                continue

            atom_start = int(res["atom_idx"])
            atom_end = atom_start + int(res["atom_num"])
            res_name = str(res["name"]).strip()

            atom_map: AtomCoordMap = {}
            for atom_i in range(atom_start, atom_end):
                atom = structure.atoms[atom_i]
                if not bool(atom["is_present"]):
                    continue
                if _is_hydrogen_or_fake_structure_atom(
                    atom, res_name, has_element_field
                ):
                    continue
                coord = coords_all[atom_i]
                if not np.all(np.isfinite(coord)):
                    continue
                atom_name = str(atom["name"]).strip()
                if atom_name not in atom_map:
                    atom_map[atom_name] = np.asarray(coord, dtype=np.float64)

            if atom_map:
                if mol_type == rna_type:
                    rna_atoms[res_key] = atom_map
                else:
                    peptide_atoms[res_key] = atom_map

    return (
        rna_atoms,
        peptide_atoms,
        derived_site_keys,
        derived_designed_peptide_keys,
        derived_designed_rna_keys,
    )


def _compute_site_metrics_from_atom_maps(
    design_rna_atoms: ResidueAtomMap,
    design_peptide_atoms: ResidueAtomMap,
    refolded_rna_atoms: ResidueAtomMap,
    refolded_peptide_atoms: ResidueAtomMap,
    specified_site_residues: set[ResidueKey],
    *,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
) -> dict[str, float | int]:
    """Compute all site-aware refolding metrics from resolved heavy-atom maps."""
    cutoff = float(contact_cutoff)
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        msg = f"contact_cutoff must be a finite positive number, got {contact_cutoff!r}."
        raise ValueError(msg)

    # 1. Refolded RNA-peptide heavy-atom contacts (<= contact_cutoff Å)
    pep_coord_blocks = [
        np.stack(list(atom_map.values()), axis=0)
        for atom_map in refolded_peptide_atoms.values()
        if atom_map
    ]
    contacted_rna_residues: set[ResidueKey] = set()
    if pep_coord_blocks:
        pep_coords = np.concatenate(pep_coord_blocks, axis=0)
        pep_min = pep_coords.min(axis=0) - (cutoff + 1e-6)
        pep_max = pep_coords.max(axis=0) + (cutoff + 1e-6)

        for res_key, atom_map in refolded_rna_atoms.items():
            if not atom_map:
                continue
            rna_coords = np.stack(list(atom_map.values()), axis=0)
            # Fast bounding-box reject with safety margin so boundary contacts
            # are never pruned.
            if np.any(rna_coords.max(axis=0) < pep_min) or np.any(
                rna_coords.min(axis=0) > pep_max
            ):
                continue
            diff = rna_coords[:, None, :] - pep_coords[None, :, :]
            min_dist = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
            if min_dist <= cutoff:
                contacted_rna_residues.add(res_key)

    rna_contact_count = len(contacted_rna_residues)
    site_contact_count = len(contacted_rna_residues & specified_site_residues)
    site_specified_count = len(specified_site_residues)
    site_resolved_count = sum(
        1 for res_key in specified_site_residues if len(refolded_rna_atoms.get(res_key, ())) > 0
    )

    if site_specified_count > 0:
        site_contact_fraction = float(site_contact_count / site_specified_count)
        if rna_contact_count > 0:
            site_contact_precision = float(site_contact_count / rna_contact_count)
        else:
            site_contact_precision = 0.0
    else:
        site_contact_fraction = float("nan")
        site_contact_precision = float("nan")

    # 2. RNA alignment atoms (primary: RNA_ALIGNMENT_ATOMS; fallback: all common heavy)
    common_rna_keys = sorted(design_rna_atoms.keys() & refolded_rna_atoms.keys())
    design_rna_align: list[np.ndarray] = []
    refold_rna_align: list[np.ndarray] = []

    for res_key in common_rna_keys:
        d_atoms = design_rna_atoms[res_key]
        r_atoms = refolded_rna_atoms[res_key]
        for atom_name in RNA_ALIGNMENT_ATOMS:
            if atom_name in d_atoms and atom_name in r_atoms:
                design_rna_align.append(d_atoms[atom_name])
                refold_rna_align.append(r_atoms[atom_name])

    if len(design_rna_align) < 3:
        design_rna_align = []
        refold_rna_align = []
        for res_key in common_rna_keys:
            d_atoms = design_rna_atoms[res_key]
            r_atoms = refolded_rna_atoms[res_key]
            for atom_name in sorted(d_atoms.keys() & r_atoms.keys()):
                design_rna_align.append(d_atoms[atom_name])
                refold_rna_align.append(r_atoms[atom_name])

    rna_align_atom_count = len(design_rna_align)

    # 3. Corresponding peptide backbone atoms (N, CA, C, O)
    common_pep_keys = sorted(
        design_peptide_atoms.keys() & refolded_peptide_atoms.keys()
    )
    design_pep_bb: list[np.ndarray] = []
    refold_pep_bb: list[np.ndarray] = []
    for res_key in common_pep_keys:
        d_atoms = design_peptide_atoms[res_key]
        r_atoms = refolded_peptide_atoms[res_key]
        for atom_name in PEPTIDE_BACKBONE_ATOMS:
            if atom_name in d_atoms and atom_name in r_atoms:
                design_pep_bb.append(d_atoms[atom_name])
                refold_pep_bb.append(r_atoms[atom_name])

    peptide_bb_atom_count = len(design_pep_bb)

    # 4. Fit rigid transform strictly on RNA; apply without refitting to peptide BB
    if rna_align_atom_count >= 3:
        design_rna_arr = np.stack(design_rna_align, axis=0)
        refold_rna_arr = np.stack(refold_rna_align, axis=0)
        rotation, translation = kabsch_align(refold_rna_arr, design_rna_arr)
        aligned_rna = apply_rigid_transform(refold_rna_arr, rotation, translation)
        rna_align_rmsd = float(
            np.sqrt(np.mean(np.sum((aligned_rna - design_rna_arr) ** 2, axis=-1)))
        )

        if peptide_bb_atom_count > 0:
            design_pep_arr = np.stack(design_pep_bb, axis=0)
            refold_pep_arr = np.stack(refold_pep_bb, axis=0)
            aligned_pep = apply_rigid_transform(refold_pep_arr, rotation, translation)
            rna_aligned_peptide_bb_rmsd = float(
                np.sqrt(np.mean(np.sum((aligned_pep - design_pep_arr) ** 2, axis=-1)))
            )
        else:
            rna_aligned_peptide_bb_rmsd = float("nan")
    else:
        rna_align_rmsd = float("nan")
        rna_aligned_peptide_bb_rmsd = float("nan")

    return {
        "refolded_site_rna_contact_fraction": site_contact_fraction,
        "refolded_site_contact_precision": site_contact_precision,
        "refolded_rna_aligned_peptide_bb_rmsd": rna_aligned_peptide_bb_rmsd,
        "refolded_rna_align_rmsd": rna_align_rmsd,
        "refolded_site_contact_count": int(site_contact_count),
        "refolded_rna_contact_count": int(rna_contact_count),
        "refolded_site_specified_count": int(site_specified_count),
        "refolded_site_resolved_count": int(site_resolved_count),
        "refolded_rna_align_atom_count": int(rna_align_atom_count),
        "refolded_peptide_bb_atom_count": int(peptide_bb_atom_count),
        "refolded_site_contact_cutoff_angstrom": cutoff,
    }


def compute_refolded_site_metrics_from_structures(
    design_structure: Structure,
    refolded_structure: Structure,
    *,
    design_mask: np.ndarray,
    binding_type: np.ndarray | None = None,
    site_residues: set[tuple[str, int]] | None = None,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
) -> dict[str, float | int]:
    """Compute site-aware refolding metrics from BoltzGen ``Structure`` objects.

    Residues are keyed by ``(str(chain["name"]), int(res["res_idx"]) + 1)`` so
    nonconsecutive residue numbering is preserved without assuming ``1..N``
    indexing.

    Parameters
    ----------
    design_structure : Structure
        Generated/designed RNA-peptide complex structure.
    refolded_structure : Structure
        Refolded RNA-peptide complex structure (Boltz-2 or Nucleo).
    design_mask : np.ndarray
        Boolean/numeric mask (residue-level or token-level) identifying designed
        residues in ``design_structure``.
    binding_type : np.ndarray | None, optional
        Binding-type array (residue-level or token-level) on
        ``design_structure``. Used to derive RNA site residues where
        ``binding_type == const.binding_type_ids["BINDING"]`` when
        ``site_residues`` is ``None``.
    site_residues : set[tuple[str, int]] | None, optional
        Explicit RNA site residue keys ``(chain_id, res_id)``. Takes precedence
        over ``binding_type`` when provided.
    contact_cutoff : float, optional
        Inclusive heavy-atom distance threshold in Å (default ``5.0``).

    Returns
    -------
    dict[str, float | int]
        Dictionary keyed by :data:`SITE_METRIC_KEYS`.
    """
    res_design_mask = _resolve_structure_per_residue_array(
        design_structure,
        design_mask,
        name="design_mask",
        reducer="any_bool",
    ).astype(bool)

    res_binding_type: np.ndarray | None = None
    if site_residues is None and binding_type is not None:
        res_binding_type = _resolve_structure_per_residue_array(
            design_structure,
            binding_type,
            name="binding_type",
            reducer="binding",
        )

    (
        design_rna_atoms,
        design_peptide_atoms,
        derived_site_keys,
        designed_peptide_keys,
        designed_rna_keys,
    ) = _extract_structure_atom_maps(
        design_structure,
        res_design_mask=res_design_mask,
        res_binding_type=res_binding_type,
    )

    refolded_rna_atoms, refolded_peptide_atoms, _, _, _ = _extract_structure_atom_maps(
        refolded_structure,
        designed_peptide_keys=designed_peptide_keys,
        designed_rna_keys=designed_rna_keys,
    )

    specified_site = (
        parse_site_residues_spec(site_residues)
        if site_residues is not None
        else derived_site_keys
    )

    return _compute_site_metrics_from_atom_maps(
        design_rna_atoms=design_rna_atoms,
        design_peptide_atoms=design_peptide_atoms,
        refolded_rna_atoms=refolded_rna_atoms,
        refolded_peptide_atoms=refolded_peptide_atoms,
        specified_site_residues=specified_site,
        contact_cutoff=contact_cutoff,
    )


def _classify_gemmi_entity(entity: gemmi.Entity | None) -> str | None:
    if entity is None:
        return None
    if entity.entity_type == gemmi.EntityType.Polymer:
        ptype = entity.polymer_type
        if ptype == gemmi.PolymerType.Rna:
            return "RNA"
        if ptype in (
            gemmi.PolymerType.PeptideL,
            gemmi.PolymerType.PeptideD,
            gemmi.PolymerType.CyclicPseudoPeptide,
        ):
            return "PROTEIN"
        if ptype == gemmi.PolymerType.Dna:
            return "DNA"
        return None
    if entity.entity_type == gemmi.EntityType.Water:
        return "WATER"
    if entity.entity_type in (
        gemmi.EntityType.NonPolymer,
        gemmi.EntityType.Branched,
    ):
        return "NONPOLYMER"
    return None


def _classify_residue_name(res_name: str) -> str:
    upper = res_name.strip().upper()
    if upper in _RNA_RESNAMES:
        return "RNA"
    if upper in _DNA_RESNAMES:
        return "DNA"
    if upper in _PROTEIN_RESNAMES:
        return "PROTEIN"

    info = gemmi.find_tabulated_residue(upper)
    if info.kind == gemmi.ResidueKind.RNA:
        return "RNA"
    if info.kind == gemmi.ResidueKind.AA:
        return "PROTEIN"
    if info.kind == gemmi.ResidueKind.DNA:
        return "DNA"
    if info.kind == gemmi.ResidueKind.HOH:
        return "WATER"
    return "NONPOLYMER"


def _classify_gemmi_residue(
    res: gemmi.Residue,
    entities_by_id: dict[str, gemmi.Entity],
    subchain_to_entity: dict[str, gemmi.Entity],
) -> str:
    entity = entities_by_id.get(res.entity_id) if res.entity_id else None
    if entity is None and res.subchain:
        entity = subchain_to_entity.get(res.subchain)
    ent_kind = _classify_gemmi_entity(entity)
    if ent_kind is not None:
        return ent_kind
    return _classify_residue_name(res.name)


def _gemmi_residue_key(
    chain: gemmi.Chain,
    res: gemmi.Residue,
    *,
    use_author_fields: bool,
) -> ResidueKey:
    if use_author_fields:
        chain_id = chain.name.strip()
        res_id = int(res.seqid.num)
    else:
        chain_id = (res.subchain or chain.name).strip()
        res_id = (
            int(res.label_seq) if res.label_seq is not None else int(res.seqid.num)
        )
    return (chain_id, res_id)


def _load_mmcif_block_and_structure(
    cif_path: str | Path,
) -> tuple[gemmi.cif.Block, gemmi.Structure]:
    path = Path(cif_path)
    doc = gemmi.cif.read(str(path))
    if len(doc) == 0:
        msg = f"mmCIF file contains no data blocks: {path}"
        raise ValueError(msg)
    block = doc.sole_block()
    struct = gemmi.make_structure_from_block(block)
    if len(struct) == 0:
        msg = f"mmCIF file contains no coordinate models: {path}"
        raise ValueError(msg)
    return block, struct


def _extract_cif_atom_maps(
    struct: gemmi.Structure,
    *,
    use_author_fields: bool,
    rna_chains: set[str] | None = None,
    peptide_chains: set[str] | None = None,
) -> tuple[ResidueAtomMap, ResidueAtomMap]:
    """Extract resolved heavy-atom maps for RNA and protein residues from a gemmi Structure."""
    model = struct[0]
    entities_by_id = {ent.name: ent for ent in struct.entities}
    subchain_to_entity: dict[str, gemmi.Entity] = {}
    for ent in struct.entities:
        for sub in ent.subchains:
            subchain_to_entity[sub] = ent

    rna_atoms: ResidueAtomMap = {}
    peptide_atoms: ResidueAtomMap = {}

    for chain in model:
        for res in chain:
            kind = _classify_gemmi_residue(res, entities_by_id, subchain_to_entity)
            if kind not in ("RNA", "PROTEIN"):
                continue

            res_key = _gemmi_residue_key(
                chain, res, use_author_fields=use_author_fields
            )
            chain_id = res_key[0]

            if kind == "RNA":
                if rna_chains is not None and chain_id not in rna_chains:
                    continue
            else:  # PROTEIN
                if peptide_chains is not None and chain_id not in peptide_chains:
                    continue

            atom_map: AtomCoordMap = {}
            for atom in res.first_conformer():
                if _is_hydrogen_or_fake_gemmi_atom(atom, res.name):
                    continue
                coord = np.array(
                    [atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64
                )
                if not np.all(np.isfinite(coord)):
                    continue
                atom_name = atom.name.strip()
                if atom_name not in atom_map:
                    atom_map[atom_name] = coord

            if atom_map:
                if kind == "RNA":
                    rna_atoms[res_key] = atom_map
                else:
                    peptide_atoms[res_key] = atom_map

    return rna_atoms, peptide_atoms


def _parse_int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    val = value.strip()
    if not val or val in {".", "?"}:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _extract_ordered_cif_residues_for_metadata(
    block: gemmi.cif.Block,
    struct: gemmi.Structure,
    *,
    use_author_fields: bool,
) -> list[tuple[ResidueKey, str, int]]:
    """Return ordered ``(res_key, mol_kind, heavy_atom_count)`` matching mmCIF layout.

    Uses ``_pdbx_poly_seq_scheme`` when present so missing polymer residues
    (written by BoltzGen's ``to_mmcif`` into sequence tables without coordinates)
    stay aligned with ``metadata_npz`` arrays.
    """
    model = struct[0]
    entities_by_id = {ent.name: ent for ent in struct.entities}
    subchain_to_entity: dict[str, gemmi.Entity] = {}
    for ent in struct.entities:
        for sub in ent.subchains:
            subchain_to_entity[sub] = ent

    # Build polymer sequence rows grouped by chain_id if _pdbx_poly_seq_scheme exists.
    poly_scheme_by_chain: OrderedDict[str, list[tuple[ResidueKey, str, int]]] = (
        OrderedDict()
    )
    table = block.find(
        "_pdbx_poly_seq_scheme.",
        [
            "asym_id",
            "entity_id",
            "seq_id",
            "mon_id",
            "?pdb_seq_num",
            "?auth_seq_num",
            "?pdb_strand_id",
        ],
    )
    if len(table) > 0:
        for row in table:
            asym_id = row[0].strip()
            entity_id = row[1].strip()
            seq_id_str = row[2].strip()
            mon_id = row[3].strip()
            pdb_seq_num = row[4].strip() if row.has(4) else None
            auth_seq_num = row[5].strip() if row.has(5) else None
            pdb_strand_id = row[6].strip() if row.has(6) else None

            if use_author_fields:
                chain_id = (
                    pdb_strand_id
                    if pdb_strand_id and pdb_strand_id not in {".", "?"}
                    else asym_id
                )
                res_id = (
                    _parse_int_or_none(auth_seq_num)
                    if _parse_int_or_none(auth_seq_num) is not None
                    else (
                        _parse_int_or_none(pdb_seq_num)
                        if _parse_int_or_none(pdb_seq_num) is not None
                        else _parse_int_or_none(seq_id_str)
                    )
                )
            else:
                chain_id = asym_id
                res_id = _parse_int_or_none(seq_id_str)

            if res_id is None:
                continue

            entity = entities_by_id.get(entity_id)
            kind = _classify_gemmi_entity(entity) or _classify_residue_name(mon_id)
            poly_scheme_by_chain.setdefault(chain_id, []).append(
                ((chain_id, res_id), kind, 1)
            )

    # Walk model chains in order, splicing full polymer sequence tables where
    # available and keeping non-polymer residues in their model positions.
    ordered: list[tuple[ResidueKey, str, int]] = []
    emitted_poly_chains: set[str] = set()

    for chain in model:
        chain_poly_entries: list[tuple[ResidueKey, str, int]] = []
        chain_nonpoly_entries: list[tuple[ResidueKey, str, int]] = []
        poly_chain_ids_seen: list[str] = []

        for res in chain:
            kind = _classify_gemmi_residue(res, entities_by_id, subchain_to_entity)
            if kind == "WATER":
                continue
            res_key = _gemmi_residue_key(
                chain, res, use_author_fields=use_author_fields
            )
            if kind in ("RNA", "PROTEIN", "DNA"):
                if res_key[0] not in poly_chain_ids_seen:
                    poly_chain_ids_seen.append(res_key[0])
                chain_poly_entries.append((res_key, kind, 1))
            else:
                n_heavy = sum(
                    1
                    for atom in res.first_conformer()
                    if not _is_hydrogen_or_fake_gemmi_atom(atom, res.name)
                )
                chain_nonpoly_entries.append((res_key, kind, max(n_heavy, 1)))

        if poly_chain_ids_seen:
            for poly_cid in poly_chain_ids_seen:
                if poly_cid in poly_scheme_by_chain:
                    if poly_cid not in emitted_poly_chains:
                        ordered.extend(poly_scheme_by_chain[poly_cid])
                        emitted_poly_chains.add(poly_cid)
                else:
                    ordered.extend(
                        entry
                        for entry in chain_poly_entries
                        if entry[0][0] == poly_cid
                    )
        ordered.extend(chain_nonpoly_entries)

    # Append any polymer chains present only in _pdbx_poly_seq_scheme (all missing).
    for poly_cid, entries in poly_scheme_by_chain.items():
        if poly_cid not in emitted_poly_chains:
            ordered.extend(entries)

    return ordered


def _map_metadata_array_to_cif_residues(
    ordered_residues: list[tuple[ResidueKey, str, int]],
    array: np.ndarray,
    *,
    name: str,
    reducer: str,
) -> dict[ResidueKey, int | bool]:
    arr = _to_numpy_1d(array, name)
    num_res = len(ordered_residues)
    if len(arr) == num_res:
        if reducer == "any_bool":
            return {
                res_key: bool(arr[i])
                for i, (res_key, _, _) in enumerate(ordered_residues)
            }
        return {
            res_key: int(arr[i])
            for i, (res_key, _, _) in enumerate(ordered_residues)
        }

    # Try atomized non-polymer token count.
    token_counts = [
        atom_count if kind == "NONPOLYMER" else 1
        for _, kind, atom_count in ordered_residues
    ]
    if sum(token_counts) == len(arr):
        mapped: dict[ResidueKey, int | bool] = {}
        cursor = 0
        binding_id = const.binding_type_ids["BINDING"]
        for (res_key, _, _), n_tok in zip(ordered_residues, token_counts):
            slice_vals = arr[cursor : cursor + n_tok]
            if reducer == "any_bool":
                mapped[res_key] = bool(np.any(slice_vals))
            elif np.any(slice_vals == binding_id):
                mapped[res_key] = binding_id
            else:
                mapped[res_key] = int(slice_vals[0])
            cursor += n_tok
        return mapped

    msg = (
        f"Metadata array {name!r} has length {len(arr)}, which does not match "
        f"design CIF residue count ({num_res}) or atomized token count "
        f"({sum(token_counts)})."
    )
    raise ValueError(msg)


def _extract_cif_chain_sequences(
    struct: gemmi.Structure,
    *,
    use_author_fields: bool,
) -> tuple[list[tuple[str, tuple[str, ...], list[int]]], list[tuple[str, tuple[str, ...], list[int]]]]:
    """Return ordered (chain_id, res_name_seq, res_ids) for RNA and protein chains."""
    if len(struct) == 0:
        return [], []
    model = struct[0]
    entities_by_id = {ent.name: ent for ent in struct.entities}
    subchain_to_entity: dict[str, gemmi.Entity] = {}
    for ent in struct.entities:
        for sub in ent.subchains:
            subchain_to_entity[sub] = ent
    rna_order: list[str] = []
    pep_order: list[str] = []
    rna_res: dict[str, list[tuple[int, str]]] = {}
    pep_res: dict[str, list[tuple[int, str]]] = {}
    for chain in model:
        for res in chain:
            kind = _classify_gemmi_residue(res, entities_by_id, subchain_to_entity)
            if kind not in ("RNA", "PROTEIN"):
                continue
            cid, rid = _gemmi_residue_key(
                chain, res, use_author_fields=use_author_fields
            )
            rname = res.name.strip().upper()
            if kind == "RNA":
                if cid not in rna_res:
                    rna_order.append(cid)
                    rna_res[cid] = []
                rna_res[cid].append((rid, rname))
            else:
                if cid not in pep_res:
                    pep_order.append(cid)
                    pep_res[cid] = []
                pep_res[cid].append((rid, rname))

    rna_list = [
        (cid, tuple(n for _, n in rna_res[cid]), [r for r, _ in rna_res[cid]])
        for cid in rna_order
    ]
    pep_list = [
        (cid, tuple(n for _, n in pep_res[cid]), [r for r, _ in pep_res[cid]])
        for cid in pep_order
    ]
    return rna_list, pep_list


def _remap_atom_map_by_sequence(
    design_chains: list[tuple[str, tuple[str, ...], list[int]]],
    refold_chains: list[tuple[str, tuple[str, ...], list[int]]],
    refold_atoms: ResidueAtomMap,
) -> ResidueAtomMap:
    """Remap refolded chain/residue keys to design keys when stock Boltz-2 renames chains.

    BoltzGen's ``Structure.from_feat`` assigns chain IDs ``A, B, C, ...`` in ``asym_id``
    order, which can rename arbitrary design chain IDs (e.g. ``(R, A) -> (A, B)`` or
    ``(B, A) -> (A, B)``). When all design chain IDs already exist in ``refold_chains``
    with matching residue IDs, keys are returned unchanged. Otherwise, chains are
    matched 1-to-1 in order by exact residue-name sequence (and residue IDs are
    mapped by position if the refold renumbered nonconsecutive residues to 1..L).
    """
    design_by_id = {cid: (seq, rids) for cid, seq, rids in design_chains}
    refold_by_id = {cid: (seq, rids) for cid, seq, rids in refold_chains}
    if design_by_id and all(
        cid in refold_by_id
        and refold_by_id[cid][0] == seq
        and bool(set(rids) & set(refold_by_id[cid][1]))
        for cid, (seq, rids) in design_by_id.items()
    ):
        return refold_atoms

    used_refold: set[int] = set()
    remapped: ResidueAtomMap = {}
    for d_cid, d_seq, d_rids in design_chains:
        match_idx: int | None = None
        # Prefer exact same chain ID + sequence first if available
        for idx, (r_cid, r_seq, _r_rids) in enumerate(refold_chains):
            if idx not in used_refold and r_cid == d_cid and r_seq == d_seq:
                match_idx = idx
                break
        if match_idx is None:
            for idx, (_r_cid, r_seq, _r_rids) in enumerate(refold_chains):
                if idx not in used_refold and r_seq == d_seq:
                    match_idx = idx
                    break
        if match_idx is None:
            continue
        used_refold.add(match_idx)
        r_cid, _r_seq, r_rids = refold_chains[match_idx]
        if set(d_rids) & set(r_rids):
            for r_rid in r_rids:
                if (r_cid, r_rid) in refold_atoms:
                    remapped[(d_cid, r_rid)] = refold_atoms[(r_cid, r_rid)]
        elif len(d_rids) == len(r_rids):
            for d_rid, r_rid in zip(d_rids, r_rids):
                if (r_cid, r_rid) in refold_atoms:
                    remapped[(d_cid, d_rid)] = refold_atoms[(r_cid, r_rid)]
    return remapped if remapped else refold_atoms


def compute_refolded_site_metrics_from_cifs(
    design_cif: str | Path,
    refolded_cif: str | Path,
    *,
    peptide_chains: set[str] | None = None,
    rna_chains: set[str] | None = None,
    site_residues: set[tuple[str, int]] | None = None,
    metadata_npz: str | Path | None = None,
    contact_cutoff: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    use_author_fields: bool = True,
) -> dict[str, float | int]:
    """Compute site-aware refolding metrics directly from design and refolded mmCIFs.

    Supports arbitrary nonconsecutive RNA residue numbers (e.g., ``auth_seq_id``
    with gaps or offsets) and uses the exact same core math as
    :func:`compute_refolded_site_metrics_from_structures`.

    Parameters
    ----------
    design_cif : str | Path
        Path to the generated/design mmCIF file.
    refolded_cif : str | Path
        Path to the refolded complex mmCIF file (Boltz-2 or Nucleo).
    peptide_chains : set[str] | None, optional
        Optional chain IDs restricting designed peptide chains. Auto-detected
        when ``None`` (or narrowed by ``design_mask`` when ``metadata_npz`` is
        supplied).
    rna_chains : set[str] | None, optional
        Optional chain IDs restricting target RNA chains. Auto-detected when
        ``None``.
    site_residues : set[tuple[str, int]] | None, optional
        Explicit RNA site residue keys ``(chain_id, res_id)``. When ``None``
        and ``metadata_npz`` is provided, derived from ``binding_type`` in the
        metadata archive.
    metadata_npz : str | Path | None, optional
        Optional BoltzGen design metadata ``.npz`` containing ``design_mask``
        and optionally ``binding_type``.
    contact_cutoff : float, optional
        Inclusive heavy-atom contact distance threshold in Å (default ``5.0``).
    use_author_fields : bool, optional
        When ``True`` (default), key residues by ``(auth_asym_id, auth_seq_id)``;
        when ``False``, use ``(label_asym_id, label_seq_id)``.

    Returns
    -------
    dict[str, float | int]
        Dictionary keyed by :data:`SITE_METRIC_KEYS`.
    """
    design_block, design_struct = _load_mmcif_block_and_structure(design_cif)
    _, refolded_struct = _load_mmcif_block_and_structure(refolded_cif)

    rna_chain_filter = (
        {c.strip() for c in rna_chains} if rna_chains is not None else None
    )
    peptide_chain_filter = (
        {c.strip() for c in peptide_chains} if peptide_chains is not None else None
    )

    design_rna_atoms, design_peptide_atoms = _extract_cif_atom_maps(
        design_struct,
        use_author_fields=use_author_fields,
        rna_chains=rna_chain_filter,
        peptide_chains=peptide_chain_filter,
    )
    # Extract all refolded RNA/peptide atoms before filtering so chain-ID renames
    # introduced by stock BoltzGen FoldingWriter (Structure.from_feat -> A, B, ...)
    # can be unambiguously reconciled back to the design chain IDs by sequence.
    refolded_rna_atoms_raw, refolded_peptide_atoms_raw = _extract_cif_atom_maps(
        refolded_struct,
        use_author_fields=use_author_fields,
        rna_chains=None,
        peptide_chains=None,
    )
    design_rna_seqs, design_pep_seqs = _extract_cif_chain_sequences(
        design_struct, use_author_fields=use_author_fields
    )
    refold_rna_seqs, refold_pep_seqs = _extract_cif_chain_sequences(
        refolded_struct, use_author_fields=use_author_fields
    )
    if rna_chain_filter is not None:
        design_rna_seqs = [c for c in design_rna_seqs if c[0] in rna_chain_filter]
    if peptide_chain_filter is not None:
        design_pep_seqs = [c for c in design_pep_seqs if c[0] in peptide_chain_filter]

    refolded_rna_atoms = _remap_atom_map_by_sequence(
        design_rna_seqs, refold_rna_seqs, refolded_rna_atoms_raw
    )
    refolded_peptide_atoms = _remap_atom_map_by_sequence(
        design_pep_seqs, refold_pep_seqs, refolded_peptide_atoms_raw
    )
    if rna_chain_filter is not None:
        refolded_rna_atoms = {
            k: v for k, v in refolded_rna_atoms.items() if k[0] in rna_chain_filter
        }
    if peptide_chain_filter is not None:
        refolded_peptide_atoms = {
            k: v
            for k, v in refolded_peptide_atoms.items()
            if k[0] in peptide_chain_filter
        }

    derived_site_keys: set[ResidueKey] = set()
    if metadata_npz is not None:
        ordered_residues = _extract_ordered_cif_residues_for_metadata(
            design_block,
            design_struct,
            use_author_fields=use_author_fields,
        )
        with np.load(Path(metadata_npz)) as metadata:
            design_mask_map: dict[ResidueKey, bool] | None = None
            if "design_mask" in metadata:
                raw_dm = _map_metadata_array_to_cif_residues(
                    ordered_residues,
                    metadata["design_mask"],
                    name="design_mask",
                    reducer="any_bool",
                )
                design_mask_map = {k: bool(v) for k, v in raw_dm.items()}

                designed_peptide_keys = {
                    res_key
                    for res_key, kind, _ in ordered_residues
                    if kind == "PROTEIN"
                    and design_mask_map.get(res_key, False)
                    and (
                        peptide_chain_filter is None
                        or res_key[0] in peptide_chain_filter
                    )
                }
                designed_rna_keys = {
                    res_key
                    for res_key, kind, _ in ordered_residues
                    if kind == "RNA" and design_mask_map.get(res_key, False)
                }

                design_peptide_atoms = {
                    k: v
                    for k, v in design_peptide_atoms.items()
                    if k in designed_peptide_keys
                }
                refolded_peptide_atoms = {
                    k: v
                    for k, v in refolded_peptide_atoms.items()
                    if k in designed_peptide_keys
                }
                if designed_rna_keys:
                    design_rna_atoms = {
                        k: v
                        for k, v in design_rna_atoms.items()
                        if k not in designed_rna_keys
                    }
                    refolded_rna_atoms = {
                        k: v
                        for k, v in refolded_rna_atoms.items()
                        if k not in designed_rna_keys
                    }

            if site_residues is None and "binding_type" in metadata:
                binding_map = _map_metadata_array_to_cif_residues(
                    ordered_residues,
                    metadata["binding_type"],
                    name="binding_type",
                    reducer="binding",
                )
                binding_id = const.binding_type_ids["BINDING"]
                for res_key, kind, _ in ordered_residues:
                    if kind != "RNA":
                        continue
                    if (
                        rna_chain_filter is not None
                        and res_key[0] not in rna_chain_filter
                    ):
                        continue
                    if (
                        design_mask_map is not None
                        and design_mask_map.get(res_key, False)
                    ):
                        continue
                    if int(binding_map.get(res_key, 0)) == binding_id:
                        derived_site_keys.add(res_key)

    specified_site = (
        parse_site_residues_spec(site_residues)
        if site_residues is not None
        else derived_site_keys
    )

    return _compute_site_metrics_from_atom_maps(
        design_rna_atoms=design_rna_atoms,
        design_peptide_atoms=design_peptide_atoms,
        refolded_rna_atoms=refolded_rna_atoms,
        refolded_peptide_atoms=refolded_peptide_atoms,
        specified_site_residues=specified_site,
        contact_cutoff=contact_cutoff,
    )
