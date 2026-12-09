"""Bi-directional adapter between BoltzGen structures/features and Nucleo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import torch

from boltzgen.data import const
from boltzgen.data.data import Coords, Ensemble, Structure, elem_from_name
from boltzgen.data.write.mmcif import _create_gemmi_model

CANONICAL_PROTEIN_RESIDUES: frozenset[str] = frozenset(const.canonical_tokens)
CANONICAL_RNA_RESIDUES: frozenset[str] = frozenset({"A", "C", "G", "U"})
CANONICAL_DNA_RESIDUES: frozenset[str] = frozenset({"DA", "DC", "DG", "DT"})

_PROTEIN_3_TO_1: dict[str, str] = {
    tok: const.prot_token_to_letter[tok] for tok in const.canonical_tokens
}
_RNA_3_TO_1: dict[str, str] = {"A": "A", "C": "C", "G": "G", "U": "U"}
_DNA_3_TO_1: dict[str, str] = {"DA": "A", "DC": "C", "DG": "G", "DT": "T"}

FORBIDDEN_CONDITIONING_KEYS: frozenset[str] = frozenset(
    {
        "contact_pairs",
        "secondary_structure",
        "atom_template_cif",
        "atom_template_mappings",
        "constraint",
    }
)

_ATOM_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "OP1": ("OP1", "O1P"),
    "O1P": ("O1P", "OP1"),
    "OP2": ("OP2", "O2P"),
    "O2P": ("O2P", "OP2"),
    "OP3": ("OP3", "O3P"),
    "O3P": ("O3P", "OP3"),
}

_OPTIONAL_5_PRIME_ATOMS: frozenset[str] = frozenset(
    {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"}
)
_OPTIONAL_C_TERM_ATOMS: frozenset[str] = frozenset({"OXT"})

_HYDROGEN_ELEMENTS: frozenset[str] = frozenset({"H", "D"})


class UnsupportedChemistryError(ValueError):
    """Raised when a candidate contains chemistry unsupported by Nucleo refolding."""


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch.Tensor or array-like object to a detached CPU numpy array."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _nucleo_chain_letter(chain_index: int) -> str:
    """Match Nucleo's conditioning chain identifier (A..Z, then chain_26, ...)."""
    if chain_index < 26:
        return chr(ord("A") + chain_index)
    return f"chain_{chain_index}"


def _nucleo_cif_chain_name(chain_index: int) -> str:
    """Match Nucleo's output mmCIF chain label (int_to_letters(idx + 1): A..Z, AA..)."""
    n = chain_index + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _safe_nucleo_path_name(name: str) -> str:
    """Match Nucleo DataDumper._safe_path_name."""
    return name.replace("/", "_")


def _mol_type_name(mol_type_id: int) -> str:
    if 0 <= mol_type_id < len(const.chain_types):
        return const.chain_types[mol_type_id]
    return f"UNKNOWN({mol_type_id})"


def _canonical_set_for_mol_type(mol_type_name: str) -> frozenset[str]:
    if mol_type_name == "PROTEIN":
        return CANONICAL_PROTEIN_RESIDUES
    if mol_type_name == "RNA":
        return CANONICAL_RNA_RESIDUES
    if mol_type_name == "DNA":
        return CANONICAL_DNA_RESIDUES
    raise UnsupportedChemistryError(f"Unsupported polymer type: {mol_type_name}")


def _residue_to_one_letter(res_name: str, mol_type_name: str) -> str:
    if mol_type_name == "PROTEIN":
        return _PROTEIN_3_TO_1[res_name]
    if mol_type_name == "RNA":
        return _RNA_3_TO_1[res_name]
    if mol_type_name == "DNA":
        return _DNA_3_TO_1[res_name]
    raise UnsupportedChemistryError(f"Unsupported polymer type: {mol_type_name}")


def _extract_unpadded_token_arrays(feat: dict[str, Any]) -> dict[str, np.ndarray]:
    """Extract unpadded token-level numpy arrays from a BoltzGen feature dict."""
    if "token_pad_mask" in feat:
        pad_mask = _to_numpy(feat["token_pad_mask"]).astype(bool)
    elif "res_type" in feat:
        res_type = _to_numpy(feat["res_type"])
        res_ids = res_type.argmax(axis=-1) if res_type.ndim == 2 else res_type
        pad_mask = res_ids != const.token_ids["<pad>"]
    elif "mol_type" in feat:
        pad_mask = np.ones(len(_to_numpy(feat["mol_type"])), dtype=bool)
    else:
        raise ValueError("Feature dictionary is missing token arrays.")

    out: dict[str, np.ndarray] = {"token_pad_mask": pad_mask}
    for key in (
        "design_mask",
        "chain_design_mask",
        "asym_id",
        "mol_type",
        "is_standard",
        "cyclic",
        "token_to_res",
        "residue_index",
    ):
        if key in feat and feat[key] is not None:
            arr = _to_numpy(feat[key])
            out[key] = arr[pad_mask]

    if "res_type" in feat and feat["res_type"] is not None:
        raw_rt = _to_numpy(feat["res_type"])
        rt_ids = raw_rt.argmax(axis=-1) if raw_rt.ndim == 2 else raw_rt.astype(np.int64)
        out["res_type_ids"] = rt_ids[pad_mask]

    if "token_bonds" in feat and feat["token_bonds"] is not None:
        tb = _to_numpy(feat["token_bonds"])
        if tb.ndim == 2:
            idx = np.flatnonzero(pad_mask)
            out["token_bonds"] = tb[np.ix_(idx, idx)]

    return out


def validate_nucleo_candidate(feat: dict[str, Any], structure: Structure) -> dict[str, Any]:
    """Validate BoltzGen features/structure and build the 1-to-1 Nucleo chain manifest.

    Explicitly rejects (raising ``UnsupportedChemistryError``):
    - Modified or non-standard residues (including ``UNK`` / ``N`` / ``DN``)
    - Cyclized chains (``feat["cyclic"]`` or ``chain["cyclic_period"] > 0``)
    - Covalent bonds (cyclization, disulfides, staples, crosslinks) involving
      any designed peptide chain or residue
    - Nonpolymer / ligand chains (never silently dropped)
    - Candidates missing either an RNA chain or a designed peptide chain
    """
    if structure is None:
        raise ValueError("Candidate is missing `structure` (`feat['str_gen']`).")
    if len(structure.chains) == 0:
        raise UnsupportedChemistryError("Candidate structure contains zero chains.")

    tok = _extract_unpadded_token_arrays(feat)

    # 1. Check token-level cyclization and standard-residue flags
    if "cyclic" in tok and np.any(tok["cyclic"].astype(bool)):
        raise UnsupportedChemistryError(
            "Cyclic chains (feat['cyclic'] is True) are not supported by the "
            "sequence-only Nucleo RNA-peptide refolding adapter."
        )

    if "mol_type" in tok:
        nonpoly_tok = np.flatnonzero(
            tok["mol_type"] == const.chain_type_ids["NONPOLYMER"]
        )
        if nonpoly_tok.size > 0:
            nonpoly_chains = [
                str(c["name"].item())
                for c in structure.chains
                if int(c["mol_type"]) == const.chain_type_ids["NONPOLYMER"]
            ]
            raise UnsupportedChemistryError(
                f"Nonpolymer/ligand chain(s) {nonpoly_chains} detected at token indices "
                f"{nonpoly_tok[:10].tolist()}: Nucleo RNA-peptide adapter rejects "
                "ligands rather than silently dropping them."
            )

    if "is_standard" in tok and not np.all(tok["is_standard"].astype(bool)):
        bad_idx = np.flatnonzero(~tok["is_standard"].astype(bool)).tolist()
        raise UnsupportedChemistryError(
            f"Non-standard/modified tokens detected at token indices {bad_idx[:10]}: "
            "Nucleo RNA-peptide adapter only supports canonical residues."
        )

    design_mask = tok.get("design_mask")
    if design_mask is None:
        raise ValueError("Feature dictionary is missing `design_mask`.")
    design_mask = design_mask.astype(bool)

    chain_design_mask = tok.get("chain_design_mask")
    if chain_design_mask is not None:
        chain_design_mask = chain_design_mask.astype(bool)
    else:
        chain_design_mask = design_mask.copy()

    token_asym_id = tok.get("asym_id")
    token_res_type_ids = tok.get("res_type_ids")
    token_to_res = tok.get("token_to_res")

    # 2. Validate every chain and residue in Structure
    boltz_chains: list[dict[str, Any]] = []
    design_chain_indices: set[int] = set()
    design_res_indices: set[int] = set()

    for chain_idx, chain in enumerate(structure.chains):
        chain_name = str(chain["name"].item())
        asym_id = int(chain["asym_id"])
        mol_type_id = int(chain["mol_type"])
        mol_type = _mol_type_name(mol_type_id)

        if int(chain["cyclic_period"]) > 0:
            raise UnsupportedChemistryError(
                f"Chain {chain_name!r} has cyclic_period={int(chain['cyclic_period'])}: "
                "cyclic chains are not supported by the sequence-only Nucleo adapter."
            )

        res_start = int(chain["res_idx"])
        res_num = int(chain["res_num"])
        chain_residues = structure.residues[res_start : res_start + res_num]
        raw_res_names = [str(r["name"].item()).strip() for r in chain_residues]

        if mol_type_id == const.chain_type_ids["NONPOLYMER"] or mol_type not in {
            "PROTEIN",
            "RNA",
            "DNA",
        }:
            raise UnsupportedChemistryError(
                f"Unsupported nonpolymer/ligand chain {chain_name!r} "
                f"(mol_type={mol_type}, residues={raw_res_names[:5]}): "
                "Nucleo RNA-peptide adapter does not support nonpolymer ligands "
                "and refuses to silently drop them."
            )

        if res_num == 0:
            raise UnsupportedChemistryError(f"Chain {chain_name!r} has zero residues.")

        # Determine design vs target role for this chain
        if token_asym_id is not None:
            chain_tok_indices = np.flatnonzero(token_asym_id == asym_id)
        else:
            chain_tok_indices = np.array([], dtype=np.int64)

        is_design_chain = bool(
            chain_tok_indices.size > 0
            and (
                np.any(design_mask[chain_tok_indices])
                or np.any(chain_design_mask[chain_tok_indices])
            )
        )
        role = "design" if is_design_chain else "target"
        if is_design_chain:
            design_chain_indices.add(chain_idx)
            for abs_res_idx in range(res_start, res_start + res_num):
                design_res_indices.add(abs_res_idx)

        canonical_set = _canonical_set_for_mol_type(mol_type)

        # Validate per-residue standard flag and canonical residue names
        final_res_names: list[str] = []
        res_indices_1based: list[int] = []
        chain_tok_res_names: list[str] | None = None
        if token_res_type_ids is not None and chain_tok_indices.size == res_num:
            chain_tok_res_names = [
                const.tokens[int(rt_id)] for rt_id in token_res_type_ids[chain_tok_indices]
            ]

        for local_i, res in enumerate(chain_residues):
            res_name = str(res["name"].item()).strip()
            res_1based = int(res["res_idx"]) + 1
            if not bool(res["is_standard"]):
                raise UnsupportedChemistryError(
                    f"Modified/non-standard residue {res_name!r} at chain {chain_name!r} "
                    f"residue {res_1based}: Nucleo adapter requires canonical residues."
                )
            if res_name not in canonical_set:
                raise UnsupportedChemistryError(
                    f"Non-canonical {mol_type} residue {res_name!r} at chain {chain_name!r} "
                    f"residue {res_1based}: allowed set is {sorted(canonical_set)}."
                )

            effective_name = res_name
            if chain_tok_res_names is not None:
                tok_res_name = chain_tok_res_names[local_i]
                if tok_res_name not in canonical_set:
                    raise UnsupportedChemistryError(
                        f"Non-canonical token res_type {tok_res_name!r} for {mol_type} "
                        f"at chain {chain_name!r} residue {res_1based}."
                    )
                effective_name = tok_res_name

            final_res_names.append(effective_name)
            res_indices_1based.append(res_1based)

        sequence = "".join(
            _residue_to_one_letter(name, mol_type) for name in final_res_names
        )

        boltz_chains.append(
            {
                "boltz_chain_name": chain_name,
                "boltz_asym_id": asym_id,
                "boltz_chain_index": chain_idx,
                "nucleo_chain_letter": _nucleo_chain_letter(chain_idx),
                "nucleo_chain_index": chain_idx,
                "mol_type": mol_type,
                "role": role,
                "sequence": sequence,
                "res_indices": res_indices_1based,
                "res_names": final_res_names,
            }
        )

    # Track individually designed residues via token_to_res as well
    if token_to_res is not None:
        for tok_i in np.flatnonzero(design_mask):
            design_res_indices.add(int(token_to_res[tok_i]))

    # 3. Reject covalent bonds involving any designed peptide residue/chain
    bond_tables: list[np.ndarray] = []
    if structure.bonds is not None and len(structure.bonds) > 0:
        bond_tables.append(structure.bonds)
    feat_bonds = feat.get("structure_bonds")
    if feat_bonds is not None and len(feat_bonds) > 0:
        bond_tables.append(np.asarray(feat_bonds))

    for bonds in bond_tables:
        for bond in bonds:
            c1, c2 = int(bond["chain_1"]), int(bond["chain_2"])
            r1, r2 = int(bond["res_1"]), int(bond["res_2"])
            if (
                c1 in design_chain_indices
                or c2 in design_chain_indices
                or r1 in design_res_indices
                or r2 in design_res_indices
            ):
                c1_name = (
                    str(structure.chains[c1]["name"].item())
                    if 0 <= c1 < len(structure.chains)
                    else str(c1)
                )
                c2_name = (
                    str(structure.chains[c2]["name"].item())
                    if 0 <= c2 < len(structure.chains)
                    else str(c2)
                )
                r1_name = (
                    str(structure.residues[r1]["name"].item())
                    if 0 <= r1 < len(structure.residues)
                    else str(r1)
                )
                r2_name = (
                    str(structure.residues[r2]["name"].item())
                    if 0 <= r2 < len(structure.residues)
                    else str(r2)
                )
                raise UnsupportedChemistryError(
                    "Covalent bond involving designed peptide residue detected "
                    f"({c1_name}:{r1_name}[res_idx={r1}] -- {c2_name}:{r2_name}[res_idx={r2}]): "
                    "cyclization, disulfides, staples, and covalent crosslinks are not "
                    "represented by the sequence-only Nucleo adapter."
                )

    if "token_bonds" in tok:
        tb = tok["token_bonds"]
        if np.any(tb != 0):
            rows, cols = np.nonzero(tb != 0)
            for i, j in zip(rows.tolist(), cols.tolist()):
                if (
                    design_mask[i]
                    or design_mask[j]
                    or chain_design_mask[i]
                    or chain_design_mask[j]
                ):
                    raise UnsupportedChemistryError(
                        f"Explicit covalent token bond detected between tokens {i} and {j} "
                        "involving a designed peptide residue: not supported by the "
                        "sequence-only Nucleo adapter."
                    )

    # 4. Require non-empty RNA and non-empty designed peptide
    rna_chains = [c for c in boltz_chains if c["mol_type"] == "RNA" and len(c["sequence"]) > 0]
    if not rna_chains:
        raise UnsupportedChemistryError(
            "Candidate has no RNA residues; Nucleo RNA-peptide refolding requires "
            "at least one RNA chain."
        )

    designed_peptide_chains = [
        c
        for c in boltz_chains
        if c["role"] == "design" and c["mol_type"] == "PROTEIN" and len(c["sequence"]) > 0
    ]
    if not designed_peptide_chains or not np.any(design_mask):
        raise UnsupportedChemistryError(
            "Candidate has no designed peptide residues; Nucleo RNA-peptide refolding "
            "requires at least one designed protein/peptide chain."
        )

    return {
        "boltz_chains": boltz_chains,
        "design_chain_indices": [
            c["nucleo_chain_index"] for c in boltz_chains if c["role"] == "design"
        ],
        "target_chain_indices": [
            c["nucleo_chain_index"] for c in boltz_chains if c["role"] == "target"
        ],
        "rna_chain_indices": [
            c["nucleo_chain_index"] for c in boltz_chains if c["mol_type"] == "RNA"
        ],
    }


def _write_rna_only_template_cif(
    structure: Structure,
    rna_target_chains: list[dict[str, Any]],
    output_path: Path,
) -> dict[str, str]:
    """Write an RNA-only mmCIF template containing ZERO designed peptide atoms.

    Preserves exact ``auth_asym_id`` (``boltz_chain_name``) and ``auth_seq_id``
    (``res["res_idx"] + 1``) so Nucleo's ``template_cif.py`` matches 100% of
    RNA residues via ``template_chain_mapping`` and ``template_residue_map``.
    """
    gemmi_struct = gemmi.Structure()
    gemmi_struct.name = "rna_template"
    model = _create_gemmi_model(1)

    chain_mapping: dict[str, str] = {}
    for entity_num, chain_info in enumerate(rna_target_chains, start=1):
        if chain_info["mol_type"] != "RNA" or chain_info["role"] != "target":
            raise AssertionError(
                f"Anti-leakage violation: non-target or non-RNA chain {chain_info!r} "
                "cannot be written into RNA template CIF."
            )

        chain = structure.chains[chain_info["boltz_chain_index"]]
        cif_chain_id = chain_info["boltz_chain_name"]
        entity_id = str(entity_num)

        res_start = int(chain["res_idx"])
        res_num = int(chain["res_num"])
        residues = structure.residues[res_start : res_start + res_num]

        entity = gemmi.Entity(entity_id)
        entity.entity_type = gemmi.EntityType.Polymer
        entity.polymer_type = gemmi.PolymerType.Rna
        entity.full_sequence = [str(r["name"].item()).strip() for r in residues]
        gemmi_struct.entities.append(entity)

        gemmi_chain = gemmi.Chain(cif_chain_id)
        for res in residues:
            if not bool(res["is_present"]):
                continue
            res_name = str(res["name"].item()).strip()
            auth_seq_id = int(res["res_idx"]) + 1

            gemmi_res = gemmi.Residue()
            gemmi_res.name = res_name
            gemmi_res.seqid = gemmi.SeqId(auth_seq_id, " ")
            # Match both auth_seq_id and label_seq_id so Biotite reads identical
            # residue IDs regardless of use_author_fields (Biotite 0.x vs 1.x).
            gemmi_res.label_seq = auth_seq_id
            gemmi_res.subchain = cif_chain_id
            gemmi_res.entity_id = entity_id

            a_start = int(res["atom_idx"])
            a_end = a_start + int(res["atom_num"])
            atoms = structure.atoms[a_start:a_end]
            coords = structure.coords["coords"][a_start:a_end]

            for atom, coord in zip(atoms, coords):
                if not bool(atom["is_present"]):
                    continue
                atom_name = str(atom["name"].item()).strip()
                if (
                    const.fake_element.upper() in atom_name
                    or const.mask_element.upper() in atom_name
                ):
                    continue
                element = elem_from_name(atom_name, res_name)
                if element.upper() in _HYDROGEN_ELEMENTS:
                    continue
                gemmi_atom = gemmi.Atom()
                gemmi_atom.name = atom_name
                gemmi_atom.pos = gemmi.Position(
                    float(coord[0]), float(coord[1]), float(coord[2])
                )
                gemmi_atom.occ = 1.0
                gemmi_atom.b_iso = float(atom["bfactor"])
                gemmi_atom.element = gemmi.Element(element)
                gemmi_res.add_atom(gemmi_atom)

            if len(gemmi_res) > 0:
                gemmi_chain.add_residue(gemmi_res)

        model.add_chain(gemmi_chain)
        chain_mapping[chain_info["nucleo_chain_letter"]] = cif_chain_id

    gemmi_struct.add_model(model)
    doc = gemmi_struct.make_mmcif_document()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc.as_string())
    return chain_mapping


def build_nucleo_input_for_candidate(
    design_id: str,
    feat: dict[str, Any],
    work_dir: Path,
    *,
    use_target_template: bool = True,
    use_msa: bool = False,
    rna_msa_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a Nucleo ``input.json`` entry and optional RNA-only target template.

    Returns a dictionary containing:
    - ``name``: ``design_id``
    - ``sequences``: Nucleo sequences list
    - ``conditioning`` (present iff ``use_target_template`` is True)
    - ``nucleo_entry``: clean JSON-ready dict for Nucleo's ``input.json``
    - ``chain_map``: 1-to-1 BoltzGen <-> Nucleo chain mapping list
    - ``manifest``: full manifest from ``validate_nucleo_candidate``
    - ``template_cif_path``: path string to the RNA-only template CIF or ``None``
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    structure: Structure = feat["str_gen"]
    manifest = validate_nucleo_candidate(feat, structure)
    boltz_chains: list[dict[str, Any]] = manifest["boltz_chains"]

    sequences: list[dict[str, Any]] = []
    for chain_info in boltz_chains:
        mol_type = chain_info["mol_type"]
        seq = chain_info["sequence"]
        if mol_type == "PROTEIN":
            sequences.append({"proteinChain": {"sequence": seq, "count": 1}})
        elif mol_type == "RNA":
            rna_dict: dict[str, Any] = {"sequence": seq, "count": 1}
            if use_msa and rna_msa_map:
                msa_path = rna_msa_map.get(
                    chain_info["boltz_chain_name"]
                ) or rna_msa_map.get(chain_info["nucleo_chain_letter"])
                if msa_path:
                    rna_dict["unpairedMsaPath"] = str(Path(msa_path).expanduser().resolve())
            sequences.append({"rnaSequence": rna_dict})
        elif mol_type == "DNA":
            sequences.append({"dnaSequence": {"sequence": seq, "count": 1}})
        else:
            raise UnsupportedChemistryError(f"Unsupported mol_type: {mol_type}")

    conditioning: dict[str, Any] | None = None
    template_cif_path: Path | None = None

    if use_target_template:
        rna_target_chains = [
            c for c in boltz_chains if c["mol_type"] == "RNA" and c["role"] == "target"
        ]
        if not rna_target_chains:
            raise UnsupportedChemistryError(
                "use_target_template=True requested, but candidate has no non-designed "
                "RNA target chain."
            )
        for chain_info in rna_target_chains:
            if chain_info["nucleo_chain_letter"].startswith("L"):
                raise UnsupportedChemistryError(
                    f"RNA target chain {chain_info['boltz_chain_name']!r} maps to Nucleo "
                    f"chain letter {chain_info['nucleo_chain_letter']!r}, which Nucleo "
                    "reserves for ligand keys in template_chain_mapping."
                )

        safe_id = _safe_nucleo_path_name(design_id)
        template_cif_path = (work_dir / f"{safe_id}_rna_template.cif").resolve()
        template_chain_mapping = _write_rna_only_template_cif(
            structure=structure,
            rna_target_chains=rna_target_chains,
            output_path=template_cif_path,
        )
        template_residue_map = {
            chain_info["nucleo_chain_letter"]: {
                str(k + 1): int(boltz_res_id)
                for k, boltz_res_id in enumerate(chain_info["res_indices"])
            }
            for chain_info in rna_target_chains
        }
        conditioning = {
            "template_cif": str(template_cif_path),
            "template_chain_mapping": template_chain_mapping,
            "template_residue_map": template_residue_map,
            "template_unified_slot": True,
        }
        if not FORBIDDEN_CONDITIONING_KEYS.isdisjoint(conditioning.keys()):
            leaked = sorted(FORBIDDEN_CONDITIONING_KEYS & set(conditioning.keys()))
            raise AssertionError(f"Forbidden conditioning keys present: {leaked}")

    nucleo_entry: dict[str, Any] = {
        "name": design_id,
        "sequences": sequences,
    }
    if conditioning is not None:
        nucleo_entry["conditioning"] = conditioning

    result: dict[str, Any] = {
        "name": design_id,
        "sequences": sequences,
        "nucleo_entry": nucleo_entry,
        "chain_map": boltz_chains,
        "manifest": manifest,
        "template_cif_path": str(template_cif_path) if template_cif_path is not None else None,
    }
    if conditioning is not None:
        result["conditioning"] = conditioning
    return result


def _parse_nucleo_cif(
    cif_path: Path,
) -> tuple[dict[tuple[str, int], dict[str, tuple[np.ndarray, float]]], float]:
    """Parse a Nucleo predicted mmCIF into heavy-atom lookup tables.

    Returns
    -------
    atoms_by_res : dict[(chain_name, res_seq_id), dict[atom_name, (xyz, b_factor)]]
        Heavy-atom coordinates and b-factors indexed by CIF chain and 1-based residue ID.
    max_bfactor : float
        Maximum b-factor observed in the file (used to detect 0-100 vs 0-1 pLDDT scale).
    """
    gemmi_struct = gemmi.read_structure(str(cif_path))
    if len(gemmi_struct) == 0:
        raise ValueError(f"Nucleo output CIF contains no models: {cif_path}")
    model = gemmi_struct[0]

    atoms_by_res: dict[tuple[str, int], dict[str, tuple[np.ndarray, float]]] = {}
    max_bfactor = 0.0

    for chain in model:
        chain_name = chain.name.strip()
        for res in chain:
            res_seq_id = int(res.seqid.num)
            res_atoms: dict[str, tuple[np.ndarray, float]] = atoms_by_res.setdefault(
                (chain_name, res_seq_id), {}
            )
            for atom in res:
                elem = atom.element.name.strip().upper()
                if elem in _HYDROGEN_ELEMENTS:
                    continue
                xyz = np.array(
                    [atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32
                )
                if not np.all(np.isfinite(xyz)):
                    raise ValueError(
                        f"Non-finite coordinate {xyz.tolist()} in Nucleo CIF {cif_path} "
                        f"at chain {chain_name!r} res {res_seq_id} atom {atom.name!r}."
                    )
                bfac = float(atom.b_iso)
                if not np.isfinite(bfac):
                    raise ValueError(
                        f"Non-finite b-factor {bfac} in Nucleo CIF {cif_path} "
                        f"at chain {chain_name!r} res {res_seq_id} atom {atom.name!r}."
                    )
                if bfac > max_bfactor:
                    max_bfactor = bfac
                res_atoms[atom.name.strip()] = (xyz, bfac)

    return atoms_by_res, max_bfactor


def _lookup_atom(
    res_atoms: dict[str, tuple[np.ndarray, float]],
    atom_name: str,
) -> tuple[np.ndarray, float] | None:
    if atom_name in res_atoms:
        return res_atoms[atom_name]
    for alias in _ATOM_NAME_ALIASES.get(atom_name, ()):
        if alias in res_atoms:
            return res_atoms[alias]
    return None


def _map_nucleo_sample_to_structure_atoms(
    *,
    design_id: str,
    structure: Structure,
    chain_map: list[dict[str, Any]],
    atoms_by_res: dict[tuple[str, int], dict[str, tuple[np.ndarray, float]]],
    bfactor_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Map one Nucleo sample's atoms onto BoltzGen's ``Structure.atoms`` layout."""
    n_str_atoms = len(structure.atoms)
    coords_out = np.zeros((n_str_atoms, 3), dtype=np.float32)
    plddt_out = np.zeros(n_str_atoms, dtype=np.float32)
    matched_mask = np.zeros(n_str_atoms, dtype=bool)

    total_resolved = 0
    matched_resolved = 0
    missing_required: list[str] = []

    for chain_info in chain_map:
        boltz_chain_idx = chain_info["boltz_chain_index"]
        boltz_chain = structure.chains[boltz_chain_idx]
        res_start = int(boltz_chain["res_idx"])
        res_num = int(boltz_chain["res_num"])
        mol_type = chain_info["mol_type"]

        nucleo_cif_chain = _nucleo_cif_chain_name(chain_info["nucleo_chain_index"])
        nucleo_letter = chain_info["nucleo_chain_letter"]

        for local_pos in range(res_num):
            boltz_res = structure.residues[res_start + local_pos]
            nucleo_res_id = local_pos + 1
            res_atoms = atoms_by_res.get((nucleo_cif_chain, nucleo_res_id))
            if res_atoms is None and nucleo_letter != nucleo_cif_chain:
                res_atoms = atoms_by_res.get((nucleo_letter, nucleo_res_id))
            if res_atoms is None:
                if bool(boltz_res["is_present"]):
                    missing_required.append(
                        f"chain {chain_info['boltz_chain_name']}->{nucleo_cif_chain} "
                        f"res {local_pos + 1} (missing residue)"
                    )
                continue

            a_start = int(boltz_res["atom_idx"])
            a_end = a_start + int(boltz_res["atom_num"])
            is_first_res = local_pos == 0
            is_last_res = local_pos == (res_num - 1)

            for atom_idx in range(a_start, a_end):
                atom = structure.atoms[atom_idx]
                atom_name = str(atom["name"].item()).strip()
                if (
                    const.fake_element.upper() in atom_name
                    or const.mask_element.upper() in atom_name
                ):
                    continue
                elem = elem_from_name(atom_name, str(boltz_res["name"].item()).strip())
                if elem.upper() in _HYDROGEN_ELEMENTS:
                    continue

                is_resolved = bool(atom["is_present"])
                if is_resolved:
                    total_resolved += 1

                found = _lookup_atom(res_atoms, atom_name)
                if found is not None:
                    xyz, bfac = found
                    coords_out[atom_idx] = xyz
                    plddt_out[atom_idx] = np.float32(bfac / bfactor_scale)
                    matched_mask[atom_idx] = True
                    if is_resolved:
                        matched_resolved += 1
                elif is_resolved:
                    is_optional_terminal = (
                        (mol_type in {"RNA", "DNA"} and is_first_res and atom_name in _OPTIONAL_5_PRIME_ATOMS)
                        or (mol_type == "PROTEIN" and is_last_res and atom_name in _OPTIONAL_C_TERM_ATOMS)
                    )
                    if not is_optional_terminal:
                        missing_required.append(
                            f"{chain_info['boltz_chain_name']}:{int(boltz_res['res_idx']) + 1}:{atom_name}"
                        )

    if missing_required:
        preview = ", ".join(missing_required[:10])
        raise ValueError(
            f"Nucleo output for {design_id!r} failed to match {len(missing_required)} "
            f"resolved heavy atom(s) (matched {matched_resolved}/{total_resolved}): {preview}"
        )

    return coords_out, plddt_out, matched_mask, matched_resolved, total_resolved


def _scatter_structure_coords_to_feat_layout(
    *,
    str_coords: np.ndarray,
    feat: dict[str, Any],
    n_atoms_padded: int,
) -> np.ndarray:
    """Map Structure-ordered coordinates into BoltzGen's padded feature atom layout."""
    padded_coords = np.zeros((n_atoms_padded, 3), dtype=np.float32)
    atom_pad_mask = _to_numpy(feat["atom_pad_mask"]).astype(bool)

    if "new_to_old_atomidx" in feat and feat["new_to_old_atomidx"] is not None:
        new_to_old = _to_numpy(feat["new_to_old_atomidx"]).astype(np.int64)
        valid = atom_pad_mask & (new_to_old >= 0) & (new_to_old < len(str_coords))
        padded_coords[valid] = str_coords[new_to_old[valid]]
    else:
        n_real = int(atom_pad_mask.sum())
        if n_real != len(str_coords):
            raise ValueError(
                f"Cannot scatter coordinates without `new_to_old_atomidx`: "
                f"atom_pad_mask has {n_real} real atoms vs {len(str_coords)} Structure atoms."
            )
        padded_coords[atom_pad_mask] = str_coords

    return padded_coords


def _mean_or_nan(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def _with_batch_dim(arr: np.ndarray, expected_min_ndim: int | None = None) -> np.ndarray:
    """Prepend a batch dimension of size 1 to match stock BoltzGen FoldingWriter."""
    out = np.expand_dims(arr, axis=0)
    if expected_min_ndim is not None:
        while out.ndim < expected_min_ndim:
            out = np.expand_dims(out, axis=1)
    return out


def parse_nucleo_outputs_to_boltzgen(
    design_id: str,
    feat: dict[str, Any],
    chain_map: list[dict[str, Any]],
    nucleo_dump_dir: Path,
    seed: int,
    num_samples: int,
    checkpoint_path: str,
    model_name: str,
    runtime_sec: float,
) -> tuple[Structure, np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Parse Nucleo CIFs and confidence JSONs into BoltzGen's refold contract.

    Returns
    -------
    refold_structure : Structure
        Best-ranked predicted structure in BoltzGen's original chain IDs,
        residue numbering, residue names, and atom ordering, with atom-level
        pLDDT in ``atoms["bfactor"]`` and ``atoms["plddt"]`` (scaled to ``[0, 1]``).
    folded_coords : np.ndarray
        ``float32`` array of shape ``(num_samples, N_atoms_padded, 3)``.
    fold_out_npz : dict[str, np.ndarray]
        Archive payload matching Shared Contract A (structural arrays +
        ``nucleo_*`` confidence/provenance keys, zero fabricated Boltz-2 keys).
    summary : dict[str, Any]
        Human-readable summary dictionary for manifests and logging.
    """
    import json

    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    structure: Structure = feat["str_gen"]
    raw_input_coords = _to_numpy(feat["coords"])
    n_atoms_padded = int(raw_input_coords.shape[-2])

    safe_id = _safe_nucleo_path_name(design_id)
    dump_root = Path(nucleo_dump_dir)
    pred_dir = dump_root / safe_id / f"seed_{int(seed)}" / "predictions"
    err_path = dump_root / "ERR" / f"{safe_id}.txt"

    design_indices = [c["nucleo_chain_index"] for c in chain_map if c["role"] == "design"]
    target_indices = [c["nucleo_chain_index"] for c in chain_map if c["role"] == "target"]
    rna_indices = [c["nucleo_chain_index"] for c in chain_map if c["mol_type"] == "RNA"]
    n_chains = len(chain_map)

    folded_coords = np.zeros((num_samples, n_atoms_padded, 3), dtype=np.float32)
    per_sample_str_coords: list[np.ndarray] = []
    per_sample_str_plddt: list[np.ndarray] = []
    per_sample_matched_mask: list[np.ndarray] = []
    per_sample_match_counts: list[tuple[int, int]] = []

    nucleo_plddt = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_ptm = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_ptm_rna = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_iptm = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_gpde = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_ranking_score = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_has_clash = np.full(num_samples, np.nan, dtype=np.float32)

    nucleo_design_plddt = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_rna_plddt = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_design_ptm = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_target_ptm = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_design_to_target_iptm = np.full(num_samples, np.nan, dtype=np.float32)
    nucleo_design_to_target_gpde = np.full(num_samples, np.nan, dtype=np.float32)

    for sample_idx in range(num_samples):
        cif_path = pred_dir / f"{safe_id}_seed_{int(seed)}_sample_{sample_idx}.cif"
        conf_path = (
            pred_dir
            / f"{safe_id}_seed_{int(seed)}_summary_confidence_sample_{sample_idx}.json"
        )
        if not cif_path.is_file() or not conf_path.is_file():
            err_detail = ""
            if err_path.is_file():
                err_detail = f" Nucleo error log ({err_path}): {err_path.read_text().strip()[:1000]}"
            raise FileNotFoundError(
                f"Missing Nucleo prediction outputs for {design_id!r} sample {sample_idx}: "
                f"cif={cif_path.is_file()} ({cif_path}), "
                f"conf={conf_path.is_file()} ({conf_path}).{err_detail}"
            )

        atoms_by_res, max_bfactor = _parse_nucleo_cif(cif_path)
        bfactor_scale = 100.0 if max_bfactor > 1.5 else 1.0

        str_coords, str_plddt, matched_mask, matched_resolved, total_resolved = (
            _map_nucleo_sample_to_structure_atoms(
                design_id=design_id,
                structure=structure,
                chain_map=chain_map,
                atoms_by_res=atoms_by_res,
                bfactor_scale=bfactor_scale,
            )
        )
        padded_coords = _scatter_structure_coords_to_feat_layout(
            str_coords=str_coords,
            feat=feat,
            n_atoms_padded=n_atoms_padded,
        )
        if not np.all(np.isfinite(padded_coords)):
            raise ValueError(
                f"Non-finite scattered coordinates for {design_id!r} sample {sample_idx}."
            )

        folded_coords[sample_idx] = padded_coords
        per_sample_str_coords.append(str_coords)
        per_sample_str_plddt.append(str_plddt)
        per_sample_matched_mask.append(matched_mask)
        per_sample_match_counts.append((matched_resolved, total_resolved))

        with conf_path.open("r", encoding="utf-8") as handle:
            conf = json.load(handle)

        nucleo_plddt[sample_idx] = np.float32(conf["plddt"])
        nucleo_ptm[sample_idx] = np.float32(conf["ptm"])
        nucleo_ptm_rna[sample_idx] = np.float32(
            conf["ptm_rna"] if "ptm_rna" in conf and conf["ptm_rna"] is not None else np.nan
        )
        nucleo_iptm[sample_idx] = np.float32(conf["iptm"])
        nucleo_gpde[sample_idx] = np.float32(conf["gpde"])
        nucleo_ranking_score[sample_idx] = np.float32(conf["ranking_score"])
        nucleo_has_clash[sample_idx] = np.float32(conf["has_clash"])

        chain_plddt = conf.get("chain_plddt")
        chain_ptm = conf.get("chain_ptm")
        chain_pair_iptm = conf.get("chain_pair_iptm")
        chain_pair_gpde = conf.get("chain_pair_gpde")

        if chain_plddt is None or len(chain_plddt) < n_chains:
            raise ValueError(
                f"Nucleo confidence JSON {conf_path} has chain_plddt length "
                f"{0 if chain_plddt is None else len(chain_plddt)}, expected {n_chains}."
            )
        if chain_ptm is None or len(chain_ptm) < n_chains:
            raise ValueError(
                f"Nucleo confidence JSON {conf_path} has chain_ptm length "
                f"{0 if chain_ptm is None else len(chain_ptm)}, expected {n_chains}."
            )
        if chain_pair_iptm is None or len(chain_pair_iptm) < n_chains:
            raise ValueError(
                f"Nucleo confidence JSON {conf_path} has invalid chain_pair_iptm "
                f"for {n_chains} chains."
            )
        if chain_pair_gpde is None or len(chain_pair_gpde) < n_chains:
            raise ValueError(
                f"Nucleo confidence JSON {conf_path} has invalid chain_pair_gpde "
                f"for {n_chains} chains."
            )

        nucleo_design_plddt[sample_idx] = np.float32(
            _mean_or_nan([float(chain_plddt[i]) for i in design_indices])
        )
        nucleo_rna_plddt[sample_idx] = np.float32(
            _mean_or_nan([float(chain_plddt[i]) for i in rna_indices])
        )
        nucleo_design_ptm[sample_idx] = np.float32(
            _mean_or_nan([float(chain_ptm[i]) for i in design_indices])
        )
        nucleo_target_ptm[sample_idx] = np.float32(
            _mean_or_nan([float(chain_ptm[i]) for i in target_indices])
        )
        nucleo_design_to_target_iptm[sample_idx] = np.float32(
            _mean_or_nan(
                [
                    float(chain_pair_iptm[i][j])
                    for i in design_indices
                    for j in target_indices
                ]
            )
        )
        nucleo_design_to_target_gpde[sample_idx] = np.float32(
            _mean_or_nan(
                [
                    float(chain_pair_gpde[i][j])
                    for i in design_indices
                    for j in target_indices
                ]
            )
        )

    # Select best sample for refold_cif by Nucleo's official pLDDT ranker,
    # matching analyze_utils.get_best_folding_sample.
    if np.any(np.isfinite(nucleo_plddt)):
        best_idx = int(np.nanargmax(nucleo_plddt))
    else:
        best_idx = 0

    best_str_coords = per_sample_str_coords[best_idx]
    best_str_plddt = per_sample_str_plddt[best_idx]
    best_matched_mask = per_sample_matched_mask[best_idx]

    refold_atoms = structure.atoms.copy()
    refold_atoms["coords"] = best_str_coords
    refold_atoms["bfactor"] = best_str_plddt
    refold_atoms["plddt"] = best_str_plddt
    # Match stock FoldingWriter's atom-presence contract with Analyze.get_delta_sasa:
    # atoms absent in the input structure stay marked absent in refold_cif.
    refold_atoms["is_present"] = (
        structure.atoms["is_present"].astype(bool) & best_matched_mask
    )

    refold_coords_arr = np.empty(len(refold_atoms), dtype=Coords)
    refold_coords_arr["coords"] = best_str_coords
    refold_ensemble = np.array([(0, len(refold_atoms))], dtype=Ensemble)

    refold_structure = Structure(
        atoms=refold_atoms,
        bonds=structure.bonds.copy(),
        residues=structure.residues.copy(),
        chains=structure.chains.copy(),
        interfaces=structure.interfaces.copy(),
        mask=structure.mask.copy(),
        coords=refold_coords_arr,
        ensemble=refold_ensemble,
    )

    # Build fold_out_npz payload strictly matching Shared Contract A
    fold_out_npz: dict[str, np.ndarray] = {
        "coords": folded_coords.astype(np.float32),
        "res_type": _with_batch_dim(_to_numpy(feat["res_type"])),
        "input_coords": _with_batch_dim(raw_input_coords, expected_min_ndim=4),
        "token_index": _with_batch_dim(_to_numpy(feat["token_index"])),
        "atom_resolved_mask": _with_batch_dim(_to_numpy(feat["atom_resolved_mask"])),
        "atom_to_token": _with_batch_dim(_to_numpy(feat["atom_to_token"])),
        "mol_type": _with_batch_dim(_to_numpy(feat["mol_type"])),
        "backbone_mask": _with_batch_dim(_to_numpy(feat["backbone_mask"])),
        # Provenance
        "folding_backend": np.asarray("nucleo"),
        "nucleo_checkpoint": np.asarray(str(checkpoint_path)),
        "nucleo_model_name": np.asarray(str(model_name)),
        "nucleo_seed": np.asarray(int(seed)),
        "nucleo_num_samples": np.asarray(int(num_samples)),
        "nucleo_runtime_sec": np.asarray(float(runtime_sec)),
        # Native Nucleo confidence metrics (never fabricating Boltz-2 PAE/iPTM keys)
        "nucleo_plddt": nucleo_plddt,
        "nucleo_ptm": nucleo_ptm,
        "nucleo_ptm_rna": nucleo_ptm_rna,
        "nucleo_iptm": nucleo_iptm,
        "nucleo_gpde": nucleo_gpde,
        "nucleo_ranking_score": nucleo_ranking_score,
        "nucleo_has_clash": nucleo_has_clash,
        "nucleo_design_plddt": nucleo_design_plddt,
        "nucleo_rna_plddt": nucleo_rna_plddt,
        "nucleo_design_ptm": nucleo_design_ptm,
        "nucleo_target_ptm": nucleo_target_ptm,
        "nucleo_design_to_target_iptm": nucleo_design_to_target_iptm,
        "nucleo_design_to_target_gpde": nucleo_design_to_target_gpde,
    }

    matched_resolved, total_resolved = per_sample_match_counts[best_idx]
    summary: dict[str, Any] = {
        "design_id": design_id,
        "best_sample_idx": best_idx,
        "matched_resolved_atoms": matched_resolved,
        "total_resolved_atoms": total_resolved,
        "nucleo_runtime_sec": float(runtime_sec),
        "nucleo_plddt": float(nucleo_plddt[best_idx]),
        "nucleo_ptm": float(nucleo_ptm[best_idx]),
        "nucleo_ptm_rna": float(nucleo_ptm_rna[best_idx]),
        "nucleo_iptm": float(nucleo_iptm[best_idx]),
        "nucleo_gpde": float(nucleo_gpde[best_idx]),
        "nucleo_ranking_score": float(nucleo_ranking_score[best_idx]),
        "nucleo_has_clash": float(nucleo_has_clash[best_idx]),
        "nucleo_design_plddt": float(nucleo_design_plddt[best_idx]),
        "nucleo_rna_plddt": float(nucleo_rna_plddt[best_idx]),
        "nucleo_design_ptm": float(nucleo_design_ptm[best_idx]),
        "nucleo_target_ptm": float(nucleo_target_ptm[best_idx]),
        "nucleo_design_to_target_iptm": float(nucleo_design_to_target_iptm[best_idx]),
        "nucleo_design_to_target_gpde": float(nucleo_design_to_target_gpde[best_idx]),
        "chain_map": chain_map,
    }

    return refold_structure, folded_coords, fold_out_npz, summary
