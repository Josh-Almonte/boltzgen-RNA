"""BoltzGen Task implementation for batched Nucleo RNA-peptide refolding."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from boltzgen.data import const
from boltzgen.data.write.mmcif import to_mmcif
from boltzgen.task.nucleo.adapter import (
    UnsupportedChemistryError,
    _safe_nucleo_path_name,
    build_nucleo_input_for_candidate,
    parse_nucleo_outputs_to_boltzgen,
)
from boltzgen.task.nucleo.runtime import (
    build_nucleo_env,
    build_predict_rna_command,
    file_sha256,
    resolve_checkpoint_dir,
    resolve_checkpoint_path,
    resolve_nucleo_python,
    resolve_nucleo_repo,
    run_nucleo_subprocess,
)
from boltzgen.task.predict.data_from_generated import FromGeneratedDataModule
from boltzgen.task.predict.writer import _write_npz_atomically
from boltzgen.task.task import Task

logger = logging.getLogger(__name__)

_FORWARD_TIME_RE = re.compile(
    r"\]\s+(?P<name>\S+)\s+succeeded\.\s+Forward time:\s+(?P<sec>[0-9]+(?:\.[0-9]+)?)s\."
)

_UNAVOIDABLE_DIFFERENCES: list[str] = [
    (
        "Nucleo runs in an isolated Python/CUDA environment (.venv-nucleo) via "
        "runner/predict_rna.py rather than in-process Boltz-2 Lightning."
    ),
    (
        "Nucleo emits native confidence metrics (nucleo_plddt, nucleo_ptm, "
        "nucleo_ptm_rna, nucleo_iptm, nucleo_gpde, nucleo_ranking_score, "
        "nucleo_has_clash, and chain-derived design/target splits) rather than "
        "Boltz-2 PAE/iPSAE keys."
    ),
    (
        "When use_target_template=True, target conditioning uses an RNA-only "
        "C1' template_cif containing zero designed peptide atoms and zero "
        "contact/secondary-structure/atom-template restraints, rather than "
        "Boltz-2 token frame template tensors."
    ),
    (
        "The sequence-only RNA-peptide adapter explicitly rejects modified "
        "residues, cyclized peptides, covalent peptide bonds/disulfides, and "
        "nonpolymer ligands rather than silently dropping unsupported chemistry."
    ),
]


def _write_text_atomically(path: Path, text: str) -> None:
    """Write a UTF-8 text file atomically via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _parse_forward_times(log_text: str) -> dict[str, float]:
    """Parse per-sample ``Forward time: X.Ys.`` entries from Nucleo logs."""
    times: dict[str, float] = {}
    for match in _FORWARD_TIME_RE.finditer(log_text):
        times[match.group("name")] = float(match.group("sec"))
    return times


def _read_nucleo_error_file(dump_dir: Path, design_id: str) -> str | None:
    """Read Nucleo's per-sample or global error log if present."""
    safe_id = _safe_nucleo_path_name(design_id)
    for candidate in (
        dump_dir / "ERR" / f"{safe_id}.txt",
        dump_dir / "ERR" / "error.txt",
    ):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text[:2000]
    return None


class NucleoFold(Task):
    """Refold BoltzGen RNA-peptide designs using Nucleo in batched subprocess mode."""

    def __init__(
        self,
        data: FromGeneratedDataModule,
        design_dir: str,
        output: str | None = None,
        nucleo_repo: str | None = None,
        nucleo_python: str | None = None,
        checkpoint_dir: str | None = None,
        model_name: str = "nucleo_post_casp",
        seed: int = 101,
        num_samples: int = 1,
        use_msa: bool = False,
        rna_msa_map: dict[str, str] | None = None,
        use_target_template: bool = True,
        allow_missing_protein_msa: bool = True,
        skip_existing: bool = False,
        timeout_sec: int = 1800,
    ) -> None:
        self.data = data
        self.design_dir = Path(design_dir)
        self.output = Path(output) if output is not None else None
        self.nucleo_repo = nucleo_repo
        self.nucleo_python = nucleo_python
        self.checkpoint_dir = checkpoint_dir
        self.model_name = str(model_name)
        self.seed = int(seed)
        self.num_samples = int(num_samples)
        self.use_msa = bool(use_msa)
        self.rna_msa_map: dict[str, str] | None = (
            {str(k): str(v) for k, v in rna_msa_map.items()}
            if isinstance(rna_msa_map, Mapping)
            else None
        )
        self.use_target_template = bool(use_target_template)
        self.allow_missing_protein_msa = bool(allow_missing_protein_msa)
        self.skip_existing = bool(skip_existing)
        self.timeout_sec = int(timeout_sec)

    def run(self, config: OmegaConf | None = None) -> None:  # noqa: ARG002
        """Run batched Nucleo refolding and export BoltzGen refold artifacts."""
        if self.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")

        nucleo_python = resolve_nucleo_python(self.nucleo_python)
        nucleo_repo = resolve_nucleo_repo(self.nucleo_repo)
        checkpoint_dir = resolve_checkpoint_dir(
            self.checkpoint_dir, nucleo_repo=nucleo_repo
        )
        checkpoint_path = resolve_checkpoint_path(checkpoint_dir, self.model_name)
        checkpoint_sha256 = file_sha256(checkpoint_path)

        refold_cif_dir = self.design_dir / const.refold_cif_dirname
        fold_out_dir = self.design_dir / const.folding_dirname
        work_base = self.output if self.output is not None else self.design_dir
        work_dir = work_base / "nucleo_work"
        templates_dir = work_dir / "templates"
        dump_dir = work_dir / "dump"

        refold_cif_dir.mkdir(parents=True, exist_ok=True)
        fold_out_dir.mkdir(parents=True, exist_ok=True)
        templates_dir.mkdir(parents=True, exist_ok=True)
        dump_dir.mkdir(parents=True, exist_ok=True)

        predict_set = self.data.predict_set
        generated_paths = list(predict_set.generated_paths)
        metadata_paths = list(predict_set.metadata_paths)
        native_paths = list(predict_set.native_paths)

        attempted_design_ids: list[str] = []
        skipped_design_ids: list[str] = []
        succeeded_design_ids: list[str] = []
        failed_design_ids: dict[str, str] = {}
        per_design_runtime_sec: dict[str, float] = {}
        pending_items: list[dict[str, Any]] = []

        # 1. Load, validate, and build batched Nucleo inputs without __getitem__ fallback
        for meta_path, gen_path, nat_path in zip(
            metadata_paths, generated_paths, native_paths
        ):
            design_id = Path(gen_path).stem
            out_cif = refold_cif_dir / f"{design_id}.cif"
            out_npz = fold_out_dir / f"{design_id}.npz"

            if self.skip_existing and out_cif.is_file() and out_npz.is_file():
                skipped_design_ids.append(design_id)
                continue

            attempted_design_ids.append(design_id)

            try:
                feat = predict_set.getitem_from_paths(meta_path, gen_path, nat_path)
            except Exception as exc:  # noqa: BLE001
                reason = f"Failed to load design {design_id}: {type(exc).__name__}: {exc}"
                logger.warning(reason)
                failed_design_ids[design_id] = reason
                continue

            if feat.get("exception", False):
                reason = f"Dataset flagged exception=True for design {design_id}."
                logger.warning(reason)
                failed_design_ids[design_id] = reason
                continue

            try:
                candidate_input = build_nucleo_input_for_candidate(
                    design_id=design_id,
                    feat=feat,
                    work_dir=templates_dir,
                    use_target_template=self.use_target_template,
                    use_msa=self.use_msa,
                    rna_msa_map=self.rna_msa_map,
                )
            except UnsupportedChemistryError as exc:
                reason = f"UnsupportedChemistryError: {exc}"
                logger.warning("Skipping %s: %s", design_id, reason)
                failed_design_ids[design_id] = reason
                continue
            except Exception as exc:  # noqa: BLE001
                reason = f"Failed to build Nucleo input: {type(exc).__name__}: {exc}"
                logger.warning("Skipping %s: %s", design_id, reason)
                failed_design_ids[design_id] = reason
                continue

            pending_items.append(
                {
                    "design_id": design_id,
                    "feat": feat,
                    "candidate_input": candidate_input,
                }
            )

        batch_runtime_sec = 0.0
        subprocess_returncode: int | None = None
        parsed_forward_times: dict[str, float] = {}
        subprocess_error_tail = ""

        # 2. Execute predict_rna.py once for the entire batch
        if pending_items:
            input_json_path = work_dir / "input.json"
            batched_entries = [
                item["candidate_input"]["nucleo_entry"] for item in pending_items
            ]
            _write_text_atomically(
                input_json_path,
                json.dumps(batched_entries, indent=2) + "\n",
            )

            cmd = build_predict_rna_command(
                nucleo_python=nucleo_python,
                nucleo_repo=nucleo_repo,
                input_json_path=input_json_path,
                dump_dir=dump_dir,
                checkpoint_dir=checkpoint_dir,
                model_name=self.model_name,
                seed=self.seed,
                num_samples=self.num_samples,
                use_msa=self.use_msa,
                use_target_template=self.use_target_template,
                allow_missing_protein_msa=self.allow_missing_protein_msa,
            )
            env = build_nucleo_env()

            t0 = time.monotonic()
            proc = run_nucleo_subprocess(
                cmd,
                cwd=nucleo_repo,
                env=env,
                timeout_sec=self.timeout_sec,
            )
            batch_runtime_sec = time.monotonic() - t0
            subprocess_returncode = int(proc.returncode)

            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
            _write_text_atomically(work_dir / "nucleo_stdout.log", stdout_text)
            _write_text_atomically(work_dir / "nucleo_stderr.log", stderr_text)

            combined_logs = f"{stdout_text}\n{stderr_text}"
            parsed_forward_times = _parse_forward_times(combined_logs)
            if subprocess_returncode != 0:
                tail = (stderr_text or stdout_text).strip()[-1000:]
                subprocess_error_tail = (
                    f"Nucleo subprocess exited with returncode={subprocess_returncode}. "
                    f"Log tail: {tail}"
                )
                logger.warning(subprocess_error_tail)

            fallback_per_design_sec = batch_runtime_sec / max(1, len(pending_items))

            # 3. Parse per-design outputs and publish refold_cif + fold_out_npz atomically
            for item in pending_items:
                design_id = item["design_id"]
                feat = item["feat"]
                chain_map = item["candidate_input"]["chain_map"]
                design_runtime = parsed_forward_times.get(
                    design_id, fallback_per_design_sec
                )

                try:
                    refold_structure, _folded_coords, fold_out_npz, _summary = (
                        parse_nucleo_outputs_to_boltzgen(
                            design_id=design_id,
                            feat=feat,
                            chain_map=chain_map,
                            nucleo_dump_dir=dump_dir,
                            seed=self.seed,
                            num_samples=self.num_samples,
                            checkpoint_path=str(checkpoint_path),
                            model_name=self.model_name,
                            runtime_sec=design_runtime,
                        )
                    )
                    cif_text = to_mmcif(refold_structure)

                    # Match FoldingWriter atomic publish order: unlink old NPZ,
                    # write CIF, then atomically publish the NPZ completion marker last.
                    archive_path = fold_out_dir / f"{design_id}.npz"
                    cif_path = refold_cif_dir / f"{design_id}.cif"
                    archive_path.unlink(missing_ok=True)
                    _write_text_atomically(cif_path, cif_text)
                    _write_npz_atomically(archive_path, **fold_out_npz)
                except Exception as exc:  # noqa: BLE001
                    err_text = _read_nucleo_error_file(dump_dir, design_id)
                    parts = [f"{type(exc).__name__}: {exc}"]
                    if err_text and err_text not in parts[0]:
                        parts.append(f"Nucleo ERR: {err_text}")
                    if subprocess_error_tail:
                        parts.append(subprocess_error_tail)
                    reason = " | ".join(parts)
                    logger.warning("Nucleo refolding failed for %s: %s", design_id, reason)
                    failed_design_ids[design_id] = reason
                    continue

                per_design_runtime_sec[design_id] = float(design_runtime)
                succeeded_design_ids.append(design_id)

        # 4. Write provenance & status manifest atomically
        manifest_payload: dict[str, Any] = {
            "folding_backend": "nucleo",
            "model_name": self.model_name,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "nucleo_repo": str(nucleo_repo),
            "nucleo_python": str(nucleo_python),
            "seed": self.seed,
            "num_samples": self.num_samples,
            "use_msa": self.use_msa,
            "use_target_template": self.use_target_template,
            "allow_missing_protein_msa": self.allow_missing_protein_msa,
            "subprocess_returncode": subprocess_returncode,
            "batch_runtime_sec": float(batch_runtime_sec),
            "per_design_runtime_sec": per_design_runtime_sec,
            "attempted_count": len(attempted_design_ids),
            "succeeded_design_ids": succeeded_design_ids,
            "skipped_design_ids": skipped_design_ids,
            "failed_design_ids": failed_design_ids,
            "unavoidable_differences": _UNAVOIDABLE_DIFFERENCES,
        }
        manifest_path = fold_out_dir / "nucleo_run_manifest.json"
        _write_text_atomically(
            manifest_path,
            json.dumps(manifest_payload, indent=2) + "\n",
        )

        # 5. Surface total failure loudly; allow partial success with clear summary
        if len(attempted_design_ids) >= 1 and len(succeeded_design_ids) == 0:
            failure_lines = "\n".join(
                f"  - {did}: {reason}" for did, reason in failed_design_ids.items()
            )
            raise RuntimeError(
                f"All {len(attempted_design_ids)} Nucleo refolding attempt(s) failed "
                f"(manifest written to {manifest_path}):\n{failure_lines}"
            )

        if failed_design_ids:
            logger.warning(
                "Nucleo refolding completed with partial failures: "
                "%d succeeded, %d failed, %d skipped (see %s).",
                len(succeeded_design_ids),
                len(failed_design_ids),
                len(skipped_design_ids),
                manifest_path,
            )
        else:
            logger.info(
                "Nucleo refolding completed: %d succeeded, %d skipped (manifest: %s).",
                len(succeeded_design_ids),
                len(skipped_design_ids),
                manifest_path,
            )
