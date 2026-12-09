"""Runtime path resolution, environment setup, and command builders for Nucleo."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

ENV_NUCLEO_PYTHON = "BOLTZGEN_NUCLEO_PYTHON"
ENV_NUCLEO_REPO = "BOLTZGEN_NUCLEO_REPO"
ENV_NUCLEO_CHECKPOINT_DIR = "BOLTZGEN_NUCLEO_CHECKPOINT_DIR"

_PTXAS_CANDIDATES = (
    Path("/usr/local/cuda-13.0/bin/ptxas"),
    Path("/usr/local/cuda/bin/ptxas"),
)


def _boltzgen_repo_root() -> Path:
    """Return the BoltzGen repository root relative to this module."""
    # .../boltzgen/src/boltzgen/task/nucleo/runtime.py -> .../boltzgen
    return Path(__file__).resolve().parents[4]


def _abspath_no_symlink(path: str | Path) -> Path:
    """Return an absolute path without resolving symlinks (preserves venv Python shims)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def resolve_nucleo_python(nucleo_python: str | Path | None = None) -> Path:
    """Resolve the Python interpreter inside the Nucleo runtime environment.

    Note: Symlinks are intentionally NOT resolved so virtualenv interpreters
    (e.g. ``.venv-nucleo/bin/python`` -> system/uv ``python3.11``) retain their
    ``pyvenv.cfg`` activation context.

    Resolution priority:
    1. Explicit ``nucleo_python`` argument
    2. ``BOLTZGEN_NUCLEO_PYTHON`` environment variable
    3. Auto-detected sibling ``.venv-nucleo/bin/python`` relative to repo root
    """
    if nucleo_python is not None:
        path = _abspath_no_symlink(nucleo_python)
        if not path.is_file():
            raise FileNotFoundError(
                f"Configured nucleo_python does not exist: {path}"
            )
        return path

    env_val = os.environ.get(ENV_NUCLEO_PYTHON)
    if env_val:
        path = _abspath_no_symlink(env_val)
        if not path.is_file():
            raise FileNotFoundError(
                f"{ENV_NUCLEO_PYTHON} points to a missing interpreter: {path}"
            )
        return path

    repo_root = _boltzgen_repo_root()
    candidates = [
        repo_root / ".venv-nucleo" / "bin" / "python",
        repo_root.parent / ".venv-nucleo" / "bin" / "python",
        Path.cwd() / ".venv-nucleo" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return _abspath_no_symlink(candidate)

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not locate Nucleo Python interpreter. Pass `nucleo_python`, "
        f"set `{ENV_NUCLEO_PYTHON}`, or create `.venv-nucleo`. Searched: {searched}"
    )


def resolve_nucleo_repo(nucleo_repo: str | Path | None = None) -> Path:
    """Resolve the Nucleo repository checkout containing ``runner/predict_rna.py``.

    Resolution priority:
    1. Explicit ``nucleo_repo`` argument
    2. ``BOLTZGEN_NUCLEO_REPO`` environment variable
    3. Auto-detected sibling ``nucleo/`` checkout relative to BoltzGen repo root
    """
    if nucleo_repo is not None:
        path = Path(nucleo_repo).expanduser().resolve()
        predict_script = path / "runner" / "predict_rna.py"
        if not predict_script.is_file():
            raise FileNotFoundError(
                f"Configured nucleo_repo is missing runner/predict_rna.py: {path}"
            )
        return path

    env_val = os.environ.get(ENV_NUCLEO_REPO)
    if env_val:
        path = Path(env_val).expanduser().resolve()
        predict_script = path / "runner" / "predict_rna.py"
        if not predict_script.is_file():
            raise FileNotFoundError(
                f"{ENV_NUCLEO_REPO} is missing runner/predict_rna.py: {path}"
            )
        return path

    repo_root = _boltzgen_repo_root()
    candidates = [
        repo_root.parent / "nucleo",
        repo_root / "nucleo",
        Path.cwd() / "nucleo",
    ]
    for candidate in candidates:
        if (candidate / "runner" / "predict_rna.py").is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not locate Nucleo repository checkout with runner/predict_rna.py. "
        f"Pass `nucleo_repo` or set `{ENV_NUCLEO_REPO}`. Searched: {searched}"
    )


def resolve_checkpoint_dir(
    checkpoint_dir: str | Path | None = None,
    *,
    nucleo_repo: str | Path | None = None,
) -> Path:
    """Resolve the directory holding Nucleo checkpoint ``.pt`` files.

    Resolution priority:
    1. Explicit ``checkpoint_dir`` argument
    2. ``BOLTZGEN_NUCLEO_CHECKPOINT_DIR`` environment variable
    3. ``<nucleo_repo>/release_data/checkpoints``
    """
    if checkpoint_dir is not None:
        path = Path(checkpoint_dir).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"Configured checkpoint_dir does not exist: {path}"
            )
        return path

    env_val = os.environ.get(ENV_NUCLEO_CHECKPOINT_DIR)
    if env_val:
        path = Path(env_val).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(
                f"{ENV_NUCLEO_CHECKPOINT_DIR} points to a missing directory: {path}"
            )
        return path

    resolved_repo = resolve_nucleo_repo(nucleo_repo)
    default_dir = (resolved_repo / "release_data" / "checkpoints").resolve()
    if not default_dir.is_dir():
        raise FileNotFoundError(
            f"Default Nucleo checkpoint directory does not exist: {default_dir}. "
            f"Pass `checkpoint_dir` or set `{ENV_NUCLEO_CHECKPOINT_DIR}`."
        )
    return default_dir


def resolve_checkpoint_path(
    checkpoint_dir: str | Path,
    model_name: str,
) -> Path:
    """Resolve and verify ``<checkpoint_dir>/<model_name>.pt``."""
    ckpt_path = (Path(checkpoint_dir) / f"{model_name}.pt").resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Nucleo checkpoint file not found: {ckpt_path}"
        )
    return ckpt_path


def build_nucleo_env(
    base_env: Mapping[str, str] | None = None,
    *,
    ptxas_candidates: tuple[Path, ...] = _PTXAS_CANDIDATES,
) -> dict[str, str]:
    """Construct the subprocess environment for ``runner/predict_rna.py``.

    Ensures Blackwell-safe defaults when unset:
    - ``LAYERNORM_TYPE=openfold`` (prevents NaNs on compute capability >= 10)
    - ``TRITON_PTXAS_PATH`` pointing to CUDA 13.0 or default CUDA ``ptxas``
      when present on disk.
    """
    env = dict(os.environ if base_env is None else base_env)

    if not env.get("LAYERNORM_TYPE"):
        env["LAYERNORM_TYPE"] = "openfold"

    if not env.get("TRITON_PTXAS_PATH"):
        for candidate in ptxas_candidates:
            if candidate.is_file():
                env["TRITON_PTXAS_PATH"] = str(candidate)
                break

    return env


def build_predict_rna_command(
    *,
    nucleo_python: str | Path,
    nucleo_repo: str | Path,
    input_json_path: str | Path,
    dump_dir: str | Path,
    checkpoint_dir: str | Path,
    model_name: str = "nucleo_post_casp",
    seed: int = 101,
    num_samples: int = 1,
    use_msa: bool = False,
    use_target_template: bool = True,
    allow_missing_protein_msa: bool = True,
) -> list[str]:
    """Build the exact CLI invocation for Nucleo's ``runner/predict_rna.py``."""
    repo_path = Path(nucleo_repo)
    return [
        str(nucleo_python),
        str(repo_path / "runner" / "predict_rna.py"),
        "--use_wandb",
        "False",
        "--input_json_path",
        str(input_json_path),
        "--dump_dir",
        str(dump_dir),
        "--load_checkpoint_dir",
        str(checkpoint_dir),
        "--model_name",
        str(model_name),
        "--seeds",
        str(int(seed)),
        "--sample_diffusion.N_sample",
        str(int(num_samples)),
        "--use_msa",
        "True" if use_msa else "False",
        "--data.template.enable_3D",
        "True" if use_target_template else "False",
        "--allow_missing_protein_msa",
        "True" if allow_missing_protein_msa else "False",
        "--ranking.top_n",
        str(int(num_samples)),
        "--ranking.rank_by",
        "plddt",
    ]


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_nucleo_subprocess(
    cmd: list[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    timeout_sec: int = 1800,
) -> subprocess.CompletedProcess[str]:
    """Execute ``runner/predict_rna.py`` in the Nucleo repository directory."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
