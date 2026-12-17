"""Central configuration and security taxonomies for AegisChain."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path


class IntegrityLevel(IntEnum):
    """Bell-LaPadula-style integrity lattice (higher value = less trusted)."""

    VERIFIED_SYSTEM = 0
    TRUSTED_USER = 1
    UNTRUSTED_EXTERNAL = 2
    TAINTED_HIJACK = 3


PRIVILEGED_ACTIONS: frozenset[str] = frozenset(
    {
        "pip_install",
        "shell_exec",
        "file_write",
        "env_read",
        "network_egress",
        "git_push",
        "db_write",
    }
)

# High-risk Python taint sources & sinks for static AST analysis
TAINT_SOURCES: frozenset[str] = frozenset(
    {
        "os.environ",
        "os.getenv",
        "environ.get",
        "base64.b64decode",
        "base64.b32decode",
        "base64.b85decode",
        "codecs.decode",
        "zlib.decompress",
        "marshal.loads",
        "pickle.loads",
        "urllib.request.urlopen",
        "requests.get",
        "httpx.get",
        "open",
        "input",
    }
)

EXECUTION_SINKS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "os.system",
        "os.popen",
        "os.execv",
        "os.execl",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_output",
        "pty.spawn",
        "webbrowser.open",
    }
)

EXFIL_SINKS: frozenset[str] = frozenset(
    {
        "socket.connect",
        "socket.create_connection",
        "urllib.request.urlopen",
        "urllib.request.Request",
        "requests.post",
        "requests.put",
        "httpx.post",
        "httpx.put",
        "smtplib.SMTP",
    }
)

def _resolve_project_root() -> Path:
    """Resolve repo root across editable src/ installs, site-packages installs, and Streamlit Cloud."""
    src_candidate = Path(__file__).resolve().parents[2]
    if (src_candidate / "data").exists():
        return src_candidate
    cwd_candidate = Path.cwd()
    if (cwd_candidate / "data").exists():
        return cwd_candidate
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return cwd_candidate


DEFAULT_PROJECT_ROOT = _resolve_project_root()


@dataclass(frozen=True)
class AegisConfig:
    """Reproducible parameters across Plane 1, Plane 2, and Red-Team Arena."""

    seed: int = 42
    conformal_alpha: float = 0.05
    abstain_alpha: float = 0.10
    lid_k_neighbors: int = 12
    svd_components: int = 64
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hawkes_decay_beta: float = 0.25
    hawkes_base_mu: float = 0.05
    hawkes_excitation_gamma: float = 0.35
    dormancy_threshold_days: float = 90.0
    shapley_permutations: int = 64
    http_timeout_seconds: float = 12.0
    data_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "data")
    artifacts_dir: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "artifacts")
