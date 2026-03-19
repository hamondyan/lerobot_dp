from pathlib import Path
import sys


def _ensure_repo_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    src_root = repo_root / "src"
    if src_root.is_dir():
        src_root_str = str(src_root)
        if src_root_str not in sys.path:
            sys.path.append(src_root_str)


_ensure_repo_src_on_path()

__all__ = ["_ensure_repo_src_on_path"]
