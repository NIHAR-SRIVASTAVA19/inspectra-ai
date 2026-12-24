"""What a saved model depends on, so that a stale or swapped artefact is refused at load time."""
import hashlib
from pathlib import Path

PREPROCESS_SOURCE = Path(__file__).parent / "preprocess.py"


class ModelMismatchError(RuntimeError):
    """The model file, its report, the preprocessing code and the library do not belong together."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preprocess_sha256() -> str:
    """Hash of the preprocessing source, ignoring Windows/Unix line-ending differences."""
    return hashlib.sha256(PREPROCESS_SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
