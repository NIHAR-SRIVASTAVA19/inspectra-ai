"""Local filesystem storage for original evidence. Originals are immutable; paths are
stored relative to the configured root so the browser never sees filesystem paths."""
import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

CHUNK = 1024 * 1024


class FileTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class StagedFile:
    temp_path: Path
    sha256: str
    size: int


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .") or "upload"
    return base[:255]


class FileStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def stage(self, source: BinaryIO, max_bytes: int) -> StagedFile:
        """Stream an upload to a temp file while hashing it (so duplicates can be detected)."""
        tmp_dir = self.root / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        with tempfile.NamedTemporaryFile(dir=tmp_dir, delete=False) as out:
            tmp = Path(out.name)
            while chunk := source.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    out.close()
                    tmp.unlink(missing_ok=True)
                    raise FileTooLargeError(f"File exceeds {max_bytes} bytes")
                digest.update(chunk)
                out.write(chunk)
        return StagedFile(tmp, digest.hexdigest(), size)

    def evidence_dir(self, asset_id: UUID, inspection_id: UUID, evidence_id: UUID) -> str:
        return f"assets/{asset_id}/inspections/{inspection_id}/evidence/{evidence_id}"

    def commit(self, staged: StagedFile, relative_dir: str, filename: str) -> str:
        """Move a staged file into its final original/ folder; returns the relative path."""
        rel = f"{relative_dir}/original/{safe_filename(filename)}"
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staged.temp_path), dest)
        return rel

    def discard(self, staged: StagedFile) -> None:
        staged.temp_path.unlink(missing_ok=True)

    def delete_dir(self, relative_dir: str) -> None:
        shutil.rmtree(self.root / relative_dir, ignore_errors=True)

    def absolute(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Path escapes storage root")
        return path

    def report_path(self, asset_id: UUID, inspection_id: UUID, version: int) -> str:
        return f"assets/{asset_id}/inspections/{inspection_id}/reports/v{version}/report.pdf"

    def write_bytes(self, relative_path: str, data: bytes) -> str:
        dest = self.absolute(relative_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return relative_path
