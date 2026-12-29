"""Saved SEC filings that are web pages.

A filed page (.htm) is kept zipped, one page to a file: `NAME.htm.zip` holds `NAME.htm`. The pages are large, and they
are read by the code and not by someone browsing the repository. Everything that opens a saved page goes through this
module, which reads the page itself where it is on disk and the zipped copy where it is not, so a caller names the
page and need not know how it is stored.

    python -m cmbs.filings FOLDER        # zip every page in a folder, and remove the pages
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ZIPPED = ".zip"
PAGE = (".htm", ".html")
FIXED_DATE = (1980, 1, 1, 0, 0, 0)        # so that zipping the same page twice gives the same file


def zipped(path: str | Path) -> Path:
    """Where the zipped copy of a page is kept."""
    path = Path(path)
    return path.with_name(path.name + ZIPPED)


def on_file(path: str | Path) -> bool:
    return Path(path).exists() or zipped(path).exists()


def read_bytes(path: str | Path) -> bytes:
    """The page as filed, from the page itself or from its zipped copy."""
    path = Path(path)
    if path.exists():
        return path.read_bytes()
    packed = zipped(path)
    if not packed.exists():
        raise FileNotFoundError(f"neither {path.name} nor {packed.name} is in {path.parent}")
    with zipfile.ZipFile(packed) as archive:
        return archive.read(path.name)


def read_text(path: str | Path, errors: str = "replace") -> str:
    return read_bytes(path).decode("utf-8", errors=errors)


def save(path: str | Path, content: bytes) -> Path:
    """Keep a page zipped under its own name. Returns the file written."""
    path = Path(path)
    packed = zipped(path)
    member = zipfile.ZipInfo(path.name, date_time=FIXED_DATE)
    member.compress_type = zipfile.ZIP_DEFLATED
    member.external_attr = 0o644 << 16
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr(member, content, compresslevel=9)
    return packed


def pages(folder: str | Path, pattern: str) -> list[Path]:
    """The pages in a folder whose names match, zipped or not, each named as the page."""
    folder = Path(folder)
    found = set(folder.glob(pattern)) | {p.with_name(p.name[:-len(ZIPPED)]) for p in folder.glob(pattern + ZIPPED)}
    return sorted(found)


def zip_folder(folder: str | Path) -> list[Path]:
    """Zip every page under a folder and remove the page, after checking the zipped copy reads back the same."""
    done = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in PAGE and p.is_file()):
        content = path.read_bytes()
        packed = save(path, content)
        with zipfile.ZipFile(packed) as archive:
            if archive.read(path.name) != content:
                raise OSError(f"{packed} does not read back as {path.name}")
        path.unlink()
        done.append(packed)
    return done


if __name__ == "__main__":
    for written in zip_folder(sys.argv[1]):
        print(written)
