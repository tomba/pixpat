"""Shared-library size: the file, the file stripped, and the ELF
sections that get mapped — `.text` is the number that tracks code."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

from .elf import alloc_sections

# Reported first, in this order; any other allocated section follows.
HEADLINE = ('.text', '.rodata', '.data.rel.ro', '.data', '.bss', '.eh_frame')


def stripped_bytes(path: pathlib.Path) -> int | None:
    """Size after `strip --strip-all`; None when strip is unavailable."""
    strip = shutil.which('strip')
    if strip is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / path.name
        proc = subprocess.run(
            [strip, '--strip-all', '-o', str(out), str(path)], capture_output=True, check=False
        )
        if proc.returncode != 0:
            return None
        return out.stat().st_size


def lib_size(path: str | pathlib.Path) -> dict:
    p = pathlib.Path(path).resolve()
    secs = alloc_sections(p)
    return {
        'bytes': p.stat().st_size,
        'stripped_bytes': stripped_bytes(p),
        'alloc_bytes': sum(secs.values()),
        'sections': secs,
    }


def ordered_sections(secs: dict[str, int]) -> list[tuple[str, int]]:
    head = [(n, secs[n]) for n in HEADLINE if n in secs]
    rest = sorted((n, s) for n, s in secs.items() if n not in HEADLINE)
    return head + rest
