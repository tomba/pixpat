"""ELF reading: the section table of a shared library and its SONAME.

A small parser instead of a readelf dependency; only what the bench
needs."""

from __future__ import annotations

import pathlib
import struct
from dataclasses import dataclass

SHF_ALLOC = 0x2
SHT_DYNAMIC = 6
DT_NULL = 0
DT_SONAME = 14


@dataclass(frozen=True)
class Section:
    name: str
    type: int
    flags: int
    offset: int
    size: int
    link: int


@dataclass(frozen=True)
class Elf:
    data: bytes
    is64: bool
    endian: str
    sections: list[Section]

    def string(self, table: Section, off: int) -> str:
        start = table.offset + off
        return self.data[start : self.data.index(b'\0', start)].decode('ascii')


def read(path: pathlib.Path) -> Elf:
    data = path.read_bytes()
    if data[:4] != b'\x7fELF':
        raise ValueError(f'{path}: not an ELF file')
    endian = '<' if data[5] == 1 else '>'
    is64 = data[4] == 2
    if is64:
        (e_shoff,) = struct.unpack_from(endian + 'Q', data, 0x28)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + 'HHH', data, 0x3A)
        shdr = endian + 'IIQQQQIIQQ'
    else:
        (e_shoff,) = struct.unpack_from(endian + 'I', data, 0x20)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + 'HHH', data, 0x2E)
        shdr = endian + 'IIIIIIIIII'
    raw = [struct.unpack_from(shdr, data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off = raw[e_shstrndx][4]
    sections = []
    for name_off, typ, flags, _addr, off, size, link, *_rest in raw:
        start = str_off + name_off
        name = data[start : data.index(b'\0', start)].decode('ascii')
        sections.append(Section(name, typ, flags, off, size, link))
    return Elf(data, is64, endian, sections)


def alloc_sections(path: pathlib.Path) -> dict[str, int]:
    """Sizes of the SHF_ALLOC sections, by name."""
    return {s.name: s.size for s in read(path).sections if s.flags & SHF_ALLOC}


def soname(path: pathlib.Path) -> str | None:
    """DT_SONAME of a shared library, or None when it has none."""
    elf = read(path)
    fmt = elf.endian + ('qQ' if elf.is64 else 'iI')
    ent = struct.calcsize(fmt)
    for sec in elf.sections:
        if sec.type != SHT_DYNAMIC:
            continue
        strtab = elf.sections[sec.link]
        for pos in range(sec.offset, sec.offset + sec.size, ent):
            tag, val = struct.unpack_from(fmt, elf.data, pos)
            if tag == DT_NULL:
                break
            if tag == DT_SONAME:
                return elf.string(strtab, val)
    return None
