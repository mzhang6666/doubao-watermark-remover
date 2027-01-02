"""List the DLLs a Windows executable imports (no dependencies; used by the CI build to document what the
native exe needs at runtime).

    python tools/pe_imports.py path/to/DoubaoWatermarkRemover.exe
"""

import struct
import sys


def imports(path):
    data = open(path, "rb").read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe:pe + 4] == b"PE\0\0", "not a PE file"
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", data, opt)[0]
    assert magic in (0x10B, 0x20B), "unknown PE optional header"
    # the data directories follow the standard fields: at offset 112 (PE32+) / 96 (PE32); the import table is entry 1
    dd = opt + (112 if magic == 0x20B else 96)
    imp_rva = struct.unpack_from("<I", data, dd + 8)[0]
    sections = []
    for i in range(nsec):
        s = opt + struct.unpack_from("<H", data, pe + 20)[0] + i * 40
        vsize, va, rawsize, raw = struct.unpack_from("<IIII", data, s + 8)
        sections.append((va, max(vsize, rawsize), raw))

    def offset(rva):
        for va, size, raw in sections:
            if va <= rva < va + size:
                return rva - va + raw
        raise ValueError(f"rva {rva:#x} not in any section")

    names = []
    pos = offset(imp_rva)
    while True:
        ilt, _ts, _fwd, name_rva, _iat = struct.unpack_from("<IIIII", data, pos)
        if name_rva == 0:
            break
        o = offset(name_rva)
        names.append(data[o:data.index(b"\0", o)].decode("ascii", "replace"))
        pos += 20
    return names


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        for name in imports(sys.argv[1]):
            print(name)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"pe_imports: {e}")
