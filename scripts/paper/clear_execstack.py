"""Clear the executable-stack flag of ELF shared libraries (same as `patchelf --clear-execstack`).

glibc >= 2.41 refuses to load libraries that request an executable stack, e.g. Julia 1.10.2's libopenlibm:
    "cannot enable executable stack as shared object requires: Invalid argument"
The flag is not needed by openlibm.  A backup <file>.orig is written next to each patched file.

    python scripts/paper/clear_execstack.py ~/julia-1.10.2-linux-x86_64/julia-1.10.2/lib/julia/libopenlibm.so.4.0
"""
import shutil
import struct
import sys

PT_GNU_STACK, PF_X = 0x6474E551, 1

for path in sys.argv[1:]:
    b = bytearray(open(path, "rb").read())
    assert b[:4] == b"\x7fELF" and b[4] == 2, f"{path}: not a 64-bit ELF file"
    phoff, = struct.unpack_from("<Q", b, 0x20)
    phsz, phn = struct.unpack_from("<HH", b, 0x36)
    changed = False
    for i in range(phn):
        o = phoff + i * phsz
        if struct.unpack_from("<I", b, o)[0] == PT_GNU_STACK:
            flags, = struct.unpack_from("<I", b, o + 4)
            if flags & PF_X:
                struct.pack_into("<I", b, o + 4, flags & ~PF_X)
                changed = True
    if changed:
        shutil.copy2(path, path + ".orig")
        open(path, "wb").write(b)
        print(f"cleared executable stack: {path} (backup {path}.orig)")
    else:
        print(f"no change needed: {path}")
