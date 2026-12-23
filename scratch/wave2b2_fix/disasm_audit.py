import hashlib
import pathlib
import re
import struct
import subprocess
import sys

exe = pathlib.Path("target/release/verification.exe")
b = exe.read_bytes()
exe_sha256 = hashlib.sha256(b).hexdigest().upper()

def g(fmt, at):
    return struct.unpack_from("<" + fmt, b, at)

pe, = g("I", 0x3C)
n, = g("H", pe + 6)
oplen, = g("H", pe + 20)
opt = pe + 24
base, = g("Q", opt + 24)
rva, size = g("II", opt + 112 + 3 * 8)
st = opt + oplen
secs = []
for i in range(n):
    vlen, va, rlen, raw = g("IIII", st + i * 40 + 8)
    secs.append((va, max(vlen, rlen), raw))

def off(rv):
    for va, sec_n, raw in secs:
        if va <= rv < va + sec_n:
            return raw + rv - va
    raise ValueError(rv)

def alloc(urva, depth=0):
    if depth >= 8:
        return 0
    u = off(urva)
    vers, prs, nc, fr = g("BBBB", u)
    flags = vers >> 3
    j = 0
    total = 0
    while j < nc:
        code, op = g("BB", u + 4 + 2 * j)
        typ = op & 15
        info = op >> 4
        if typ == 0:
            total += 8
        elif typ == 1:
            if info == 0:
                total += 8 * g("H", u + 6 + 2 * j)[0]
                j += 1
            elif info == 1:
                total += g("I", u + 6 + 2 * j)[0]
                j += 2
        elif typ == 2:
            total += 8 * info + 8
        elif typ in (4, 8):
            j += 1
        elif typ in (5, 9):
            j += 2
        elif typ == 10:
            total += 48 if info else 40
        j += 1
    if flags & 0x04:  # UNW_FLAG_CHAININFO
        chain_off = u + 4 + 2 * ((nc + 1) & ~1)
        _cb, _ce, chain_unw = g("III", chain_off)
        total += alloc(chain_unw, depth + 1)
    return total

db = r"C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/dumpbin.exe"
p = subprocess.Popen([db, "/DISASM:NOBYTES", str(exe)], stdout=subprocess.PIPE, text=True, errors="replace")
label = None
syms = {}
fma_whole = 0
fma_mech = 0
octs = set()
is_mech = False
for line0 in p.stdout:
    l = line0.rstrip()
    if l and not l[0].isspace() and l.endswith(":"):
        label = l[:-1]
        is_mech = bool(re.search(r"sim_life.*(?:mechanics|proto3_simd|legged_oct_avx2)", label))
        if "step_legged_3d_oct_opt_audited_avx2" in label:
            octs.add(label)
        continue
    if len(l) > 20 and l.startswith("  ") and l[18] == ":":
        if label is not None:
            try:
                syms[int(l[2:18], 16) - base] = label
            except ValueError:
                pass
            label = None
        if re.match(r"^  [0-9A-F]+:\s+v?f(?:n?madd|n?msub|maddsub|msubadd)", l):
            fma_whole += 1
            if is_mech:
                fma_mech += 1
rc = p.wait()
if rc != 0:
    print(f"ERROR: dumpbin exited {rc}", file=sys.stderr)
    sys.exit(rc)

matches = []
for i in range(0, size, 12):
    beg, end, unw = g("III", off(rva) + i)
    lbl = syms.get(beg, "")
    if re.search(r"sim_life.*(?:mechanics|proto3_simd|legged_oct_avx2)", lbl):
        matches.append((alloc(unw), lbl))

over_65536 = sum(1 for bytes_, _ in matches if bytes_ >= 65536)
print(f"EXE_SHA256={exe_sha256}")
print(f"DUMPBIN_RC={rc}")
print(f"FMA_WHOLE_EXE={fma_whole}")
print(f"FMA_MECHANICS={fma_mech}")
print(f"AUDITED_OCT_MONOS={len(octs)}")
for s in sorted(octs):
    print(f"OCT: {s}")
print(f"NAMED_MECH_UNWIND_FNS={len(matches)}")
print(f"MAX_MECH_FRAME_BYTES={max(matches)[0]}")
print(f"OVER_65536_FRAMES={over_65536}")
for item in sorted(matches, reverse=True)[:10]:
    print(f"TOP_FRAME: {item[0]} {item[1]}")

if fma_mech != 0 or over_65536 != 0 or len(octs) != 4:
    sys.exit(1)
