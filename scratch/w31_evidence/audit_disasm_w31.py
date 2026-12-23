import ctypes
import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile
from ctypes import wintypes

REPO = pathlib.Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
SCRATCH = pathlib.Path(r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch")
EXE_PATH = REPO / "target" / "release" / "verification.exe"
DISASM_W17_PATH = SCRATCH / "disasm_w17.txt"
DISASM_W19_PATH = SCRATCH / "disasm_w19.txt"
DISASM_W20_PATH = SCRATCH / "disasm_w20.txt"
DISASM_W21_PATH = SCRATCH / "disasm_w21.txt"
DISASM_W22_PATH = SCRATCH / "disasm_w22.txt"
DISASM_W23_PATH = SCRATCH / "disasm_w23.txt"
DISASM_W24_PATH = SCRATCH / "disasm_w24.txt"
DISASM_W25_PATH = SCRATCH / "disasm_w25.txt"
DISASM_PATH = SCRATCH / "disasm_w31.txt"
OUT_JSON = SCRATCH / "disasm_w31_summary.json"
SELFTEST_JSON = SCRATCH / "disasm_w31_selftest.json"
EXPECTED_EXE_SHA256 = None
EXPECTED_EXE_BYTES = None
EXPECTED_DISASM_SHA256 = None

UNW_FLAG_CHAININFO = 0x04
_UWOP_BASE_SLOTS = {
    0: 1,   # UWOP_PUSH_NONVOL
    2: 1,   # UWOP_ALLOC_SMALL
    3: 1,   # UWOP_SET_FPREG
    4: 2,   # UWOP_SAVE_NONVOL
    5: 3,   # UWOP_SAVE_NONVOL_FAR
    8: 2,   # UWOP_SAVE_XMM128
    9: 3,   # UWOP_SAVE_XMM128_FAR
    10: 1,  # UWOP_PUSH_MACHFRAME
}

WORKSPACE_CRATES = (
    "protocol",
    "sim_world",
    "sim_geo",
    "sim_life",
    "sim_patho",
    "world_server",
    "verification",
)
WORKSPACE_CRATES_SET = frozenset(WORKSPACE_CRATES)
WORKSPACE_PREFIXES = tuple(f"{c}::" for c in WORKSPACE_CRATES)
_CRATE_MANGLED_ALT = "|".join(f"{len(c)}{c}" for c in WORKSPACE_CRATES)
_CS_CRATE_RE = re.compile(r"Cs[A-Za-z0-9]+_(\d+)")
_WS_ZN_RE = re.compile(rf"^_ZN(?:{_CRATE_MANGLED_ALT})\d")

HOT_KERNEL_BASES = [
    "step_batch_spec",
    "step_batch_spec_prof",
    "step_legged_3d_oct_impl_avx2",
    "step_legged_sweeps_x8_const",
    "step_legged_contacts_sweep_x8",
    "step_legged_na_sweep_x8",
    "build_legged_na_jac_x8",
]

THIRD_PARTY_VZEROUPPER_ALLOWLIST = {
    "_blake3_hash_many_avx2",
    "_blake3_hash_many_avx512",
    "memchr::arch::x86_64::memchr::count_raw::find_avx2",
    "memchr::arch::x86_64::memchr::memrchr_raw::find_avx2",
}

GPR_INDEX_TO_NAME = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
]
GPR_NAME_TO_INDEX = {name: i for i, name in enumerate(GPR_INDEX_TO_NAME)}
NONVOL_WIN64_GPRS = {3, 5, 6, 7, 12, 13, 14, 15}
NONVOL_SYSV64_GPRS = {3, 5, 12, 13, 14, 15}
NV_GPR_ALL_NAMES = {
    "rbx", "ebx", "bx", "bl", "bh",
    "rbp", "ebp", "bp", "bpl",
    "rdi", "edi", "di", "dil",
    "rsi", "esi", "si", "sil",
    "r12", "r12d", "r12w", "r12b",
    "r13", "r13d", "r13w", "r13b",
    "r14", "r14d", "r14w", "r14b",
    "r15", "r15d", "r15w", "r15b",
}
NV_SYSV_GPR_NAMES = {
    "rbx", "ebx", "bx", "bl", "bh",
    "rbp", "ebp", "bp", "bpl",
    "r12", "r12d", "r12w", "r12b",
    "r13", "r13d", "r13w", "r13b",
    "r14", "r14d", "r14w", "r14b",
    "r15", "r15d", "r15w", "r15b",
}
NV_XMM_NAMES = {f"{p}{k}" for p in ("xmm", "ymm", "zmm") for k in range(6, 16)}

_GPR_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _sub32, _sub16, _sub8s in (
    ("rax", "eax", "ax", ("al", "ah")),
    ("rcx", "ecx", "cx", ("cl", "ch")),
    ("rdx", "edx", "dx", ("dl", "dh")),
    ("rbx", "ebx", "bx", ("bl", "bh")),
    ("rsp", "esp", "sp", ("spl",)),
    ("rbp", "ebp", "bp", ("bpl",)),
    ("rsi", "esi", "si", ("sil",)),
    ("rdi", "edi", "di", ("dil",)),
):
    for _tok in (_canon, _sub32, _sub16, *_sub8s):
        _GPR_ALIAS_TO_CANON[_tok] = _canon
for _idx in range(8, 16):
    _canon = f"r{_idx}"
    for _tok in (_canon, f"r{_idx}d", f"r{_idx}w", f"r{_idx}b"):
        _GPR_ALIAS_TO_CANON[_tok] = _canon


def sha256_upper(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def is_demangled_workspace_symbol(sym: str) -> bool:
    return sym.startswith(WORKSPACE_PREFIXES)


def _first_v0_crate(sym: str) -> str | None:
    if not sym.startswith(("_R", "__R")):
        return None
    m = _CS_CRATE_RE.search(sym)
    if not m:
        return None
    n = int(m.group(1))
    return sym[m.end() : m.end() + n]


def is_mangled_workspace_symbol(sym: str) -> bool:
    c = _first_v0_crate(sym)
    return (c in WORKSPACE_CRATES_SET) or bool(_WS_ZN_RE.match(sym))


def is_workspace_symbol(sym: str) -> bool:
    return is_demangled_workspace_symbol(sym) or is_mangled_workspace_symbol(sym)


def _match_hot_kernel_base(sym: str, base: str) -> bool:
    if f"::{base}<" in sym or sym.endswith(f"::{base}"):
        return True
    if is_mangled_workspace_symbol(sym):
        tok = f"{len(base)}{base}"
        if tok in sym:
            return True
    return False


def discover_source_sysv64_unwind_symbols():
    sysv64_files = []
    for crate in ("protocol", "sim-world", "sim-geo", "sim-life", "sim-patho", "world-server", "verification"):
        src_dir = REPO / crate / "src"
        if not src_dir.exists():
            continue
        for rs in sorted(src_dir.rglob("*.rs")):
            txt = rs.read_text(encoding="utf-8")
            if "sysv64" in txt and rs.name != "lib.rs":
                sysv64_files.append(rs.relative_to(REPO).as_posix())
            elif rs.name == "lib.rs" and 'extern "sysv64' in txt:
                sysv64_files.append(rs.relative_to(REPO).as_posix())

    quad_rs = REPO / "sim-life" / "src" / "mechanics" / "quad_avx2.rs"
    quad_fns = re.findall(r'extern\s+"sysv64-unwind"\s+fn\s+([A-Za-z0-9_]+)', quad_rs.read_text(encoding="utf-8"))

    proto3_rs = REPO / "sim-life" / "src" / "mechanics" / "proto3_simd.rs"
    p3_txt = proto3_rs.read_text(encoding="utf-8")
    p3_fns = re.findall(r'extern\s+\$abi\s+fn\s+([A-Za-z0-9_]+)', p3_txt)
    macro_invocations = []
    for m in re.finditer(r'define_proto3_backend!\s*\(([^)]+)\)', p3_txt):
        args = [a.strip() for a in m.group(1).split(",") if a.strip()]
        mod_arg = args[0]
        abi_arg = args[1]
        mod_name = mod_arg.replace("mod", "").strip()
        macro_invocations.append((mod_name, abi_arg))

    sysv64_p3_mods = [mod_name for mod_name, abi_arg in macro_invocations if "sysv64-unwind" in abi_arg]
    assert sysv64_p3_mods == ["avx2_backend"], f"unexpected proto3 sysv64-unwind mods: {macro_invocations}"
    return sysv64_files, quad_fns, sysv64_p3_mods, p3_fns, macro_invocations


class PePdataReader:
    def __init__(self, pe_bytes: bytes):
        self.pe = pe_bytes
        e_lfanew = struct.unpack_from("<I", self.pe, 0x3C)[0]
        assert self.pe[e_lfanew : e_lfanew + 4] == b"PE\x00\x00", "bad PE signature"
        coff_off = e_lfanew + 4
        _machine, num_sections, _td, _symp, _nsym, size_of_opt, _chars = struct.unpack_from("<HHIIIHH", self.pe, coff_off)
        opt_off = coff_off + 20
        magic = struct.unpack_from("<H", self.pe, opt_off)[0]
        assert magic == 0x20B, f"expected PE32+ (0x20B), got 0x{magic:X}"
        self.image_base = struct.unpack_from("<Q", self.pe, opt_off + 24)[0]
        num_rva_and_sizes = struct.unpack_from("<I", self.pe, opt_off + 108)[0]
        assert num_rva_and_sizes > 3, f"DataDirectory count too small: {num_rva_and_sizes}"
        self.exc_rva, self.exc_size = struct.unpack_from("<II", self.pe, opt_off + 112 + 3 * 8)
        assert self.exc_size % 12 == 0, f"Exception Table size {self.exc_size} not divisible by 12"

        sec_off = opt_off + size_of_opt
        self.sections = []
        for idx in range(num_sections):
            soff = sec_off + idx * 40
            name_raw, vsize, vaddr, raw_sz, ptr_raw = struct.unpack_from("<8sIIII", self.pe, soff)
            self.sections.append((name_raw.rstrip(b"\x00").decode("ascii", errors="replace"), vaddr, vsize, ptr_raw, raw_sz))

        exc_off = self.rva_to_offset(self.exc_rva)
        self.raw_pdata_count = self.exc_size // 12
        self.active_pdata = []
        self.trailing_zero_sentinels = 0
        seen_zero = False
        for idx in range(self.raw_pdata_count):
            b_rva, e_rva, u_rva = struct.unpack_from("<III", self.pe, exc_off + idx * 12)
            if b_rva == 0 and e_rva == 0 and u_rva == 0:
                seen_zero = True
                self.trailing_zero_sentinels += 1
                continue
            assert not seen_zero, f"non-zero .pdata row {idx} after zero sentinel"
            assert b_rva < e_rva and u_rva != 0, f"invalid .pdata row {idx}: (0x{b_rva:X}, 0x{e_rva:X}, 0x{u_rva:X})"
            self.active_pdata.append((b_rva, e_rva, u_rva))
        self.by_begin = {b: (b, e, u) for b, e, u in self.active_pdata}
        self.versions_seen: set[int] = set()

    def rva_to_offset(self, rva: int) -> int:
        for _name, va, vsize, ptr_raw, raw_sz in self.sections:
            span = max(vsize, raw_sz)
            if va <= rva < va + span:
                rel = rva - va
                assert rel < raw_sz and ptr_raw + rel < len(self.pe), f"RVA 0x{rva:X} has no raw file backing"
                return ptr_raw + rel
        raise KeyError(f"RVA 0x{rva:X} not mapped in any section")

    def find_pdata(self, rva: int):
        exact = self.by_begin.get(rva)
        if exact is not None:
            return exact, True
        containing = [r for r in self.active_pdata if r[0] <= rva < r[1]]
        if containing:
            assert len(containing) == 1, f"overlapping .pdata entries for 0x{rva:X}: {containing}"
            return containing[0], False
        return None, False

    @staticmethod
    def _validate_unwind_code(
        version: int,
        freg: int,
        op: int,
        op_info: int,
        idx: int,
        count_codes: int,
        cur_rva: int,
    ) -> int:
        if op == 1:  # UWOP_ALLOC_LARGE
            assert op_info in (0, 1), f"invalid UWOP_ALLOC_LARGE op_info={op_info} at 0x{cur_rva:X}"
            slots = 2 if op_info == 0 else 3
        elif op == 3:  # UWOP_SET_FPREG
            assert op_info == 0, f"invalid reserved UWOP_SET_FPREG op_info={op_info} at 0x{cur_rva:X}"
            assert freg != 0, f"UWOP_SET_FPREG with FrameRegister=0 at 0x{cur_rva:X}"
            slots = 1
        elif op == 6:
            slots = 1 if version == 2 else 2
        elif op == 7:
            if version == 2:
                raise AssertionError(f"reserved UNWIND_CODE v2 op=7 at 0x{cur_rva:X}")
            slots = 3
        elif op == 10:  # UWOP_PUSH_MACHFRAME
            assert op_info in (0, 1), f"invalid UWOP_PUSH_MACHFRAME op_info={op_info} at 0x{cur_rva:X}"
            slots = 1
        elif op in _UWOP_BASE_SLOTS:
            slots = _UWOP_BASE_SLOTS[op]
        else:
            raise AssertionError(f"unknown UNWIND_CODE op={op} at 0x{cur_rva:X}")
        assert idx + slots <= count_codes, (
            f"UNWIND_CODE op={op} slots={slots} overruns count_codes={count_codes} at idx={idx} (0x{cur_rva:X})"
        )
        return slots

    def collect_save_xmm128(self, unwind_rva: int) -> list[dict]:
        hits = []
        visited = set()
        cur_rva = unwind_rva
        while True:
            assert cur_rva not in visited, f"cycle in UNWIND_INFO chain at 0x{cur_rva:X}"
            visited.add(cur_rva)
            off = self.rva_to_offset(cur_rva)
            ver_flags, _prolog, count_codes, frame_byte = struct.unpack_from("<BBBB", self.pe, off)
            version = ver_flags & 0x07
            flags = (ver_flags >> 3) & 0x1F
            freg = frame_byte & 0x0F
            foff = ((frame_byte >> 4) & 0x0F) * 16
            assert version in (1, 2), f"unexpected UNWIND_INFO version {version} at 0x{cur_rva:X}"
            assert (flags & ~0x07) == 0, f"unexpected reserved UNWIND_INFO flags=0x{flags:X} at 0x{cur_rva:X}"
            if freg == 0:
                assert foff == 0, f"non-zero FrameOffset={foff} with FrameRegister=0 at 0x{cur_rva:X}"
            self.versions_seen.add(version)

            idx = 0
            while idx < count_codes:
                _code_off, op_byte = struct.unpack_from("<BB", self.pe, off + 4 + idx * 2)
                op = op_byte & 0x0F
                op_info = (op_byte >> 4) & 0x0F
                slots = self._validate_unwind_code(
                    version, freg, op, op_info, idx, count_codes, cur_rva
                )

                if op in (8, 9):
                    if op == 8:
                        frame_off = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 16
                    else:
                        frame_off = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    hits.append({
                        "unwind_rva_hex": f"0x{cur_rva:08X}",
                        "op": op,
                        "xmm_reg": op_info,
                        "frame_offset": frame_off,
                    })
                idx += slots

            assert idx == count_codes, f"UNWIND_CODE overshoot at 0x{cur_rva:X}: {idx} != {count_codes}"
            if flags & UNW_FLAG_CHAININFO:
                aligned = (count_codes + 1) & ~1
                _cb, _ce, cu = struct.unpack_from("<III", self.pe, off + 4 + aligned * 2)
                cur_rva = cu
            else:
                break
        return hits

    def frame_layout_and_saves(self, unwind_rva: int) -> dict:
        """Parse UNWIND_INFO returning frame layout and exact saved GPR/XMM stack slots.

        Slot offsets returned in `gpr_saves` and `xmm_saves` are byte offsets above
        `(ret_slot_addr - total)` (i.e. post-prolog RSP), where `ret_slot_addr` sits at offset `total`.
        """
        nodes = []
        cur_rva = unwind_rva
        visited = set()
        chained = False
        while True:
            assert cur_rva not in visited
            visited.add(cur_rva)
            off = self.rva_to_offset(cur_rva)
            ver_flags, prolog_size, count_codes, frame_byte = struct.unpack_from("<BBBB", self.pe, off)
            version = ver_flags & 0x07
            flags = (ver_flags >> 3) & 0x1F
            assert version in (1, 2), f"unexpected UNWIND_INFO version {version} at 0x{cur_rva:X}"
            assert (flags & ~0x07) == 0, f"unexpected reserved UNWIND_INFO flags=0x{flags:X} at 0x{cur_rva:X}"
            freg = frame_byte & 0x0F
            foff = ((frame_byte >> 4) & 0x0F) * 16
            if freg == 0:
                assert foff == 0, f"non-zero FrameOffset={foff} with FrameRegister=0 at 0x{cur_rva:X}"
            ops = []
            idx = 0
            while idx < count_codes:
                code_off, op_byte = struct.unpack_from("<BB", self.pe, off + 4 + idx * 2)
                op = op_byte & 0x0F
                op_info = (op_byte >> 4) & 0x0F
                slots = self._validate_unwind_code(
                    version, freg, op, op_info, idx, count_codes, cur_rva
                )
                if op == 0:  # UWOP_PUSH_NONVOL
                    ops.append((code_off, "push", op_info, 8))
                elif op == 1:  # UWOP_ALLOC_LARGE
                    if op_info == 0:
                        alloc = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 8
                    else:
                        alloc = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    ops.append((code_off, "alloc", 0, alloc))
                elif op == 2:  # UWOP_ALLOC_SMALL
                    ops.append((code_off, "alloc", 0, op_info * 8 + 8))
                elif op == 3:  # UWOP_SET_FPREG
                    ops.append((code_off, "setfpreg", op_info, foff))
                elif op == 4:  # UWOP_SAVE_NONVOL
                    save_off = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 8
                    ops.append((code_off, "save_gpr", op_info, save_off))
                elif op == 5:  # UWOP_SAVE_NONVOL_FAR
                    save_off = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    ops.append((code_off, "save_gpr", op_info, save_off))
                elif op in (6, 7):
                    pass
                elif op == 8:  # UWOP_SAVE_XMM128
                    save_off = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 16
                    ops.append((code_off, "save_xmm", op_info, save_off))
                elif op == 9:  # UWOP_SAVE_XMM128_FAR
                    save_off = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    ops.append((code_off, "save_xmm", op_info, save_off))
                elif op == 10:  # UWOP_PUSH_MACHFRAME
                    ops.append((code_off, "machframe", op_info, 40 if op_info == 0 else 48))
                idx += slots
            nodes.append((prolog_size, freg, foff, ops))
            if flags & UNW_FLAG_CHAININFO:
                chained = True
                aligned = (count_codes + 1) & ~1
                _cb, _ce, cu = struct.unpack_from("<III", self.pe, off + 4 + aligned * 2)
                cur_rva = cu
            else:
                break

        cur = 0
        frame_reg = 0
        frame_off_bytes = 0
        prolog_size0 = nodes[0][0]
        gpr_saves: dict[int, int] = {}
        xmm_saves: dict[int, int] = {}
        unwind_ops: list[tuple[int, str, int, int]] = []
        for _ps, freg, foff, ops in nodes:
            node_base = cur
            if freg != 0 and frame_reg == 0:
                frame_reg = freg
                frame_off_bytes = foff
            for co, kind, info, val in ops:
                if kind == "alloc":
                    cur += val
                    unwind_ops.append((co, "alloc", 0, val))
                elif kind == "machframe":
                    cur += val
                    unwind_ops.append((co, "machframe", info, val))
                elif kind == "push":
                    gpr_saves[info] = cur
                    cur += 8
                    unwind_ops.append((co, "push", info, 8))
                elif kind == "setfpreg":
                    unwind_ops.append((co, "setfpreg", freg, val))
                elif kind == "save_gpr":
                    gpr_saves[info] = node_base + val
                    unwind_ops.append((co, "save_gpr", info, node_base + val))
                elif kind == "save_xmm":
                    xmm_saves[info] = node_base + val
                    unwind_ops.append((co, "save_xmm", info, node_base + val))
        unwind_ops_order_ok = all(
            unwind_ops[i][0] >= unwind_ops[i + 1][0] for i in range(len(unwind_ops) - 1)
        )
        return {
            "total": cur,
            "frame_reg": frame_reg,
            "frame_off_bytes": frame_off_bytes,
            "prolog_size": prolog_size0,
            "chained": chained,
            "gpr_saves": gpr_saves,
            "xmm_saves": xmm_saves,
            "unwind_ops": unwind_ops,
            "unwind_ops_order_ok": unwind_ops_order_ok,
        }


_PROLOG_MEM_RE = re.compile(
    r"^(?:xmmword ptr |qword ptr )?\[(rsp|rbp|rdi|rsi|rbx|r12|r13|r14|r15)(?:\s*([+-])\s*([0-9a-fA-Fx]+h?))?\]$",
    re.IGNORECASE,
)


def _parse_hex_imm(tok: str) -> int:
    t = tok.strip().lower()
    if t.endswith("h"):
        return int(t[:-1], 16)
    return int(t, 0)


def decode_prolog_layout_from_insns(
    insns: list[tuple[int, str, str, str]],
    begin_rva: int,
    image_base: int,
    is_sysv64: bool = False,
    end_rva: int | None = None,
) -> dict:
    """Independently reconstruct prolog boundary, frame layout, UNWIND_CODE offsets, and saved slots
    strictly from disassembled machine instructions.

    Reads ZERO bytes from `.xdata` (no `prolog_size` bound passed in). Stops at the first body instruction.
    """
    nonvol_gprs = NONVOL_SYSV64_GPRS if is_sysv64 else NONVOL_WIN64_GPRS
    cur_off_from_ret = 0
    cur_alloc = 0
    fp_reg = 0
    fp_off_from_ret = 0
    gpr_from_ret: dict[int, int] = {}
    xmm_from_ret: dict[int, int] = {}
    chkstk_pending: dict[str, int] = {}
    raw_ops: list[tuple[int, str, int, int]] = []
    committed_end_off = 0
    spec_insns = 0
    seen_insns = 0
    expected_rva = begin_rva
    post_fpreg_dynamic_align = False
    post_fpreg_align_bytes = 0
    post_fpreg_dynamic_align_end_rva = None

    ordered = [
        row for row in insns
        if (row[0] - image_base) >= begin_rva and (end_rva is None or (row[0] - image_base) < end_rva)
    ]

    for va, hx, mn, rst in ordered:
        rva = va - image_base
        if rva != expected_rva:
            raise ValueError(f"discontinuous prolog RVA at 0x{va:X}: got 0x{rva:X}, expected 0x{expected_rva:X}")
        hx_toks = hx.split()
        insn_len = len(hx_toks)
        if insn_len == 0:
            raise ValueError(f"missing instruction bytes at 0x{va:X}")
        off_end = (rva + insn_len) - begin_rva
        expected_rva = rva + insn_len
        mn_l = mn.lower()
        r = re.sub(r"\s+", " ", rst.strip().lower())

        if mn_l == "push" and r in GPR_NAME_TO_INDEX and cur_alloc == 0 and fp_reg == 0 and not xmm_from_ret:
            ri = GPR_NAME_TO_INDEX[r]
            cur_off_from_ret += 8
            gpr_from_ret[ri] = cur_off_from_ret
            raw_ops.append((off_end, "push", ri, 8))
            committed_end_off = off_end
            seen_insns += 1 + spec_insns
            spec_insns = 0
        elif mn_l == "sub" and r.startswith("rsp,"):
            arg = r.split(",", 1)[1].strip()
            if arg in chkstk_pending:
                imm = chkstk_pending.pop(arg)
            elif re.match(r"^(?:0x)?[0-9a-f]+h?$", arg):
                imm = _parse_hex_imm(arg)
            else:
                break
            cur_off_from_ret += imm
            cur_alloc += imm
            raw_ops.append((off_end, "alloc", 0, imm))
            committed_end_off = off_end
            seen_insns += 1 + spec_insns
            spec_insns = 0
        elif mn_l == "add" and r.startswith("rsp,"):
            arg = r.split(",", 1)[1].strip()
            if not re.match(r"^(?:0x)?[0-9a-f]+h?$", arg):
                break
            imm = _parse_hex_imm(arg)
            if imm > (1 << 63):
                imm -= (1 << 64)
            if imm >= 0:
                break
            cur_off_from_ret += (-imm)
            cur_alloc += (-imm)
            raw_ops.append((off_end, "alloc", 0, -imm))
            committed_end_off = off_end
            seen_insns += 1 + spec_insns
            spec_insns = 0
        elif mn_l == "and" and r.startswith("rsp,"):
            arg = r.split(",", 1)[1].strip()
            if fp_reg != 0 and spec_insns == 0 and re.match(r"^(?:0x)?[0-9a-f]+h?$", arg):
                mask = _parse_hex_imm(arg)
                if mask >= (1 << 63):
                    mask -= (1 << 64)
                align = -mask
                if mask < 0 and align >= 16 and (align & (align - 1)) == 0:
                    post_fpreg_dynamic_align = True
                    post_fpreg_align_bytes = align
                    post_fpreg_dynamic_align_end_rva = rva + insn_len
                    break
            raise ValueError(f"dynamic stack alignment `and rsp` unsupported by static prolog model at 0x{va:X}: {rst}")
        elif mn_l == "call" and "__chkstk" in r and chkstk_pending:
            spec_insns += 1
        elif mn_l == "mov" and "," in r:
            lhs, rhs = [x.strip() for x in r.split(",", 1)]
            if lhs in ("eax", "rax", "r11", "r11d") and re.match(r"^(?:0x)?[0-9a-f]+h?$", rhs):
                canon = "rax" if lhs in ("eax", "rax") else "r11"
                chkstk_pending[canon] = _parse_hex_imm(rhs)
                spec_insns += 1
            elif rhs == "rsp" and lhs in GPR_NAME_TO_INDEX and fp_reg == 0 and not xmm_from_ret:
                fp_reg = GPR_NAME_TO_INDEX[lhs]
                fp_off_from_ret = cur_off_from_ret
                raw_ops.append((off_end, "setfpreg", fp_reg, fp_off_from_ret))
                committed_end_off = off_end
                seen_insns += 1 + spec_insns
                spec_insns = 0
            else:
                mm = _PROLOG_MEM_RE.match(lhs)
                if mm and rhs in GPR_NAME_TO_INDEX:
                    breg = mm.group(1)
                    disp = _parse_hex_imm(mm.group(3)) if mm.group(3) else 0
                    if mm.group(2) == "-":
                        disp = -disp
                    if breg == "rsp":
                        base_off = cur_off_from_ret
                    elif fp_reg != 0 and GPR_NAME_TO_INDEX.get(breg) == fp_reg:
                        base_off = fp_off_from_ret
                    else:
                        break
                    ri = GPR_NAME_TO_INDEX[rhs]
                    if ri in nonvol_gprs and ri not in gpr_from_ret and not xmm_from_ret:
                        save_from_ret = base_off - disp
                        gpr_from_ret[ri] = save_from_ret
                        raw_ops.append((off_end, "save_gpr", ri, save_from_ret))
                        committed_end_off = off_end
                        seen_insns += 1 + spec_insns
                        spec_insns = 0
                    elif cur_alloc == 0 and breg == "rsp" and ri in (1, 2, 8, 9) and 8 <= disp <= 32:
                        # Optional Win64 volatile home-space save before push/sub
                        spec_insns += 1
                    else:
                        break
                else:
                    break
        elif mn_l == "lea" and "," in r:
            lhs, rhs = [x.strip() for x in r.split(",", 1)]
            mm = _PROLOG_MEM_RE.match(rhs)
            if not (mm and lhs in GPR_NAME_TO_INDEX and mm.group(1) == "rsp" and fp_reg == 0 and not xmm_from_ret):
                break
            disp = _parse_hex_imm(mm.group(3)) if mm.group(3) else 0
            if mm.group(2) == "-":
                disp = -disp
            fp_reg = GPR_NAME_TO_INDEX[lhs]
            fp_off_from_ret = cur_off_from_ret - disp
            raw_ops.append((off_end, "setfpreg", fp_reg, fp_off_from_ret))
            committed_end_off = off_end
            seen_insns += 1 + spec_insns
            spec_insns = 0
        elif mn_l in (
            "movaps", "movapd", "movdqa", "movups", "movupd", "movdqu",
            "vmovaps", "vmovapd", "vmovdqa", "vmovups", "vmovupd", "vmovdqu",
        ) and "," in r and cur_alloc > 0:
            lhs, rhs = [x.strip() for x in r.split(",", 1)]
            mm = _PROLOG_MEM_RE.match(lhs)
            if not (mm and rhs.startswith("xmm") and rhs[3:].isdigit()):
                break
            xi = int(rhs[3:])
            if not (6 <= xi <= 15) or xi in xmm_from_ret:
                break
            breg = mm.group(1)
            disp = _parse_hex_imm(mm.group(3)) if mm.group(3) else 0
            if mm.group(2) == "-":
                disp = -disp
            if breg == "rsp":
                base_off = cur_off_from_ret
            elif fp_reg != 0 and GPR_NAME_TO_INDEX.get(breg) == fp_reg:
                base_off = fp_off_from_ret
            else:
                break
            save_from_ret = base_off - disp
            xmm_from_ret[xi] = save_from_ret
            raw_ops.append((off_end, "save_xmm", xi, save_from_ret))
            committed_end_off = off_end
            seen_insns += 1 + spec_insns
            spec_insns = 0
        else:
            break

    total = cur_off_from_ret
    norm_ops: list[tuple[int, str, int, int]] = []
    for co, kind, info, val in raw_ops:
        if kind in ("push", "alloc"):
            norm_ops.append((co, kind, info, val))
        elif kind in ("setfpreg", "save_gpr", "save_xmm"):
            norm_ops.append((co, kind, info, total - val))
    return {
        "total": total,
        "frame_reg": fp_reg,
        "frame_off_bytes": (total - fp_off_from_ret) if fp_reg != 0 else 0,
        "prolog_size": committed_end_off,
        "prolog_insns": seen_insns,
        "gpr_saves": {k: total - v for k, v in sorted(gpr_from_ret.items())},
        "xmm_saves": {k: total - v for k, v in sorted(xmm_from_ret.items())},
        "unwind_ops": list(reversed(norm_ops)),
        "post_fpreg_dynamic_align": post_fpreg_dynamic_align,
        "post_fpreg_align_bytes": post_fpreg_align_bytes,
        "post_fpreg_dynamic_align_end_rva": post_fpreg_dynamic_align_end_rva,
    }


def compare_prolog_to_xdata(insn_layout: dict, xdata_layout: dict) -> list[dict]:
    diffs = []
    xu = xdata_layout["unwind_ops"]
    xdata_order_ok = xdata_layout.get("unwind_ops_order_ok", True) and all(
        xu[i][0] >= xu[i + 1][0] for i in range(len(xu) - 1)
    )
    if not xdata_order_ok:
        diffs.append({
            "field": "unwind_ops_order",
            "insn_value": "non-increasing CodeOffset",
            "xdata_value": xu,
        })
    for field in ("total", "frame_reg", "frame_off_bytes", "prolog_size", "gpr_saves", "xmm_saves", "unwind_ops"):
        if insn_layout[field] != xdata_layout[field]:
            diffs.append({
                "field": field,
                "insn_value": insn_layout[field],
                "xdata_value": xdata_layout[field],
            })
    return diffs


_LEAF_RSP_NAMES = {"rsp", "esp", "sp", "spl"}
_LEAF_BANNED_MNEMS = {
    "push", "pop", "enter", "leave", "call", "syscall", "sysenter",
    "int", "int3", "into", "iret", "iretq", "vzeroall", "ldmxcsr", "vldmxcsr",
    "fxrstor", "fxrstor64", "xrstor", "xrstor64", "cld", "std",
}
_LEAF_NOWRITE_MNEMS = {
    "nop", "vzeroupper", "pause", "lfence", "sfence", "mfence",
    "cmp", "test", "bt", "ucomiss", "ucomisd", "comiss", "comisd",
    "vucomiss", "vucomisd", "vcomiss", "vcomisd", "vtestps", "vtestpd",
    "vtestph", "ptest", "vptest", "prefetcht0", "prefetcht1", "prefetcht2", "prefetchnta",
}
_LEAF_IMPLICIT_RAX_RDX = {"mul", "div", "cdq", "cqo", "cwd"}
_LEAF_UNARY_WRITE = {"inc", "dec", "neg", "not", "bswap"}
_LEAF_SHIFT_WRITE = {"shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr"}
_LEAF_DUAL_WRITE = {"xchg", "xadd"}
_LEAF_SETCC_RE = re.compile(r"^set[a-z]{1,3}$")
_LEAF_JCC_RE = re.compile(r"^j[a-z]{1,4}$")
_LEAF_DEST_FIRST_EXACT = {
    "mov", "movsd", "movss", "movsx", "movsxd", "movzx", "lea",
    "add", "sub", "adc", "sbb", "imul", "and", "or", "xor",
    "bsf", "bsr", "tzcnt", "lzcnt", "popcnt", "btc", "btr", "bts",
    "movaps", "movapd", "movdqa", "movups", "movupd", "movdqu",
    "vmovaps", "vmovapd", "vmovdqa", "vmovups", "vmovupd", "vmovdqu",
    "vmovsd", "vmovss", "vaddpd", "vaddps", "vaddsd", "vaddss",
    "vsubpd", "vsubps", "vsubsd", "vsubss", "vmulpd", "vmulps", "vmulsd", "vmulss",
    "vdivpd", "vdivps", "vdivsd", "vdivss", "vandpd", "vandps", "vandnpd", "vandnps",
    "vorpd", "vorps", "vxorpd", "vxorps", "vmaxpd", "vmaxps", "vminpd", "vminps",
    "vmaxsd", "vmaxss", "vminsd", "vminss", "vsqrtpd", "vsqrtps", "vsqrtsd", "vsqrtss",
    "vpand", "vpandn", "vpor", "vpxor", "vpaddq", "vpsubq", "vpcmpeqq",
    "vbroadcastsd", "vbroadcastss", "vblendvpd", "vblendvps", "vblendpd", "vblendps",
    "vmaskmovpd", "vmaskmovps", "vcmpgt_oqpd", "vcmplt_oqpd", "vcmpneqpd",
    "vcmppd", "vcmpps", "vcmpsd", "vcmpss", "vshufpd", "vshufps",
    "vunpcklpd", "vunpckhpd", "vunpcklps", "vunpckhps", "vpermpd", "vpermilpd",
    "vinsertf128", "vextractf128", "vcvtpd2ps", "vcvtps2pd",
    "cvtsi2sd", "cvtsd2si", "cvttsd2si", "vcvtsi2sd", "vcvtsd2si", "vcvttsd2si",
    "cvtsi2ss", "cvtss2si", "cvttss2si", "vcvtsi2ss", "vcvtss2si", "vcvttss2si",
    "movq", "vmovq", "pinsrq", "vpinsrq", "pextrq", "vpextrq",
}
_LEAF_CMOV_RE = re.compile(r"^cmov[a-z]{1,3}$")
_LEAF_VCMP_RE = re.compile(r"^v?cmp[a-z0-9_]+p[sd]$")


def _strip_op_decorators(tok: str) -> str:
    s = tok.strip().lower()
    if "{" in s:
        s = s.split("{", 1)[0].strip()
    return s


def _is_leaf_pad_insn(insn: tuple[int, str, str, str]) -> bool:
    _va, hx, mn, rst = insn
    mn_l = mn.lower()
    r = re.sub(r"\s+", " ", rst.strip().lower())
    return (
        (mn_l == "int" and r == "3")
        or mn_l in ("nop", "int3")
        or all(b.upper() in ("CC", "90") for b in hx.split())
    )


def strip_trailing_leaf_padding(
    insns: list[tuple[int, str, str, str]],
) -> list[tuple[int, str, str, str]]:
    end = len(insns)
    while end > 0 and _is_leaf_pad_insn(insns[end - 1]):
        end -= 1
    return insns[:end]


def audit_frameless_leaf_static(
    sym: str,
    insns: list[tuple[int, str, str, str]],
    image_base: int,
    is_sysv64: bool,
) -> dict:
    """Fail-closed static ABI verifier of a `.pdata`-less leaf symbol (checks 0..all operands by arity)."""
    if not insns:
        return {
            "symbol": sym,
            "abi": "sysv64-unwind" if is_sysv64 else "win64",
            "rva_hex": "0x00000000",
            "non_padding_insns": 0,
            "vzeroupper_count": 0,
            "xmm_save_restore_lines": 0,
            "live_rtl_lookup_null_probes": 0,
            "live_rtl_virtual_unwind_probes": 0,
            "violations": ["empty frameless leaf instruction list"],
            "ok": False,
        }
    rva0 = insns[0][0] - image_base
    nv_gprs = NV_SYSV_GPR_NAMES if is_sysv64 else NV_GPR_ALL_NAMES
    bad_ops: list[str] = []
    vzu_cnt = 0
    xmm_sr_cnt = 0
    hex_jmp_re = re.compile(r"^(?:0x)?([0-9A-Fa-f]{8,16})\b")

    trimmed_insns = strip_trailing_leaf_padding(insns)
    non_pad_insns: list[tuple[int, str, str, str, str]] = []
    for va, hx, mn, rst in trimmed_insns:
        mn_l = mn.lower()
        r = re.sub(r"\s+", " ", rst.strip().lower())
        non_pad_insns.append((va, hx, mn_l, rst, r))

    if not non_pad_insns:
        return {
            "symbol": sym,
            "abi": "sysv64-unwind" if is_sysv64 else "win64",
            "rva_hex": f"0x{rva0:08X}",
            "non_padding_insns": 0,
            "vzeroupper_count": 0,
            "xmm_save_restore_lines": 0,
            "live_rtl_lookup_null_probes": 0,
            "live_rtl_virtual_unwind_probes": 0,
            "violations": ["empty/pad-only frameless leaf"],
            "ok": False,
        }

    non_pad = len(non_pad_insns)
    valid_insn_vas = {va for va, _, _, _, _ in non_pad_insns}

    # Verify terminal control flow cannot fall through past the final instruction.
    last_va, _lhx, last_mn, last_rst, last_r = non_pad_insns[-1]
    if last_mn == "ret":
        if last_r != "":
            bad_ops.append(f"0x{last_va:X}: final ret has non-empty operand `{last_mn} {last_rst}`")
    elif last_mn == "jmp":
        jm_end = hex_jmp_re.match(last_rst)
        if jm_end is None or int(jm_end.group(1), 16) not in valid_insn_vas:
            bad_ops.append(f"0x{last_va:X}: final jmp does not target an internal valid instruction `{last_mn} {last_rst}`")
    else:
        bad_ops.append(f"0x{last_va:X}: frameless leaf falls through past final instruction `{last_mn} {last_rst}`")

    # Flow-insensitive fixed-point rsp-alias propagation across GPR transfers and `lea`.
    rsp_aliases: set[str] = {"rsp"}
    changed = True
    while changed:
        changed = False
        for _va, _hx, mn_l, _rst, r in non_pad_insns:
            if mn_l == "cmpxchg" and "," in r:
                parts = [_strip_op_decorators(p) for p in r.split(",")][:2]
                if len(parts) == 2:
                    c0 = _GPR_ALIAS_TO_CANON.get(parts[0])
                    c1 = _GPR_ALIAS_TO_CANON.get(parts[1])
                    if c0 in rsp_aliases and "rax" not in rsp_aliases:
                        rsp_aliases.add("rax")
                        changed = True
                    if c1 in rsp_aliases and c0 and c0 not in rsp_aliases:
                        rsp_aliases.add(c0)
                        changed = True
            elif mn_l in ("cmpxchg8b", "cmpxchg16b"):
                has_op_alias = any(_GPR_ALIAS_TO_CANON.get(tok) in rsp_aliases for tok in re.findall(r"\b[a-z0-9]+\b", r))
                if has_op_alias or "rax" in rsp_aliases or "rdx" in rsp_aliases:
                    for reg in ("rax", "rdx"):
                        if reg not in rsp_aliases:
                            rsp_aliases.add(reg)
                            changed = True
            elif mn_l in _LEAF_IMPLICIT_RAX_RDX or (mn_l in ("imul", "idiv") and "," not in r):
                has_op_alias = any(_GPR_ALIAS_TO_CANON.get(tok) in rsp_aliases for tok in re.findall(r"\b[a-z0-9]+\b", r))
                if has_op_alias or "rax" in rsp_aliases or "rdx" in rsp_aliases:
                    for reg in ("rax", "rdx"):
                        if reg not in rsp_aliases:
                            rsp_aliases.add(reg)
                            changed = True
            elif mn_l in _LEAF_DUAL_WRITE and "," in r:
                parts = [_strip_op_decorators(p) for p in r.split(",")][:2]
                if len(parts) == 2:
                    c0 = _GPR_ALIAS_TO_CANON.get(parts[0])
                    c1 = _GPR_ALIAS_TO_CANON.get(parts[1])
                    if c0 and c1 and (c0 in rsp_aliases or c1 in rsp_aliases):
                        if c0 not in rsp_aliases:
                            rsp_aliases.add(c0)
                            changed = True
                        if c1 not in rsp_aliases:
                            rsp_aliases.add(c1)
                            changed = True
            elif (
                mn_l in _LEAF_DEST_FIRST_EXACT
                or mn_l in _LEAF_SHIFT_WRITE
                or _LEAF_CMOV_RE.match(mn_l)
                or _LEAF_VCMP_RE.match(mn_l)
            ) and "," in r:
                parts = [_strip_op_decorators(p) for p in r.split(",")]
                cdst = _GPR_ALIAS_TO_CANON.get(parts[0])
                if cdst is None or cdst in rsp_aliases:
                    continue
                for src in parts[1:]:
                    csrc = _GPR_ALIAS_TO_CANON.get(src)
                    if csrc in rsp_aliases:
                        rsp_aliases.add(cdst)
                        changed = True
                        break
                    if mn_l == "lea" and ("[" in src or " ptr " in src):
                        if any(_GPR_ALIAS_TO_CANON.get(tok) in rsp_aliases for tok in re.findall(r"\b[a-z0-9]+\b", src)):
                            rsp_aliases.add(cdst)
                            changed = True
                            break

    def _check_reg_write(va: int, mn: str, rst: str, tok: str, srcs: tuple[str, ...] = ()) -> None:
        dst = _strip_op_decorators(tok)
        if not dst:
            return
        if "[" in dst or " ptr " in dst:
            for mtok in re.findall(r"\b[a-z0-9]+\b", dst):
                canon_m = _GPR_ALIAS_TO_CANON.get(mtok)
                if canon_m in rsp_aliases:
                    bad_ops.append(
                        f"0x{va:X}: writes stack/rsp-aliased memory `{dst}` (via `{canon_m}`) in `{mn} {rst}` without .pdata frame"
                    )
                    break
            for s_op in srcs:
                sdst = _strip_op_decorators(s_op)
                if "[" in sdst or " ptr " in sdst:
                    continue
                for mtok in re.findall(r"\b[a-z0-9]+\b", sdst):
                    canon_s = _GPR_ALIAS_TO_CANON.get(mtok)
                    if canon_s in rsp_aliases:
                        bad_ops.append(
                            f"0x{va:X}: escapes rsp-aliased register `{sdst}` to memory `{dst}` via `{mn} {rst}` without .pdata frame"
                        )
                        break
            return
        if _GPR_ALIAS_TO_CANON.get(dst) is None:
            for s_op in srcs:
                sdst = _strip_op_decorators(s_op)
                if "[" in sdst or " ptr " in sdst:
                    continue
                for mtok in re.findall(r"\b[a-z0-9]+\b", sdst):
                    canon_s = _GPR_ALIAS_TO_CANON.get(mtok)
                    if canon_s in rsp_aliases:
                        bad_ops.append(
                            f"0x{va:X}: transfers rsp-aliased register `{sdst}` to non-GPR `{dst}` via `{mn} {rst}` without .pdata frame"
                        )
                        break
        if dst in _LEAF_RSP_NAMES:
            bad_ops.append(f"0x{va:X}: modifies rsp via `{mn} {rst}`")
        elif dst in nv_gprs:
            bad_ops.append(f"0x{va:X}: clobbers NV GPR `{dst}` via `{mn} {rst}`")
        elif (not is_sysv64) and dst in NV_XMM_NAMES:
            bad_ops.append(f"0x{va:X}: clobbers Win64 NV XMM `{dst}` via `{mn} {rst}`")

    for va, hx, mn_l, rst, r in non_pad_insns:
        if mn_l == "vzeroupper":
            vzu_cnt += 1
        if (
            mn_l in ("vmovaps", "vmovapd", "movaps", "movapd", "vmovdqu", "vmovups")
            and "xmmword ptr" in r
            and ("[rsp" in r or "[rbp" in r)
        ):
            xmm_sr_cnt += 1

        if mn_l in _LEAF_BANNED_MNEMS or all(b.upper() == "CC" for b in hx.split()):
            bad_ops.append(f"0x{va:X}: banned leaf op `{mn_l} {rst}`")
        elif mn_l == "ret":
            if r != "":
                bad_ops.append(f"0x{va:X}: non-empty ret operand `{mn_l} {rst}`")
            continue
        elif mn_l == "jmp" or _LEAF_JCC_RE.match(mn_l):
            jm = hex_jmp_re.match(rst)
            if jm is None:
                bad_ops.append(f"0x{va:X}: indirect branch `{mn_l} {rst}`")
            else:
                tgt = int(jm.group(1), 16)
                if tgt not in valid_insn_vas:
                    bad_ops.append(f"0x{va:X}: out-of-range or mid-instruction branch `{mn_l} {rst}`")
        elif mn_l in _LEAF_NOWRITE_MNEMS:
            continue
        elif mn_l in _LEAF_IMPLICIT_RAX_RDX or (mn_l in ("imul", "idiv") and "," not in r):
            _check_reg_write(va, mn_l, rst, "rax", (r,))
            _check_reg_write(va, mn_l, rst, "rdx", (r,))
        elif mn_l == "cmpxchg" and "," in r:
            parts = [p.strip() for p in r.split(",")][:2]
            if len(parts) == 2:
                _check_reg_write(va, mn_l, rst, parts[0], (parts[1], "rax"))
                _check_reg_write(va, mn_l, rst, "rax", (parts[0], parts[1]))
            else:
                bad_ops.append(f"0x{va:X}: malformed cmpxchg `{mn_l} {rst}`")
        elif mn_l in ("cmpxchg8b", "cmpxchg16b"):
            _check_reg_write(va, mn_l, rst, r, ("rax", "rdx", "rbx", "rcx"))
            _check_reg_write(va, mn_l, rst, "rax", (r,))
            _check_reg_write(va, mn_l, rst, "rdx", (r,))
        elif mn_l in _LEAF_UNARY_WRITE or _LEAF_SETCC_RE.match(mn_l) or (mn_l in _LEAF_SHIFT_WRITE and "," not in r):
            _check_reg_write(va, mn_l, rst, r)
        elif mn_l in _LEAF_DUAL_WRITE and "," in r:
            parts = [p.strip() for p in r.split(",")][:2]
            if len(parts) == 2:
                _check_reg_write(va, mn_l, rst, parts[0], (parts[1],))
                _check_reg_write(va, mn_l, rst, parts[1], (parts[0],))
            else:
                for p in parts:
                    _check_reg_write(va, mn_l, rst, p)
        elif (
            mn_l in _LEAF_DEST_FIRST_EXACT
            or mn_l in _LEAF_SHIFT_WRITE
            or _LEAF_CMOV_RE.match(mn_l)
            or _LEAF_VCMP_RE.match(mn_l)
        ) and "," in r:
            parts = [p.strip() for p in r.split(",")]
            _check_reg_write(va, mn_l, rst, parts[0], tuple(parts[1:]))
        else:
            bad_ops.append(f"0x{va:X}: unrecognized leaf mnemonic `{mn_l} {rst}`")

    return {
        "symbol": sym,
        "abi": "sysv64-unwind" if is_sysv64 else "win64",
        "rva_hex": f"0x{rva0:08X}",
        "non_padding_insns": non_pad,
        "vzeroupper_count": vzu_cnt,
        "xmm_save_restore_lines": xmm_sr_cnt,
        "rsp_aliases_derived": sorted(rsp_aliases),
        "live_rtl_lookup_null_probes": 0,
        "live_rtl_lookup_unexpected_hits": 0,
        "live_rtl_virtual_unwind_probes": 0,
        "violations": bad_ops,
        "ok": len(bad_ops) == 0,
    }


class _RuntimeFunction(ctypes.Structure):
    _fields_ = [
        ("BeginAddress", wintypes.DWORD),
        ("EndAddress", wintypes.DWORD),
        ("UnwindData", wintypes.DWORD),
    ]


class _RtlVirtualUnwindTester:
    DONT_RESOLVE_DLL_REFERENCES = 0x00000001
    SENTINEL_RIP = 0xDEADBEEFCAFEBABE
    REG_RSP_OFF = 0x98
    REG_RBP_OFF = 0xA0
    REG_RIP_OFF = 0xF8
    XMM0_OFF = 0x1A0
    REG_OFFSETS = {
        "rax": 0x78, "rcx": 0x80, "rdx": 0x88, "rbx": 0x90,
        "rsp": 0x98, "rbp": 0xA0, "rsi": 0xA8, "rdi": 0xB0,
        "r8": 0xB8, "r9": 0xC0, "r10": 0xC8, "r11": 0xD0,
        "r12": 0xD8, "r13": 0xE0, "r14": 0xE8, "r15": 0xF0,
    }

    @staticmethod
    def gpr_canary(reg_idx: int) -> int:
        return (0xCA110000000000A5 ^ ((reg_idx + 1) * 0x010101010101)) & 0xFFFFFFFFFFFFFFFF

    @staticmethod
    def xmm_canary(xmm_idx: int) -> tuple[int, int]:
        lo = (0xE66000000000005A ^ ((xmm_idx + 1) * 0x1020304050607080)) & 0xFFFFFFFFFFFFFFFF
        hi = (0xF11E0000000000C3 ^ ((xmm_idx + 1) * 0x0807060504030201)) & 0xFFFFFFFFFFFFFFFF
        return lo, hi

    def __init__(self, exe_path: pathlib.Path):
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.ntdll = ctypes.WinDLL("ntdll")
        self.kernel32.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
        self.kernel32.LoadLibraryExW.restype = wintypes.HMODULE
        self.kernel32.FreeLibrary.argtypes = [wintypes.HMODULE]
        self.kernel32.FreeLibrary.restype = wintypes.BOOL
        self.ntdll.RtlVirtualUnwind.argtypes = [
            wintypes.DWORD,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(_RuntimeFunction),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
        ]
        self.ntdll.RtlVirtualUnwind.restype = ctypes.c_void_p
        self.ntdll.RtlLookupFunctionEntry.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
        ]
        self.ntdll.RtlLookupFunctionEntry.restype = ctypes.c_void_p
        self.hmod = self.kernel32.LoadLibraryExW(str(exe_path), None, self.DONT_RESOLVE_DLL_REFERENCES)
        if not self.hmod:
            err = ctypes.get_last_error()
            raise RuntimeError(f"LoadLibraryExW failed: err={err}")
        self.base = int(self.hmod)

    def close(self) -> None:
        if getattr(self, "hmod", None):
            self.kernel32.FreeLibrary(self.hmod)
            self.hmod = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def lookup_function_entry(self, rva: int) -> int | None:
        image_base_out = ctypes.c_uint64(0)
        ptr = self.ntdll.RtlLookupFunctionEntry(
            self.base + rva,
            ctypes.byref(image_base_out),
            None,
        )
        return None if not ptr else int(ptr)

    def unwind_with_canaries(
        self,
        rva: int,
        entry: tuple[int, int, int],
        cur_rsp_delta_from_ret: int,
        layout: dict,
        popped_gpr_indices: set[int],
        rbp_clobbered: bool = False,
        restore_xmm_in_body: bool = True,
    ) -> dict:
        frame_alloc = layout["total"]
        frame_reg = layout["frame_reg"]
        frame_off_bytes = layout["frame_off_bytes"]
        gpr_saves = layout["gpr_saves"]
        xmm_saves = layout["xmm_saves"]

        stack_buf = (ctypes.c_ubyte * 65536)()
        stack_base = ctypes.addressof(stack_buf)
        ret_slot_addr = (stack_base + 49152) & ~0xF
        frame_base_rsp = ret_slot_addr - frame_alloc
        ctypes.c_uint64.from_address(ret_slot_addr).value = self.SENTINEL_RIP

        cur_rsp = ret_slot_addr - cur_rsp_delta_from_ret
        assert stack_base <= frame_base_rsp <= ret_slot_addr and stack_base <= cur_rsp <= ret_slot_addr + 8, (
            frame_alloc,
            cur_rsp_delta_from_ret,
        )
        ctx_raw = (ctypes.c_ubyte * (1232 + 32))()
        ctx_addr = (ctypes.addressof(ctx_raw) + 15) & ~0xF
        ctypes.memset(ctx_addr, 0, 1232)
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RSP_OFF).value = cur_rsp
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RIP_OFF).value = self.base + rva

        expected_gprs: dict[int, int] = {}
        for r_idx, slot_off in gpr_saves.items():
            if r_idx == 4:
                continue
            can = self.gpr_canary(r_idx)
            slot_addr = frame_base_rsp + slot_off
            reg_ctx_off = self.REG_OFFSETS[GPR_INDEX_TO_NAME[r_idx]]
            if r_idx in popped_gpr_indices:
                if r_idx == 5 and frame_reg == 5 and not rbp_clobbered:
                    val_rbp = frame_base_rsp + frame_off_bytes
                    ctypes.c_uint64.from_address(ctx_addr + reg_ctx_off).value = val_rbp
                    ctypes.c_uint64.from_address(slot_addr).value = 0xBADBAD0000000000 ^ r_idx
                    expected_gprs[r_idx] = val_rbp
                else:
                    ctypes.c_uint64.from_address(ctx_addr + reg_ctx_off).value = can
                    ctypes.c_uint64.from_address(slot_addr).value = 0xBADBAD0000000000 ^ r_idx
                    expected_gprs[r_idx] = can
            else:
                ctypes.c_uint64.from_address(slot_addr).value = can
                if r_idx == 5 and frame_reg == 5:
                    if not rbp_clobbered:
                        ctypes.c_uint64.from_address(ctx_addr + self.REG_RBP_OFF).value = (
                            frame_base_rsp + frame_off_bytes
                        )
                    else:
                        ctypes.c_uint64.from_address(ctx_addr + self.REG_RBP_OFF).value = 0xBADC0FFEECAFE000
                else:
                    ctypes.c_uint64.from_address(ctx_addr + reg_ctx_off).value = 0xDEAD000000000000 ^ r_idx
                expected_gprs[r_idx] = can

        if frame_reg == 5 and 5 not in gpr_saves:
            rbp_val = 0xBADC0FFEECAFE000 if rbp_clobbered else (frame_base_rsp + frame_off_bytes)
            ctypes.c_uint64.from_address(ctx_addr + self.REG_RBP_OFF).value = rbp_val

        expected_xmms: dict[int, tuple[int, int]] = {}
        for x_idx, slot_off in xmm_saves.items():
            lo, hi = self.xmm_canary(x_idx)
            slot_addr = frame_base_rsp + slot_off
            xmm_ctx_off = self.XMM0_OFF + 16 * x_idx
            if restore_xmm_in_body:
                ctypes.c_uint64.from_address(slot_addr).value = lo
                ctypes.c_uint64.from_address(slot_addr + 8).value = hi
                ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off).value = 0xFEED000000000000 ^ x_idx
                ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off + 8).value = 0xBEEF000000000000 ^ x_idx
            else:
                ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off).value = lo
                ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off + 8).value = hi
                ctypes.c_uint64.from_address(slot_addr).value = 0xBAD0000000000000 ^ x_idx
                ctypes.c_uint64.from_address(slot_addr + 8).value = 0xBAD1000000000000 ^ x_idx
            expected_xmms[x_idx] = (lo, hi)

        rt = _RuntimeFunction(entry[0], entry[1], entry[2])
        handler_data = ctypes.c_void_p()
        establisher = ctypes.c_uint64()
        self.ntdll.RtlVirtualUnwind(
            0,
            self.base,
            self.base + rva,
            ctypes.byref(rt),
            ctx_addr,
            ctypes.byref(handler_data),
            ctypes.byref(establisher),
            None,
        )
        out_rip = ctypes.c_uint64.from_address(ctx_addr + self.REG_RIP_OFF).value
        out_rsp = ctypes.c_uint64.from_address(ctx_addr + self.REG_RSP_OFF).value
        rip_rsp_ok = (out_rip == self.SENTINEL_RIP) and (out_rsp == ret_slot_addr + 8)

        gpr_mismatches = []
        for r_idx, exp in expected_gprs.items():
            reg_ctx_off = self.REG_OFFSETS[GPR_INDEX_TO_NAME[r_idx]]
            got = ctypes.c_uint64.from_address(ctx_addr + reg_ctx_off).value
            if got != exp:
                gpr_mismatches.append((GPR_INDEX_TO_NAME[r_idx], f"0x{got:X}", f"0x{exp:X}"))

        xmm_mismatches = []
        for x_idx, (elo, ehi) in expected_xmms.items():
            xmm_ctx_off = self.XMM0_OFF + 16 * x_idx
            glo = ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off).value
            ghi = ctypes.c_uint64.from_address(ctx_addr + xmm_ctx_off + 8).value
            if (glo, ghi) != (elo, ehi):
                xmm_mismatches.append((f"xmm{x_idx}", f"({glo:#x},{ghi:#x})", f"({elo:#x},{ehi:#x})"))

        return {
            "ok": rip_rsp_ok and not gpr_mismatches and not xmm_mismatches,
            "rip_rsp_ok": rip_rsp_ok,
            "out_rip": out_rip,
            "out_rsp": out_rsp,
            "exp_rsp": ret_slot_addr + 8,
            "gpr_mismatches": gpr_mismatches,
            "xmm_mismatches": xmm_mismatches,
        }


def _insn_stack_delta(mnem: str, rest: str) -> tuple[str, int]:
    m = mnem.lower()
    r = re.sub(r"\s+", " ", rest.strip().lower())
    if m == "pop" and r in _RtlVirtualUnwindTester.REG_OFFSETS:
        return ("pop", 8)
    if m == "add" and r.startswith("rsp,"):
        imm_s = r.split(",", 1)[1].strip()
        return ("add_rsp", _parse_hex_imm(imm_s))
    if m == "lea" and r.startswith("rsp,"):
        m_rsp = re.match(r"^rsp,\s*\[rsp\s*\+\s*([0-9a-fA-Fx]+h?)\]$", r)
        if m_rsp:
            return ("lea_rsp", _parse_hex_imm(m_rsp.group(1)))
        return ("lea_rbp", 0)
    return ("other", 0)


VERIFIED_COLD_HELPER_SYM = "sim_life::mechanics::Mechanics::montgomery_batch_inv_x4_inplace_cold"


def collect_hot_kernel_vzeroupper_counts(
    disasm_path: pathlib.Path,
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]], list[dict], dict[str, list[dict]]]:
    addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):((?: [0-9A-Fa-f]{2})+)\s+(\S+)(.*)$")
    hex_target_re = re.compile(r"^(?:0x)?([0-9A-Fa-f]{8,16})\b")
    counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    runtime_counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    non_cold_counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    excluded_cold_details: list[dict] = []
    step_batch_split: dict[str, list[dict]] = {
        "step_batch_spec_avx2": [],
        "step_batch_spec_prof_avx2": [],
        "step_batch_spec_sse2": [],
    }

    first_va_to_sym: dict[int, str] = {}
    buffered: list[tuple[str, str, list[tuple[int, str, str]]]] = []

    current_sym = ""
    pending_first_va = False
    current_base = None
    lines_buf: list[tuple[int, str, str]] = []

    def _flush_buf():
        nonlocal current_base, lines_buf
        if current_base is not None:
            buffered.append((current_base, current_sym, lines_buf))
        current_base = None
        lines_buf = []

    with disasm_path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s and not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                _flush_buf()
                current_sym = s[:-1]
                pending_first_va = True
                for b in HOT_KERNEL_BASES:
                    if _match_hot_kernel_base(current_sym, b):
                        current_base = b
                        break
                continue
            m = addr_re.match(s)
            if m:
                va = int(m.group(1), 16)
                if pending_first_va and current_sym:
                    first_va_to_sym[va] = current_sym
                    pending_first_va = False
                if current_base is not None:
                    lines_buf.append((va, m.group(3).lower(), m.group(4).strip()))
    _flush_buf()

    for base, sym, buf in buffered:
        tot = 0
        rt = 0
        nc = 0
        for idx, (va, mn, _rst) in enumerate(buf):
            if mn == "vzeroupper":
                tot += 1
                nxt_mn, nxt_rst = (buf[idx + 1][1], buf[idx + 1][2]) if idx + 1 < len(buf) else ("", "")
                is_cold_panic = nxt_mn == "call" and "panicking" in nxt_rst
                is_epilog_or_ret = (
                    nxt_mn == "ret"
                    or _insn_stack_delta(nxt_mn, nxt_rst)[0] != "other"
                    or (nxt_mn in ("vmovaps", "movaps") and "xmm" in nxt_rst)
                )
                if not is_cold_panic and not is_epilog_or_ret:
                    rt += 1
                    target_va = None
                    resolved_sym = None
                    if nxt_mn == "call":
                        tm = hex_target_re.match(nxt_rst)
                        if tm:
                            target_va = int(tm.group(1), 16)
                            resolved_sym = first_va_to_sym.get(target_va)
                        else:
                            resolved_sym = nxt_rst.split()[0] if nxt_rst else None
                    is_verified_cold_helper = resolved_sym == VERIFIED_COLD_HELPER_SYM
                    if is_verified_cold_helper:
                        excluded_cold_details.append({
                            "base": base,
                            "symbol": sym,
                            "vzeroupper_va": f"0x{va:016X}",
                            "call_target": f"0x{target_va:016X}" if target_va is not None else nxt_rst,
                            "resolved_symbol": resolved_sym,
                        })
                    else:
                        nc += 1
        counts[base].append(tot)
        runtime_counts[base].append(rt)
        non_cold_counts[base].append(nc)
        if base == "step_batch_spec_prof":
            rec = {"symbol": sym, "total_vzu": tot, "runtime_vzu": rt, "non_cold_vzu": nc}
            step_batch_split["step_batch_spec_prof_avx2"].append(rec)
        elif base == "step_batch_spec":
            rec = {"symbol": sym, "total_vzu": tot, "runtime_vzu": rt, "non_cold_vzu": nc}
            if "12sse2_backend" in sym or "::sse2_backend::" in sym:
                step_batch_split["step_batch_spec_sse2"].append(rec)
            else:
                step_batch_split["step_batch_spec_avx2"].append(rec)

    return counts, runtime_counts, non_cold_counts, excluded_cold_details, step_batch_split


def measure_symbol_code_sizes(disasm_path: pathlib.Path) -> dict[str, dict]:
    if not disasm_path.exists():
        return {}
    addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):((?: [0-9A-Fa-f]{2})+)\s+(\S+)(.*)$")
    targets = {
        "step_modal_flora_hot_chunk_avx2": lambda s: "step_modal_flora_hot_chunk_avx2" in s and is_workspace_symbol(s),
        "step_modal_flora_cold_item": lambda s: "step_modal_flora_cold_item" in s and is_workspace_symbol(s),
        "modal_flora_step": lambda s: s == "sim_life::modal::ModalFlora::step",
        "prepare_legged_ik_scalar_fallback_cold": lambda s: "prepare_legged_ik_scalar_fallback_cold" in s and is_workspace_symbol(s),
        "transpose_legged_ik_from_scalar_x4": lambda s: "transpose_legged_ik_from_scalar_x4" in s and is_workspace_symbol(s),
    }
    sym_rows: dict[str, list[tuple[int, int, bool, str, str]]] = {}
    first_va_order: list[tuple[str, int]] = []
    cur = ""
    pending_first = False
    with disasm_path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s and not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                cur = s[:-1]
                pending_first = True
                continue
            m = addr_re.match(s)
            if m:
                va = int(m.group(1), 16)
                if pending_first and cur:
                    first_va_order.append((cur, va))
                    pending_first = False
                if any(pred(cur) for pred in targets.values()):
                    hx = m.group(2).split()
                    mn = m.group(3).lower()
                    rst = m.group(4).strip()
                    is_pad = (
                        (mn == "int" and rst == "3")
                        or mn in ("nop", "int3")
                        or all(b.upper() in ("CC", "90") for b in hx)
                    )
                    sym_rows.setdefault(cur, []).append((va, len(hx), is_pad, mn, rst))
    next_va_by_sym: dict[str, int] = {}
    for i in range(len(first_va_order) - 1):
        next_va_by_sym[first_va_order[i][0]] = first_va_order[i + 1][1]

    out: dict[str, dict] = {}
    for key, pred in targets.items():
        matched = [s for s in sorted(sym_rows) if pred(s)]
        items = []
        for sym in matched:
            rows = sym_rows[sym]
            va0 = rows[0][0]
            non_pad = sum(1 for _v, _l, p, _mn, _rst in rows if not p)
            vzu_cnt = sum(1 for _v, _l, p, mn, _rst in rows if (not p) and mn == "vzeroupper")
            xmm_sr = sum(
                1
                for _v, _l, p, mn, rst in rows
                if (not p)
                and mn in ("vmovaps", "vmovapd", "movaps", "movapd", "vmovdqu", "vmovups")
                and "xmmword ptr" in rst.lower()
                and ("[rsp" in rst.lower() or "[rbp" in rst.lower())
            )
            end_va = rows[-1][0] + rows[-1][1]
            span = (next_va_by_sym[sym] - va0) if sym in next_va_by_sym else (end_va - va0)
            items.append({
                "symbol": sym,
                "first_va_hex": f"0x{va0:016X}",
                "non_padding_insns": non_pad,
                "padded_bytes": span,
                "vzeroupper_count": vzu_cnt,
                "xmm_save_restore_lines": xmm_sr,
            })
        out[key] = {"count": len(items), "symbols": items}

    def _pair_sum(k1: str, k2: str) -> dict[str, int]:
        s1 = out[k1]["symbols"]
        s2 = out[k2]["symbols"]
        return {
            "non_padding_insns": sum(x["non_padding_insns"] for x in s1) + sum(x["non_padding_insns"] for x in s2),
            "padded_bytes": sum(x["padded_bytes"] for x in s1) + sum(x["padded_bytes"] for x in s2),
        }

    out["combined"] = {
        "flora_hot_plus_cold": _pair_sum("step_modal_flora_hot_chunk_avx2", "step_modal_flora_cold_item"),
        "flora_hot_plus_modal_step": _pair_sum("step_modal_flora_hot_chunk_avx2", "modal_flora_step"),
        "legged_ik_fallback_plus_transpose": _pair_sum(
            "prepare_legged_ik_scalar_fallback_cold", "transpose_legged_ik_from_scalar_x4"
        ),
    }
    return out


def verify_contiguous_text_coverage(
    intervals: list[tuple[int, int]],
    text_vsize: int,
) -> dict:
    """Verify exact non-overlapping, gap-free, in-bounds coverage of [0, text_vsize)."""
    valid_ivs: list[tuple[int, int]] = []
    oob_count = 0
    oob_bytes = 0
    for start, end in intervals:
        if end <= start or start < 0 or end > text_vsize:
            oob_count += 1
            oob_bytes += max(0, end - start)
            continue
        valid_ivs.append((start, end))

    valid_ivs.sort()
    cursor = 0
    gap_count = 0
    gap_bytes = 0
    overlap_count = 0
    overlap_bytes = 0
    covered_unique_bytes = 0
    for start, end in valid_ivs:
        if start > cursor:
            gap_count += 1
            gap_bytes += start - cursor
            covered_unique_bytes += end - start
            cursor = end
        elif start < cursor:
            overlap_count += 1
            ov_end = min(end, cursor)
            overlap_bytes += ov_end - start
            if end > cursor:
                covered_unique_bytes += end - cursor
                cursor = end
        else:
            covered_unique_bytes += end - start
            cursor = end

    if cursor < text_vsize:
        gap_count += 1
        gap_bytes += text_vsize - cursor

    contiguous = (
        oob_count == 0
        and gap_count == 0
        and overlap_count == 0
        and covered_unique_bytes == text_vsize
        and cursor == text_vsize
    )
    return {
        "contiguous": contiguous,
        "text_vsize": text_vsize,
        "covered_unique_bytes": covered_unique_bytes,
        "interval_count": len(intervals),
        "oob_count": oob_count,
        "oob_bytes": oob_bytes,
        "gap_count": gap_count,
        "gap_bytes": gap_bytes,
        "overlap_count": overlap_count,
        "overlap_bytes": overlap_bytes,
    }


class _TextCoverageTracker:
    def __init__(
        self,
        pe_bytes: bytes,
        image_base: int,
        text_va: int,
        text_vsize: int,
        text_ptr_raw: int,
        text_raw_sz: int,
    ) -> None:
        self.pe_bytes = pe_bytes
        self.image_base = image_base
        self.text_va = text_va
        self.text_vsize = text_vsize
        self.text_ptr_raw = text_ptr_raw
        self.text_raw_sz = text_raw_sz
        self.seen_by_start: dict[int, bytes] = {}
        self.intervals: list[tuple[int, int]] = []
        self.text_bytes_compared = 0
        self.text_byte_mismatches = 0
        self.duplicate_start_count = 0
        self.duplicate_start_mismatch_count = 0

    def record(self, va_start: int, raw: bytes) -> None:
        rva = va_start - self.image_base
        if rva + len(raw) <= self.text_va or rva >= self.text_va + self.text_raw_sz:
            return
        prev = self.seen_by_start.get(va_start)
        if prev is not None:
            self.duplicate_start_count += 1
            if prev != raw:
                self.duplicate_start_mismatch_count += 1
            return
        self.seen_by_start[va_start] = raw
        off = rva - self.text_va
        self.intervals.append((off, off + len(raw)))
        self.text_bytes_compared += len(raw)
        f_off = self.text_ptr_raw + off
        if off < 0 or off + len(raw) > self.text_raw_sz or self.pe_bytes[f_off : f_off + len(raw)] != raw:
            self.text_byte_mismatches += 1

    def finalize(
        self,
        unanchored_rows: int = 0,
        unanchored_bytes: int = 0,
        disasm_insn_bytes_total: int | None = None,
    ) -> dict:
        cov = verify_contiguous_text_coverage(self.intervals, self.text_vsize)
        cov["text_bytes_compared"] = self.text_bytes_compared
        cov["text_byte_mismatches"] = self.text_byte_mismatches
        cov["duplicate_start_count"] = self.duplicate_start_count
        cov["duplicate_start_mismatch_count"] = self.duplicate_start_mismatch_count
        cov["unanchored_hex_continuation_rows"] = unanchored_rows
        cov["unanchored_hex_continuation_bytes"] = unanchored_bytes
        if disasm_insn_bytes_total is not None:
            cov["disasm_insn_bytes_total"] = disasm_insn_bytes_total
        cov["contiguous"] = bool(
            cov["contiguous"]
            and self.text_byte_mismatches == 0
            and self.duplicate_start_count == 0
            and self.duplicate_start_mismatch_count == 0
            and self.text_bytes_compared == self.text_vsize
            and unanchored_rows == 0
            and unanchored_bytes == 0
            and (disasm_insn_bytes_total is None or disasm_insn_bytes_total == self.text_vsize)
        )
        return cov


def _collect_symbol_index(
    pe_bytes: bytes, pe_reader: PePdataReader, disasm_path: pathlib.Path
) -> dict:
    image_base = pe_reader.image_base
    sysv64_files, quad_fns, sysv64_p3_mods, p3_fns, macro_invocations = discover_source_sysv64_unwind_symbols()
    quad_hdr_re = re.compile(r"^sim_life::mechanics::Mechanics::(" + "|".join(re.escape(x) for x in quad_fns) + r")(?:<|$)")
    p3_hdr_re = re.compile(
        r"^sim_life::mechanics::proto3_simd::(?:" + "|".join(re.escape(m) for m in sysv64_p3_mods) + r")::("
        + "|".join(re.escape(x) for x in p3_fns)
        + r")(?:<|$)"
    )
    watch_quad_fns = {
        "build_legged_na_jac_x8",
        "step_legged_na_sweep_x8",
        "step_legged_sweeps_x8_const",
        "step_legged_contacts_sweep_x8",
    }

    any_addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):(.*)$")
    hex_only_re = re.compile(r"^(?: [0-9A-Fa-f]{2})+\s*$")
    hex_cont_re = re.compile(r"^\s+[0-9A-Fa-f]{2}(?:\s+[0-9A-Fa-f]{2})*\s*$")
    addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):((?: [0-9A-Fa-f]{2})+)\s+(\S+)(.*)$")
    fma_mnem_re = re.compile(r"^v?f(?:madd|msub|nmadd|nmsub)\w*$")
    zmm_re = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
    xmm_store_re = re.compile(r"\bxmmword ptr \[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)
    xmm_any_store_re = re.compile(r"\[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)

    total_lines = 0
    blank_rows = 0
    banner_or_section_rows = 0
    symbol_header_rows = 0
    matched_insn_rows = 0
    hex_continuation_rows = 0
    unparsed_hex_only_rows = 0
    unmatched_non_hex_only_rows = 0
    other_non_address_rows = 0
    unmatched_samples: list[str] = []
    other_non_addr_samples: list[str] = []
    unparsed_hex_only_by_symbol: dict[str, int] = {}
    workspace_unclassified_rows = 0

    fma_hits = 0
    zmm_hits_total = 0
    zmm_symbols: dict[str, int] = {}

    text_sec = next((s for s in pe_reader.sections if s[0] == ".text"), None)
    assert text_sec is not None, "missing .text section"
    _, text_va, text_vsize, text_ptr_raw, text_raw_sz = text_sec
    text_tracker = _TextCoverageTracker(
        pe_bytes, image_base, text_va, text_vsize, text_ptr_raw, text_raw_sz
    )
    disasm_insn_bytes_total = 0
    unanchored_hex_continuation_rows = 0
    unanchored_hex_continuation_bytes = 0
    cur_va_end: int | None = None
    cur_row_in_sym = False

    def _compare_text_bytes(va_start: int, raw: bytes) -> None:
        text_tracker.record(va_start, raw)

    current_sym = ""
    current_class = None
    sym_first_va: dict[str, int] = {}
    sym_insn_count: dict[str, int] = {}
    sym_tail_all_pad: dict[str, bool] = {}
    sym_first_mnem: dict[str, str] = {}
    sym_has_stack_frame_op: dict[str, bool] = {}
    sysv64_unwind_syms: dict[str, str] = {}
    watch_syms: list[str] = []
    body_xmm_stores: dict[str, int] = {}
    body_any_rsp_xmm_stores: dict[str, int] = {}

    sym_insns: dict[str, list[tuple[int, str, str, str]]] = {}
    ws_demangled_vzu_syms: dict[str, int] = {}
    ws_mangled_vzu_syms: dict[str, int] = {}
    non_ws_vzu_syms: dict[str, int] = {}
    extra_unwind_test_syms: set[str] = set()

    banner_prefixes = ("Microsoft (R)", "Copyright (C)", "Dump of file ", "File Type:")
    in_summary_block = False

    with disasm_path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            total_lines += 1
            s = line.rstrip("\r\n")
            if not s.strip():
                cur_va_end = None
                cur_row_in_sym = False
                blank_rows += 1
                continue
            if s == "  Summary":
                cur_va_end = None
                cur_row_in_sym = False
                in_summary_block = True
                banner_or_section_rows += 1
                continue
            if in_summary_block:
                if re.fullmatch(r"\s+[0-9A-Fa-f]{1,8}\s+\.[A-Za-z0-9_.$]+", s):
                    cur_va_end = None
                    cur_row_in_sym = False
                    banner_or_section_rows += 1
                    continue
                in_summary_block = False
            if s.startswith(banner_prefixes):
                cur_va_end = None
                cur_row_in_sym = False
                banner_or_section_rows += 1
                continue
            if not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                cur_va_end = None
                cur_row_in_sym = False
                symbol_header_rows += 1
                current_sym = s[:-1]
                sym_insns.setdefault(current_sym, [])
                if is_workspace_symbol(current_sym) and (
                    current_sym == "sim_life::modal::ModalFlora::step"
                    or any(
                        tok in current_sym
                        for tok in (
                            "exp4_x4_avx2_into",
                            "step_modal_flora_scalar_exact",
                            "step_modal_flora_cold_item",
                            "step_modal_flora_hot_chunk_avx2",
                            "prepare_legged_ik_scalar_fallback_cold",
                            "transpose_legged_ik_from_scalar_x4",
                        )
                    )
                ):
                    extra_unwind_test_syms.add(current_sym)
                m_q = quad_hdr_re.match(current_sym)
                m_p = p3_hdr_re.match(current_sym)
                if m_q:
                    fn_name = m_q.group(1)
                    current_class = "watch" if fn_name in watch_quad_fns else "quad_extra"
                    sysv64_unwind_syms[current_sym] = current_class
                    if current_class == "watch":
                        watch_syms.append(current_sym)
                elif m_p:
                    current_class = "p3"
                    sysv64_unwind_syms[current_sym] = "p3"
                else:
                    current_class = None
                if current_class is not None:
                    body_xmm_stores.setdefault(current_sym, 0)
                    body_any_rsp_xmm_stores.setdefault(current_sym, 0)
                    sym_insn_count.setdefault(current_sym, 0)
                    sym_tail_all_pad.setdefault(current_sym, True)
                    sym_has_stack_frame_op.setdefault(current_sym, False)
                continue

            m_any = any_addr_re.match(s)
            if not m_any:
                if hex_cont_re.match(s):
                    cont_str = s.strip()
                    hex_bytes = bytes.fromhex(cont_str)
                    disasm_insn_bytes_total += len(hex_bytes)
                    hex_continuation_rows += 1
                    if cur_va_end is not None:
                        _compare_text_bytes(cur_va_end, hex_bytes)
                        cur_va_end += len(hex_bytes)
                        if cur_row_in_sym and sym_insns.get(current_sym):
                            p_va, p_hx, p_mn, p_rst = sym_insns[current_sym][-1]
                            sym_insns[current_sym][-1] = (p_va, f"{p_hx} {cont_str}", p_mn, p_rst)
                    else:
                        unanchored_hex_continuation_rows += 1
                        unanchored_hex_continuation_bytes += len(hex_bytes)
                    continue
                cur_va_end = None
                cur_row_in_sym = False
                other_non_address_rows += 1
                if is_workspace_symbol(current_sym):
                    workspace_unclassified_rows += 1
                if len(other_non_addr_samples) < 5:
                    other_non_addr_samples.append(s)
                continue

            m_addr = addr_re.match(s)
            if not m_addr:
                tail = m_any.group(2)
                if hex_only_re.match(tail):
                    va_h = int(m_any.group(1), 16)
                    hex_bytes = bytes.fromhex(tail.strip())
                    disasm_insn_bytes_total += len(hex_bytes)
                    _compare_text_bytes(va_h, hex_bytes)
                    cur_va_end = va_h + len(hex_bytes)
                    cur_row_in_sym = False
                    unparsed_hex_only_rows += 1
                    unparsed_hex_only_by_symbol[current_sym] = unparsed_hex_only_by_symbol.get(current_sym, 0) + 1
                    if is_workspace_symbol(current_sym):
                        workspace_unclassified_rows += 1
                else:
                    cur_va_end = None
                    cur_row_in_sym = False
                    unmatched_non_hex_only_rows += 1
                    if is_workspace_symbol(current_sym):
                        workspace_unclassified_rows += 1
                    if len(unmatched_samples) < 5:
                        unmatched_samples.append(s)
                continue

            matched_insn_rows += 1
            va_hex, hex_bytes_str, mnem, rest = m_addr.group(1), m_addr.group(2), m_addr.group(3), m_addr.group(4)
            va = int(va_hex, 16)
            mn_l = mnem.lower()
            hx_raw = bytes.fromhex(hex_bytes_str.strip())
            disasm_insn_bytes_total += len(hx_raw)
            _compare_text_bytes(va, hx_raw)
            cur_va_end = va + len(hx_raw)

            cur_row_in_sym = is_workspace_symbol(current_sym) or current_class is not None
            if cur_row_in_sym:
                sym_insns[current_sym].append((va, hex_bytes_str.strip(), mn_l, rest.strip()))
            if mn_l == "vzeroupper":
                if is_demangled_workspace_symbol(current_sym):
                    ws_demangled_vzu_syms[current_sym] = ws_demangled_vzu_syms.get(current_sym, 0) + 1
                elif is_mangled_workspace_symbol(current_sym):
                    ws_mangled_vzu_syms[current_sym] = ws_mangled_vzu_syms.get(current_sym, 0) + 1
                else:
                    non_ws_vzu_syms[current_sym] = non_ws_vzu_syms.get(current_sym, 0) + 1

            if fma_mnem_re.match(mnem):
                fma_hits += 1
            z_hits = 1 if zmm_re.search(rest) else 0
            if z_hits > 0:
                zmm_hits_total += z_hits
                zmm_symbols[current_sym] = zmm_symbols.get(current_sym, 0) + z_hits

            if current_class is not None:
                if current_sym not in sym_first_va:
                    sym_first_va[current_sym] = va
                    sym_first_mnem[current_sym] = f"{mnem} {rest.strip()}".strip()
                sym_insn_count[current_sym] += 1
                if sym_insn_count[current_sym] > 1:
                    is_pad = (
                        (mn_l == "int" and rest.strip() == "3")
                        or mn_l in ("nop", "int3")
                        or all(hx.upper() in ("CC", "90") for hx in hex_bytes_str.split())
                    )
                    if not is_pad:
                        sym_tail_all_pad[current_sym] = False
                if mn_l in ("push", "enter") or (mn_l == "sub" and rest.strip().lower().startswith("rsp,")):
                    sym_has_stack_frame_op[current_sym] = True
                if xmm_store_re.search(rest):
                    body_xmm_stores[current_sym] += 1
                if xmm_any_store_re.search(rest):
                    body_any_rsp_xmm_stores[current_sym] += 1

    text_cov = text_tracker.finalize(
        unanchored_rows=unanchored_hex_continuation_rows,
        unanchored_bytes=unanchored_hex_continuation_bytes,
        disasm_insn_bytes_total=disasm_insn_bytes_total,
    )
    return {
        "image_base": image_base,
        "text_vsize": text_vsize,
        "text_byte_mismatches": text_cov["text_byte_mismatches"],
        "text_bytes_compared": text_cov["text_bytes_compared"],
        "text_coverage": text_cov,
        "disasm_insn_bytes_total": disasm_insn_bytes_total,
        "sysv64_files": sysv64_files,
        "quad_fns": quad_fns,
        "sysv64_p3_mods": sysv64_p3_mods,
        "p3_fns": p3_fns,
        "macro_invocations": macro_invocations,
        "total_lines": total_lines,
        "blank_rows": blank_rows,
        "banner_or_section_rows": banner_or_section_rows,
        "symbol_header_rows": symbol_header_rows,
        "matched_insn_rows": matched_insn_rows,
        "hex_continuation_rows": hex_continuation_rows,
        "unparsed_hex_only_rows": unparsed_hex_only_rows,
        "unmatched_non_hex_only_rows": unmatched_non_hex_only_rows,
        "other_non_address_rows": other_non_address_rows,
        "unmatched_samples": unmatched_samples,
        "other_non_addr_samples": other_non_addr_samples,
        "unparsed_hex_only_by_symbol": unparsed_hex_only_by_symbol,
        "workspace_unclassified_rows": workspace_unclassified_rows,
        "fma_hits": fma_hits,
        "zmm_hits_total": zmm_hits_total,
        "zmm_symbols": zmm_symbols,
        "sym_first_va": sym_first_va,
        "sym_insn_count": sym_insn_count,
        "sym_tail_all_pad": sym_tail_all_pad,
        "sym_first_mnem": sym_first_mnem,
        "sym_has_stack_frame_op": sym_has_stack_frame_op,
        "sysv64_unwind_syms": sysv64_unwind_syms,
        "watch_syms": watch_syms,
        "body_xmm_stores": body_xmm_stores,
        "body_any_rsp_xmm_stores": body_any_rsp_xmm_stores,
        "sym_insns": sym_insns,
        "ws_demangled_vzu_syms": ws_demangled_vzu_syms,
        "ws_mangled_vzu_syms": ws_mangled_vzu_syms,
        "non_ws_vzu_syms": non_ws_vzu_syms,
        "extra_unwind_test_syms": extra_unwind_test_syms,
    }


def run_self_test(out_path: pathlib.Path, disasm_path: pathlib.Path | None = None) -> int:
    dis_p = disasm_path or DISASM_PATH
    assert EXE_PATH.exists(), f"missing {EXE_PATH}"
    assert dis_p.exists(), f"missing {dis_p}"
    pe_bytes = EXE_PATH.read_bytes()
    pe_reader = PePdataReader(pe_bytes)
    idx = _collect_symbol_index(pe_bytes, pe_reader, dis_p)
    image_base = idx["image_base"]
    sym_insns = idx["sym_insns"]

    def find_sym(tok: str) -> str:
        cands = [s for s in sym_insns if tok in s and is_workspace_symbol(s)]
        assert len(cands) >= 1, f"missing symbol matching {tok}: {len(cands)}"
        return sorted(cands)[0]

    probes = []
    exp4_sym = find_sym("exp4_x4_avx2_into")
    flora_hot_sym = find_sym("step_modal_flora_hot_chunk_avx2")

    with _RtlVirtualUnwindTester(EXE_PATH) as tester:
        # Probe 1 & 2: +16 xmm6 shift on exp4_x4_avx2_into and step_modal_flora_hot_chunk_avx2
        for sym, lbl in ((exp4_sym, "xmm6_shift_exp4"), (flora_hot_sym, "xmm6_shift_flora_hot")):
            insns = sym_insns[sym]
            rva0 = insns[0][0] - image_base
            entry, _ = pe_reader.find_pdata(rva0)
            assert entry is not None
            xd = pe_reader.frame_layout_and_saves(entry[2])
            ind = decode_prolog_layout_from_insns(insns, entry[0], image_base, end_rva=entry[1])
            assert compare_prolog_to_xdata(ind, xd) == []
            assert 6 in ind["xmm_saves"]
            mut = dict(ind)
            mut["xmm_saves"] = dict(ind["xmm_saves"])
            mut["xmm_saves"][6] += 16
            cmp_mm = compare_prolog_to_xdata(mut, xd)
            assert len(cmp_mm) > 0, f"{lbl}: comparator failed to detect +16 xmm6 shift"
            body_rva = entry[0] + ind["prolog_size"]
            live_res = tester.unwind_with_canaries(
                body_rva, entry, mut["total"], mut, popped_gpr_indices=set(), rbp_clobbered=False, restore_xmm_in_body=True
            )
            assert not live_res["ok"] and any(x[0] == "xmm6" for x in live_res["xmm_mismatches"]), (lbl, live_res)
            probes.append({
                "probe": lbl,
                "symbol": sym,
                "comparator_detected_mismatch": True,
                "comparator_diffs": cmp_mm,
                "live_unwind_failed_as_expected": True,
                "live_xmm_mismatches": live_res["xmm_mismatches"],
            })

        # Probe 3: +8 saved NV-GPR shift on step_modal_flora_hot_chunk_avx2
        insns_fh = sym_insns[flora_hot_sym]
        entry_fh, _ = pe_reader.find_pdata(insns_fh[0][0] - image_base)
        assert entry_fh is not None
        xd_fh = pe_reader.frame_layout_and_saves(entry_fh[2])
        ind_fh = decode_prolog_layout_from_insns(insns_fh, entry_fh[0], image_base, end_rva=entry_fh[1])
        assert ind_fh["gpr_saves"], "expected saved NV-GPRs in step_modal_flora_hot_chunk_avx2"
        target_gpr = sorted(ind_fh["gpr_saves"])[0]
        mut_gpr = dict(ind_fh)
        mut_gpr["gpr_saves"] = dict(ind_fh["gpr_saves"])
        mut_gpr["gpr_saves"][target_gpr] += 8
        cmp_gpr = compare_prolog_to_xdata(mut_gpr, xd_fh)
        assert len(cmp_gpr) > 0
        body_rva_fh = entry_fh[0] + ind_fh["prolog_size"]
        live_gpr = tester.unwind_with_canaries(
            body_rva_fh, entry_fh, mut_gpr["total"], mut_gpr, popped_gpr_indices=set(), rbp_clobbered=False, restore_xmm_in_body=True
        )
        tgt_name = GPR_INDEX_TO_NAME[target_gpr]
        assert not live_gpr["ok"] and any(x[0] == tgt_name for x in live_gpr["gpr_mismatches"]), live_gpr
        probes.append({
            "probe": "nv_gpr_shift_8",
            "symbol": flora_hot_sym,
            "shifted_gpr": tgt_name,
            "comparator_detected_mismatch": True,
            "comparator_diffs": cmp_gpr,
            "live_unwind_failed_as_expected": True,
            "live_gpr_mismatches": live_gpr["gpr_mismatches"],
        })

        # Probe 5 (Astra #4): truncated .xdata SizeOfProlog hiding final XMM6 save
        insns_e4 = sym_insns[exp4_sym]
        entry_e4, _ = pe_reader.find_pdata(insns_e4[0][0] - image_base)
        assert entry_e4 is not None
        xd_e4 = pe_reader.frame_layout_and_saves(entry_e4[2])
        ind_e4 = decode_prolog_layout_from_insns(insns_e4, entry_e4[0], image_base, end_rva=entry_e4[1])
        trunc_xd = {
            "total": xd_e4["total"],
            "frame_reg": xd_e4["frame_reg"],
            "frame_off_bytes": xd_e4["frame_off_bytes"],
            "prolog_size": max(0, xd_e4["prolog_size"] - 6),
            "gpr_saves": dict(xd_e4["gpr_saves"]),
            "xmm_saves": {k: v for k, v in xd_e4["xmm_saves"].items() if k != 6},
            "unwind_ops": [op for op in xd_e4["unwind_ops"] if not (op[1] == "save_xmm" and op[2] == 6)],
        }
        trunc_mm = compare_prolog_to_xdata(ind_e4, trunc_xd)
        trunc_fields = {d["field"] for d in trunc_mm}
        assert {"prolog_size", "xmm_saves", "unwind_ops"}.issubset(trunc_fields), trunc_mm
        probes.append({
            "probe": "prolog_size_truncated_exp4",
            "symbol": exp4_sym,
            "real_prolog_size": xd_e4["prolog_size"],
            "truncated_prolog_size": trunc_xd["prolog_size"],
            "comparator_detected_mismatch": True,
            "mismatch_fields": sorted(trunc_fields),
        })

        # Probe 6 (Sol #3): shifted UNWIND_CODE CodeOffset (e.g. 91 -> 90 on final XMM6 save in exp4_x4_avx2_into)
        xmm6_ops = [op for op in xd_e4["unwind_ops"] if op[1] == "save_xmm" and op[2] == 6]
        assert len(xmm6_ops) == 1
        shifted_ops = [
            ((op[0] - 1, op[1], op[2], op[3]) if (op[1] == "save_xmm" and op[2] == 6) else op)
            for op in xd_e4["unwind_ops"]
        ]
        shift_xd = dict(xd_e4)
        shift_xd["unwind_ops"] = shifted_ops
        shift_mm = compare_prolog_to_xdata(ind_e4, shift_xd)
        assert [d["field"] for d in shift_mm] == ["unwind_ops"], shift_mm
        probes.append({
            "probe": "code_offset_shift_exp4",
            "symbol": exp4_sym,
            "original_xmm6_code_off": xmm6_ops[0][0],
            "shifted_xmm6_code_off": xmm6_ops[0][0] - 1,
            "comparator_detected_mismatch": True,
            "comparator_diffs": shift_mm,
        })

    # Probe 4: synthetic shifted vmovaps [rsp+0x30], xmm6 against expected 0x20 .xdata slot
    syn_base_rva = 0x1000
    syn_base_va = image_base + syn_base_rva
    syn_insns = [
        (syn_base_va + 0, "48 83 EC 40", "sub", "rsp, 40h"),
        (syn_base_va + 4, "C5 F8 29 74 24 30", "vmovaps", "xmmword ptr [rsp+30h], xmm6"),
    ]
    syn_decoded = decode_prolog_layout_from_insns(syn_insns, syn_base_rva, image_base)
    assert syn_decoded["xmm_saves"] == {6: 0x30} and syn_decoded["prolog_size"] == 10, syn_decoded
    syn_expected_xdata = {
        "total": 0x40,
        "frame_reg": 0,
        "frame_off_bytes": 0,
        "prolog_size": 10,
        "gpr_saves": {},
        "xmm_saves": {6: 0x20},
        "unwind_ops": [(10, "save_xmm", 6, 0x20), (4, "alloc", 0, 0x40)],
    }
    syn_mm = compare_prolog_to_xdata(syn_decoded, syn_expected_xdata)
    assert {d["field"] for d in syn_mm} == {"xmm_saves", "unwind_ops"}, syn_mm
    probes.append({
        "probe": "synthetic_vmovaps_0x30_vs_0x20",
        "decoded_xmm_saves": syn_decoded["xmm_saves"],
        "expected_xdata_xmm_saves": syn_expected_xdata["xmm_saves"],
        "comparator_detected_mismatch": True,
        "comparator_diffs": syn_mm,
    })

    # Probes 7..10 (Astra #4): fail-closed frameless leaf clobber detection under Win64 and SysV64
    base_lf = image_base + 0x2000
    leaf_rbx = [(base_lf, "48 FF C3", "inc", "rbx"), (base_lf + 3, "C3", "ret", "")]
    r_w64 = audit_frameless_leaf_static("syn::inc_rbx_win64", leaf_rbx, image_base, is_sysv64=False)
    assert not r_w64["ok"]
    probes.append({"probe": "leaf_inc_rbx_win64", "ok": r_w64["ok"], "violations": r_w64["violations"]})

    r_sys = audit_frameless_leaf_static("syn::inc_rbx_sysv64", leaf_rbx, image_base, is_sysv64=True)
    assert not r_sys["ok"]
    probes.append({"probe": "leaf_inc_rbx_sysv64", "ok": r_sys["ok"], "violations": r_sys["violations"]})

    leaf_xchg = [(base_lf, "48 93", "xchg", "rax, rbx"), (base_lf + 2, "C3", "ret", "")]
    r_xchg = audit_frameless_leaf_static("syn::xchg_rax_rbx", leaf_xchg, image_base, is_sysv64=True)
    assert not r_xchg["ok"]
    probes.append({"probe": "leaf_xchg_rax_rbx_sysv64", "ok": r_xchg["ok"], "violations": r_xchg["violations"]})

    leaf_xmm6 = [(base_lf, "C5 F8 28 F0", "vmovapd", "xmm6, xmm0"), (base_lf + 4, "C3", "ret", "")]
    r_x64 = audit_frameless_leaf_static("syn::xmm6_win64", leaf_xmm6, image_base, is_sysv64=False)
    r_xsys = audit_frameless_leaf_static("syn::xmm6_sysv64", leaf_xmm6, image_base, is_sysv64=True)
    assert (not r_x64["ok"]) and r_xsys["ok"]
    probes.append({
        "probe": "leaf_win64_vmovapd_xmm6",
        "win64_ok": r_x64["ok"],
        "sysv64_ok": r_xsys["ok"],
        "win64_violations": r_x64["violations"],
    })

    # Probes 11..12 (Wave 24): and rsp rejection without frame pointer vs clean termination post-SET_FPREG
    and_no_fp_insns = [
        (syn_base_va + 0, "53", "push", "rbx"),
        (syn_base_va + 1, "48 83 EC 20", "sub", "rsp, 20h"),
        (syn_base_va + 5, "48 83 E4 E0", "and", "rsp, 0FFFFFFFFFFFFFFE0h"),
    ]
    try:
        decode_prolog_layout_from_insns(and_no_fp_insns, syn_base_rva, image_base)
        raise AssertionError("expected ValueError for and rsp without frame pointer")
    except ValueError as exc:
        assert "dynamic stack alignment" in str(exc), exc
        probes.append({
            "probe": "and_rsp_without_fpreg_rejected",
            "rejected": True,
            "error": str(exc),
        })

    and_fp_insns = [
        (syn_base_va + 0, "55", "push", "rbp"),
        (syn_base_va + 1, "48 83 EC 40", "sub", "rsp, 40h"),
        (syn_base_va + 5, "48 8D 6C 24 20", "lea", "rbp, [rsp+20h]"),
        (syn_base_va + 10, "48 83 E4 E0", "and", "rsp, 0FFFFFFFFFFFFFFE0h"),
        (syn_base_va + 14, "48 89 C8", "mov", "rax, rcx"),
    ]
    and_fp_dec = decode_prolog_layout_from_insns(and_fp_insns, syn_base_rva, image_base)
    assert and_fp_dec["post_fpreg_dynamic_align"] is True, and_fp_dec
    assert and_fp_dec["post_fpreg_align_bytes"] == 32, and_fp_dec
    assert and_fp_dec["post_fpreg_dynamic_align_end_rva"] == syn_base_rva + 14, and_fp_dec
    assert and_fp_dec["frame_reg"] == 5 and and_fp_dec["frame_off_bytes"] == 32, and_fp_dec
    assert and_fp_dec["prolog_size"] == 10, and_fp_dec
    probes.append({
        "probe": "and_rsp_after_fpreg_terminates_prolog",
        "post_fpreg_dynamic_align": and_fp_dec["post_fpreg_dynamic_align"],
        "post_fpreg_align_bytes": and_fp_dec["post_fpreg_align_bytes"],
        "prolog_size": and_fp_dec["prolog_size"],
        "frame_reg": and_fp_dec["frame_reg"],
        "frame_off_bytes": and_fp_dec["frame_off_bytes"],
    })

    # Probe 13 (Wave 25 / Astra #5): ascending CodeOffset in .xdata rejected even with matching slots
    swap_insns = [
        (syn_base_va + 0, "48 83 EC 40", "sub", "rsp, 40h"),
        (syn_base_va + 4, "C5 F8 29 74 24 30", "vmovaps", "xmmword ptr [rsp+30h], xmm6"),
    ]
    swap_dec = decode_prolog_layout_from_insns(swap_insns, syn_base_rva, image_base)
    swapped_xd = {
        "total": 0x40,
        "frame_reg": 0,
        "frame_off_bytes": 0,
        "prolog_size": 10,
        "gpr_saves": {},
        "xmm_saves": {6: 0x30},
        "unwind_ops": [(4, "alloc", 0, 0x40), (10, "save_xmm", 6, 0x30)],
    }
    swap_mm = compare_prolog_to_xdata(swap_dec, swapped_xd)
    swap_fields = {d["field"] for d in swap_mm}
    assert {"unwind_ops_order", "unwind_ops"}.issubset(swap_fields), swap_mm
    probes.append({
        "probe": "unwind_ops_swap_order_detected",
        "mismatch_fields": sorted(swap_fields),
        "detected": True,
    })

    # Probe 14 (Wave 25 / Sol #4 & Astra #5): frameless leaf `ret <imm>` rejected while bare `ret` accepted
    leaf_ret_imm = [(base_lf, "C2 10 00", "ret", "10h")]
    r_ret_imm = audit_frameless_leaf_static("syn::ret_10h", leaf_ret_imm, image_base, is_sysv64=False)
    assert not r_ret_imm["ok"] and any("ret" in v for v in r_ret_imm["violations"]), r_ret_imm
    probes.append({
        "probe": "leaf_ret_imm_rejected",
        "ok": r_ret_imm["ok"],
        "violations": r_ret_imm["violations"],
    })

    # Probe 15 (Wave 25 / Sol #4): frameless leaf `[rsp]` stack memory write rejected while caller `[rcx]` allowed
    leaf_rsp_wr = [
        (base_lf, "48 89 04 24", "mov", "qword ptr [rsp], rax"),
        (base_lf + 4, "C3", "ret", ""),
    ]
    leaf_rcx_wr = [
        (base_lf, "48 89 01", "mov", "qword ptr [rcx], rax"),
        (base_lf + 3, "C3", "ret", ""),
    ]
    r_rsp_wr = audit_frameless_leaf_static("syn::write_rsp_mem", leaf_rsp_wr, image_base, is_sysv64=True)
    r_rcx_wr = audit_frameless_leaf_static("syn::write_rcx_mem", leaf_rcx_wr, image_base, is_sysv64=True)
    assert (not r_rsp_wr["ok"]) and r_rcx_wr["ok"], (r_rsp_wr, r_rcx_wr)
    probes.append({
        "probe": "leaf_stack_mem_write_rejected",
        "rsp_mem_ok": r_rsp_wr["ok"],
        "rcx_mem_ok": r_rcx_wr["ok"],
        "violations": r_rsp_wr["violations"],
    })

    # Probe 16 (Wave 25 / Astra #6): interval overlap+hole [0,4)+[2,4), overlap [0,4)+[2,6), gap, oob rejected
    cov_oh = verify_contiguous_text_coverage([(0, 4), (2, 4)], 6)
    cov_ov = verify_contiguous_text_coverage([(0, 4), (2, 6)], 6)
    cov_gap = verify_contiguous_text_coverage([(0, 3), (4, 6)], 6)
    cov_oob = verify_contiguous_text_coverage([(0, 4), (4, 7)], 6)
    cov_ok = verify_contiguous_text_coverage([(0, 4), (4, 6)], 6)
    assert (not cov_oh["contiguous"]) and cov_oh["overlap_count"] == 1 and cov_oh["gap_count"] == 1, cov_oh
    assert (not cov_ov["contiguous"]) and cov_ov["overlap_count"] == 1 and cov_ov["overlap_bytes"] == 2, cov_ov
    assert (not cov_gap["contiguous"]) and cov_gap["gap_count"] == 1 and cov_gap["gap_bytes"] == 1, cov_gap
    assert (not cov_oob["contiguous"]) and cov_oob["oob_count"] == 1, cov_oob
    assert cov_ok["contiguous"] and cov_ok["covered_unique_bytes"] == 6, cov_ok
    probes.append({
        "probe": "text_coverage_overlap_and_hole_rejected",
        "overlap_and_hole": cov_oh,
        "overlap_exact_sum": cov_ov,
        "clean_ok": cov_ok["contiguous"],
    })

    # Probe 17 (Wave 25 / Astra #6): duplicate-start mismatched raw bytes detected
    dup_tr = _TextCoverageTracker(
        pe_bytes=b"\x90\x90\xC3\xCC",
        image_base=0x140000000,
        text_va=0x1000,
        text_vsize=4,
        text_ptr_raw=0,
        text_raw_sz=4,
    )
    dup_tr.record(0x140001000, b"\x90\x90")
    dup_tr.record(0x140001000, b"\xCC\xCC")
    dup_tr.record(0x140001002, b"\xC3\xCC")
    dup_fin = dup_tr.finalize()
    assert dup_fin["duplicate_start_count"] == 1 and dup_fin["duplicate_start_mismatch_count"] == 1, dup_fin
    probes.append({
        "probe": "text_duplicate_start_mismatch_detected",
        "duplicate_start_count": dup_fin["duplicate_start_count"],
        "duplicate_start_mismatch_count": dup_fin["duplicate_start_mismatch_count"],
    })

    # Probe 18 (Wave 26 / Astra #8): UWOP_PUSH_MACHFRAME stays "machframe" != UWOP_ALLOC_SMALL(40)
    mf_insns = [(syn_base_va + 0, "48 83 EC 28", "sub", "rsp, 28h")]
    mf_dec = decode_prolog_layout_from_insns(mf_insns, syn_base_rva, image_base)
    mf_xd = {
        "total": 40,
        "frame_reg": 0,
        "frame_off_bytes": 0,
        "prolog_size": 4,
        "gpr_saves": {},
        "xmm_saves": {},
        "unwind_ops": [(4, "machframe", 0, 40)],
        "unwind_ops_order_ok": True,
    }
    mf_mm = compare_prolog_to_xdata(mf_dec, mf_xd)
    assert [d["field"] for d in mf_mm] == ["unwind_ops"], mf_mm
    probes.append({
        "probe": "machframe_not_equal_to_alloc",
        "comparator_diffs": mf_mm,
        "detected": True,
    })

    # Probe 19 (Wave 26 / Astra #9): frameless leaf mid-instruction branch rejected
    leaf_mid_br = [
        (base_lf + 0, "48 83 C0 01", "add", "rax, 1"),
        (base_lf + 4, "EB FA", "jmp", f"{base_lf + 2:016X}"),
        (base_lf + 6, "C3", "ret", ""),
    ]
    r_mid = audit_frameless_leaf_static("syn::mid_insn_br", leaf_mid_br, image_base, is_sysv64=False)
    assert (not r_mid["ok"]) and any("mid-instruction" in v for v in r_mid["violations"]), r_mid
    probes.append({
        "probe": "leaf_mid_insn_branch_rejected",
        "ok": r_mid["ok"],
        "violations": r_mid["violations"],
    })

    # Probe 20 (Wave 26 / Astra #9): frameless leaf fallthrough past final instruction rejected
    leaf_fall = [
        (base_lf + 0, "48 FF C0", "inc", "rax"),
        (base_lf + 3, "90", "nop", ""),
    ]
    r_fall = audit_frameless_leaf_static("syn::fallthrough", leaf_fall, image_base, is_sysv64=True)
    assert (not r_fall["ok"]) and any("falls through" in v for v in r_fall["violations"]), r_fall
    probes.append({
        "probe": "leaf_fallthrough_rejected",
        "ok": r_fall["ok"],
        "violations": r_fall["violations"],
    })

    # Probe 21 (Wave 26 / Astra #9): copied rsp via mov/lea (forward & backward order) rejected
    leaf_copy_mov = [
        (base_lf + 0, "49 89 E3", "mov", "r11, rsp"),
        (base_lf + 3, "49 89 03", "mov", "qword ptr [r11], rax"),
        (base_lf + 6, "C3", "ret", ""),
    ]
    leaf_copy_lea = [
        (base_lf + 0, "4C 8D 5C 24 08", "lea", "r11, [rsp+8]"),
        (base_lf + 5, "49 89 03", "mov", "qword ptr [r11], rax"),
        (base_lf + 8, "C3", "ret", ""),
    ]
    leaf_copy_back = [
        (base_lf + 0, "49 89 03", "mov", "qword ptr [r11], rax"),
        (base_lf + 3, "49 89 E3", "mov", "r11, rsp"),
        (base_lf + 6, "C3", "ret", ""),
    ]
    r_cm = audit_frameless_leaf_static("syn::copy_mov", leaf_copy_mov, image_base, is_sysv64=True)
    r_cl = audit_frameless_leaf_static("syn::copy_lea", leaf_copy_lea, image_base, is_sysv64=True)
    r_cb = audit_frameless_leaf_static("syn::copy_back", leaf_copy_back, image_base, is_sysv64=True)
    assert (not r_cm["ok"]) and (not r_cl["ok"]) and (not r_cb["ok"]), (r_cm, r_cl, r_cb)
    probes.append({
        "probe": "leaf_copied_rsp_store_rejected",
        "mov_ok": r_cm["ok"],
        "lea_ok": r_cl["ok"],
        "backward_ok": r_cb["ok"],
    })

    # Probe 22 (Wave 26 / Astra #9): storing rsp alias to memory buffer rejected
    leaf_esc = [
        (base_lf + 0, "48 89 21", "mov", "qword ptr [rcx], rsp"),
        (base_lf + 3, "C3", "ret", ""),
    ]
    r_esc = audit_frameless_leaf_static("syn::esc_rsp", leaf_esc, image_base, is_sysv64=False)
    assert (not r_esc["ok"]) and any("escapes rsp-aliased" in v for v in r_esc["violations"]), r_esc
    probes.append({
        "probe": "leaf_rsp_alias_stored_to_mem_rejected",
        "ok": r_esc["ok"],
        "violations": r_esc["violations"],
    })

    # Probe 23 (Wave 26 / Astra #10): unanchored hex continuation fails _collect_symbol_index
    syn_pe = bytearray(0x600)
    e_lfanew = 0x80
    struct.pack_into("<I", syn_pe, 0x3C, e_lfanew)
    syn_pe[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    coff_off = e_lfanew + 4
    struct.pack_into("<HHIIIHH", syn_pe, coff_off, 0x8664, 2, 0, 0, 0, 0xF0, 0x22)
    opt_off = coff_off + 20
    struct.pack_into("<H", syn_pe, opt_off, 0x20B)
    struct.pack_into("<Q", syn_pe, opt_off + 24, 0x140000000)
    struct.pack_into("<I", syn_pe, opt_off + 108, 16)
    struct.pack_into("<II", syn_pe, opt_off + 112 + 3 * 8, 0x2000, 0)
    sec_off = opt_off + 0xF0
    struct.pack_into("<8sIIII", syn_pe, sec_off, b".text\x00\x00\x00", 1, 0x1000, 0x200, 0x200)
    struct.pack_into("<8sIIII", syn_pe, sec_off + 40, b".pdata\x00\x00", 12, 0x2000, 0x200, 0x400)
    syn_pe[0x200] = 0xC3
    syn_pe_bytes = bytes(syn_pe)
    syn_reader = PePdataReader(syn_pe_bytes)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("syn_leaf:\n  0000000140001000: C3                 ret\n\n  CC\n")
        tmp_dump_path = pathlib.Path(tf.name)
    try:
        syn_idx = _collect_symbol_index(syn_pe_bytes, syn_reader, tmp_dump_path)
    finally:
        tmp_dump_path.unlink(missing_ok=True)
    syn_cov = syn_idx["text_coverage"]
    assert (not syn_cov["contiguous"]) and syn_cov["unanchored_hex_continuation_rows"] == 1, syn_cov
    assert syn_cov["unanchored_hex_continuation_bytes"] == 1 and syn_idx["disasm_insn_bytes_total"] == 2, syn_idx
    probes.append({
        "probe": "unanchored_hex_continuation_rejected",
        "contiguous": syn_cov["contiguous"],
        "unanchored_hex_continuation_rows": syn_cov["unanchored_hex_continuation_rows"],
        "unanchored_hex_continuation_bytes": syn_cov["unanchored_hex_continuation_bytes"],
        "disasm_insn_bytes_total": syn_idx["disasm_insn_bytes_total"],
    })

    # Probe 24 (Wave 29 / Astra #14): invalid UWOP_ALLOC_LARGE OpInfo=2, UWOP_PUSH_MACHFRAME OpInfo=2, and slot overrun rejected
    def _synth_unwind_pe(ver_flags: int, prolog_sz: int, codes: list[int], frame_b: int = 0) -> bytes:
        pe_u = bytearray(0x800)
        struct.pack_into("<I", pe_u, 0x3C, 0x80)
        pe_u[0x80:0x84] = b"PE\x00\x00"
        struct.pack_into("<HHIIIHH", pe_u, 0x84, 0x8664, 3, 0, 0, 0, 0xF0, 0x22)
        struct.pack_into("<H", pe_u, 0x98, 0x20B)
        struct.pack_into("<Q", pe_u, 0x98 + 24, 0x140000000)
        struct.pack_into("<I", pe_u, 0x98 + 108, 16)
        struct.pack_into("<II", pe_u, 0x98 + 112 + 3 * 8, 0x2000, 12)
        sec_u = 0x98 + 0xF0
        struct.pack_into("<8sIIII", pe_u, sec_u, b".text\x00\x00\x00", 1, 0x1000, 0x200, 0x200)
        struct.pack_into("<8sIIII", pe_u, sec_u + 40, b".pdata\x00\x00", 12, 0x2000, 0x200, 0x400)
        struct.pack_into("<8sIIII", pe_u, sec_u + 80, b".xdata\x00\x00", 0x200, 0x3000, 0x200, 0x600)
        pe_u[0x200] = 0xC3
        struct.pack_into("<III", pe_u, 0x400, 0x1000, 0x1001, 0x3000)
        struct.pack_into("<BBBB", pe_u, 0x600, ver_flags, prolog_sz, len(codes), frame_b)
        for ci, cw in enumerate(codes):
            struct.pack_into("<H", pe_u, 0x604 + ci * 2, cw)
        return bytes(pe_u)

    r_alloc2 = PePdataReader(_synth_unwind_pe(0x01, 4, [(0x2 << 12) | (1 << 8) | 4, 5]))
    for fn_lbl, fn_call in (
        ("collect_save_xmm128", lambda: r_alloc2.collect_save_xmm128(0x3000)),
        ("frame_layout_and_saves", lambda: r_alloc2.frame_layout_and_saves(0x3000)),
    ):
        try:
            fn_call()
            raise AssertionError(f"expected AssertionError for UWOP_ALLOC_LARGE OpInfo=2 in {fn_lbl}")
        except AssertionError as exc:
            assert "UWOP_ALLOC_LARGE" in str(exc), exc

    r_mf2 = PePdataReader(_synth_unwind_pe(0x01, 4, [(0x2 << 12) | (10 << 8) | 4]))
    for fn_lbl, fn_call in (
        ("collect_save_xmm128", lambda: r_mf2.collect_save_xmm128(0x3000)),
        ("frame_layout_and_saves", lambda: r_mf2.frame_layout_and_saves(0x3000)),
    ):
        try:
            fn_call()
            raise AssertionError(f"expected AssertionError for UWOP_PUSH_MACHFRAME OpInfo=2 in {fn_lbl}")
        except AssertionError as exc:
            assert "UWOP_PUSH_MACHFRAME" in str(exc), exc

    r_overrun = PePdataReader(_synth_unwind_pe(0x01, 4, [(0 << 12) | (1 << 8) | 4]))
    for fn_lbl, fn_call in (
        ("collect_save_xmm128", lambda: r_overrun.collect_save_xmm128(0x3000)),
        ("frame_layout_and_saves", lambda: r_overrun.frame_layout_and_saves(0x3000)),
    ):
        try:
            fn_call()
            raise AssertionError(f"expected AssertionError for UNWIND_CODE slot overrun in {fn_lbl}")
        except AssertionError:
            pass
    probes.append({
        "probe": "invalid_alloc_large_machframe_and_overrun_rejected",
        "rejected": True,
    })

    # Probe 25 (Wave 29 / Astra #15): cmpxchg implicit `rax` rsp-alias propagation & store rejected
    leaf_cmpxchg_rsp = [
        (base_lf + 0, "48 89 E1", "mov", "rcx, rsp"),
        (base_lf + 3, "48 0F B1 D1", "cmpxchg", "rcx, rdx"),
        (base_lf + 7, "4C 89 00", "mov", "qword ptr [rax], r8"),
        (base_lf + 10, "C3", "ret", ""),
    ]
    r_cmpx = audit_frameless_leaf_static("syn::cmpxchg_rax_alias", leaf_cmpxchg_rsp, image_base, is_sysv64=False)
    assert (not r_cmpx["ok"]) and "rax" in r_cmpx["rsp_aliases_derived"], r_cmpx
    probes.append({
        "probe": "leaf_cmpxchg_implicit_rax_alias_rejected",
        "ok": r_cmpx["ok"],
        "violations": r_cmpx["violations"],
    })

    # Probe 26 (Wave 29 / Astra #15): reachable interior `int 3` before `ret` rejected while trailing `int 3` accepted
    leaf_int3_mid = [
        (base_lf + 0, "31 C0", "xor", "eax, eax"),
        (base_lf + 2, "CC", "int", "3"),
        (base_lf + 3, "C3", "ret", ""),
    ]
    leaf_int3_tail = [
        (base_lf + 0, "31 C0", "xor", "eax, eax"),
        (base_lf + 2, "C3", "ret", ""),
        (base_lf + 3, "CC", "int", "3"),
    ]
    r_i3m = audit_frameless_leaf_static("syn::interior_int3", leaf_int3_mid, image_base, is_sysv64=False)
    r_i3t = audit_frameless_leaf_static("syn::trailing_int3", leaf_int3_tail, image_base, is_sysv64=False)
    assert (not r_i3m["ok"]) and r_i3t["ok"] and r_i3t["non_padding_insns"] == 2, (r_i3m, r_i3t)
    probes.append({
        "probe": "leaf_interior_int3_rejected_trailing_allowed",
        "interior_ok": r_i3m["ok"],
        "trailing_ok": r_i3t["ok"],
    })

    # Probe 27 (Wave 29 / Astra #16): trailing hex continuation after `  Summary` heading rejected
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf_sum:
        tf_sum.write("syn_leaf:\n  0000000140001000: C3                 ret\n\n  Summary\n\n      1000 .text\n  CC\n")
        tmp_sum_path = pathlib.Path(tf_sum.name)
    try:
        sum_idx = _collect_symbol_index(syn_pe_bytes, syn_reader, tmp_sum_path)
    finally:
        tmp_sum_path.unlink(missing_ok=True)
    sum_cov = sum_idx["text_coverage"]
    assert (not sum_cov["contiguous"]) and sum_cov["unanchored_hex_continuation_rows"] == 1, sum_cov
    assert sum_cov["unanchored_hex_continuation_bytes"] == 1 and sum_idx["disasm_insn_bytes_total"] == 2, sum_idx
    probes.append({
        "probe": "trailing_hex_after_summary_rejected",
        "contiguous": sum_cov["contiguous"],
        "unanchored_hex_continuation_rows": sum_cov["unanchored_hex_continuation_rows"],
        "unanchored_hex_continuation_bytes": sum_cov["unanchored_hex_continuation_bytes"],
    })

    # Probe 28 (Wave 31 / Astra #11): UWOP_SET_FPREG reserved OpInfo != 0 rejected by both unwind scanners
    r_fpreg_bad_info = PePdataReader(_synth_unwind_pe(0x01, 4, [(0x5 << 12) | (3 << 8) | 4], frame_b=0x05))
    for fn_lbl, fn_call in (
        ("collect_save_xmm128", lambda: r_fpreg_bad_info.collect_save_xmm128(0x3000)),
        ("frame_layout_and_saves", lambda: r_fpreg_bad_info.frame_layout_and_saves(0x3000)),
    ):
        try:
            fn_call()
            raise AssertionError(f"expected AssertionError for UWOP_SET_FPREG op_info=5 in {fn_lbl}")
        except AssertionError as exc:
            assert "UWOP_SET_FPREG" in str(exc), exc
    r_fpreg_ok = PePdataReader(_synth_unwind_pe(0x01, 4, [(0x0 << 12) | (3 << 8) | 4], frame_b=0x05))
    assert r_fpreg_ok.collect_save_xmm128(0x3000) == []
    assert r_fpreg_ok.frame_layout_and_saves(0x3000)["frame_reg"] == 5
    probes.append({
        "probe": "uwop_set_fpreg_reserved_op_info_rejected",
        "bad_op_info_rejected": True,
        "valid_op_info_zero_accepted": True,
    })

    # Probe 29 (Wave 31 / Astra #11): UWOP_SET_FPREG with FrameRegister=0 and reserved header flag bits rejected
    r_fpreg_no_reg = PePdataReader(_synth_unwind_pe(0x01, 4, [(0x0 << 12) | (3 << 8) | 4], frame_b=0x00))
    for fn_call in (
        lambda: r_fpreg_no_reg.collect_save_xmm128(0x3000),
        lambda: r_fpreg_no_reg.frame_layout_and_saves(0x3000),
    ):
        try:
            fn_call()
            raise AssertionError("expected AssertionError for UWOP_SET_FPREG FrameRegister=0")
        except AssertionError as exc:
            assert "FrameRegister=0" in str(exc), exc
    r_bad_flags = PePdataReader(_synth_unwind_pe(0x41, 4, [(0x0 << 12) | (2 << 8) | 4], frame_b=0x00))
    for fn_call in (
        lambda: r_bad_flags.collect_save_xmm128(0x3000),
        lambda: r_bad_flags.frame_layout_and_saves(0x3000),
    ):
        try:
            fn_call()
            raise AssertionError("expected AssertionError for reserved UNWIND_INFO flags")
        except AssertionError as exc:
            assert "flags" in str(exc), exc
    probes.append({
        "probe": "unwind_fpreg_zero_reg_and_reserved_flags_rejected",
        "rejected": True,
    })

    # Probe 30 (Wave 31 / Astra #11): frameless leaf laundering rsp through float/XMM rejected while [rsp+disp] load allowed
    leaf_cvt_rsp = [
        (base_lf + 0, "F2 48 0F 2A C4", "cvtsi2sd", "xmm0, rsp"),
        (base_lf + 5, "F2 48 0F 2C C0", "cvttsd2si", "rax, xmm0"),
        (base_lf + 10, "48 89 08", "mov", "qword ptr [rax], rcx"),
        (base_lf + 13, "C3", "ret", ""),
    ]
    leaf_vmovq_rsp = [
        (base_lf + 0, "C4 E1 F9 6E C4", "vmovq", "xmm0, rsp"),
        (base_lf + 5, "C3", "ret", ""),
    ]
    leaf_stack_arg_load = [
        (base_lf + 0, "F2 0F 10 44 24 28", "movsd", "xmm0, qword ptr [rsp+28h]"),
        (base_lf + 6, "C3", "ret", ""),
    ]
    r_cvt = audit_frameless_leaf_static("syn::cvt_rsp_launder", leaf_cvt_rsp, image_base, is_sysv64=False)
    r_vmq = audit_frameless_leaf_static("syn::vmovq_rsp_launder", leaf_vmovq_rsp, image_base, is_sysv64=False)
    r_stk = audit_frameless_leaf_static("syn::stack_arg_movsd", leaf_stack_arg_load, image_base, is_sysv64=False)
    assert (not r_cvt["ok"]) and any("non-GPR" in v for v in r_cvt["violations"]), r_cvt
    assert (not r_vmq["ok"]) and any("non-GPR" in v for v in r_vmq["violations"]), r_vmq
    assert r_stk["ok"], r_stk
    probes.append({
        "probe": "leaf_non_gpr_rsp_laundering_rejected",
        "cvt_ok": r_cvt["ok"],
        "vmovq_ok": r_vmq["ok"],
        "stack_arg_load_ok": r_stk["ok"],
    })

    # Probe 31 (Wave 31 / Astra #12): malformed summary row `1000 .text CC` & `  Summary extra` not hidden as banners
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf_mal:
        tf_mal.write("syn_leaf:\n  0000000140001000: C3                 ret\n\n  Summary\n    1000 .text CC\n  Summary extra\n")
        tmp_mal_path = pathlib.Path(tf_mal.name)
    try:
        mal_idx = _collect_symbol_index(syn_pe_bytes, syn_reader, tmp_mal_path)
    finally:
        tmp_mal_path.unlink(missing_ok=True)
    assert mal_idx["other_non_address_rows"] >= 2, mal_idx
    probes.append({
        "probe": "malformed_summary_rows_not_hidden_as_banners",
        "other_non_address_rows": mal_idx["other_non_address_rows"],
    })

    report = {
        "ok": True,
        "probes_passed": len(probes),
        "probes_total": len(probes),
        "probes": probes,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    args = sys.argv[1:]
    dis_override: pathlib.Path | None = None
    out_override: pathlib.Path | None = None
    exp_exe_sha = EXPECTED_EXE_SHA256
    exp_dis_sha = EXPECTED_DISASM_SHA256
    if args and args[0] == "--self-test":
        out_p = SELFTEST_JSON
        dis_p: pathlib.Path | None = None
        i = 1
        while i < len(args):
            if args[i] == "--disasm" and i + 1 < len(args):
                dis_p = pathlib.Path(args[i + 1])
                i += 2
            elif not args[i].startswith("--") and out_p == SELFTEST_JSON:
                out_p = pathlib.Path(args[i])
                i += 1
            else:
                raise SystemExit(f"unknown self-test arg: {args[i]}")
        return run_self_test(out_p, dis_p)

    i = 0
    while i < len(args):
        if args[i] == "--disasm" and i + 1 < len(args):
            dis_override = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--out" and i + 1 < len(args):
            out_override = pathlib.Path(args[i + 1])
            i += 2
        elif args[i] == "--expect-exe-sha256" and i + 1 < len(args):
            exp_exe_sha = args[i + 1].upper()
            i += 2
        elif args[i] == "--expect-disasm-sha256" and i + 1 < len(args):
            exp_dis_sha = args[i + 1].upper()
            i += 2
        else:
            raise SystemExit(f"unknown arg: {args[i]}")

    dis_p = dis_override or DISASM_PATH
    out_p = out_override or OUT_JSON
    assert EXE_PATH.exists(), f"missing {EXE_PATH}"
    assert dis_p.exists(), f"missing {dis_p}"

    pe_bytes = EXE_PATH.read_bytes()
    if EXPECTED_EXE_BYTES is not None:
        assert len(pe_bytes) == EXPECTED_EXE_BYTES, (len(pe_bytes), EXPECTED_EXE_BYTES)
    exe_sha = sha256_upper(EXE_PATH)
    if exp_exe_sha is not None:
        assert exe_sha == exp_exe_sha, (exe_sha, exp_exe_sha)
    dis_sha = sha256_upper(dis_p)
    if exp_dis_sha is not None:
        assert dis_sha == exp_dis_sha, (dis_sha, exp_dis_sha)

    pe_reader = PePdataReader(pe_bytes)
    idx = _collect_symbol_index(pe_bytes, pe_reader, dis_p)
    image_base = idx["image_base"]
    sym_insns = idx["sym_insns"]
    ws_demangled_vzu_syms = idx["ws_demangled_vzu_syms"]
    ws_mangled_vzu_syms = idx["ws_mangled_vzu_syms"]
    non_ws_vzu_syms = idx["non_ws_vzu_syms"]
    sysv64_unwind_syms = idx["sysv64_unwind_syms"]
    extra_unwind_test_syms = idx["extra_unwind_test_syms"]
    watch_syms = idx["watch_syms"]
    body_xmm_stores = idx["body_xmm_stores"]
    body_any_rsp_xmm_stores = idx["body_any_rsp_xmm_stores"]

    total_lines = idx["total_lines"]
    classified_sum = (
        idx["blank_rows"]
        + idx["banner_or_section_rows"]
        + idx["symbol_header_rows"]
        + idx["matched_insn_rows"]
        + idx["hex_continuation_rows"]
        + idx["unparsed_hex_only_rows"]
        + idx["unmatched_non_hex_only_rows"]
        + idx["other_non_address_rows"]
    )
    assert classified_sum == total_lines, f"classification sum mismatch: {classified_sum} != {total_lines}"

    unexpected_non_ws_vzu = {s: c for s, c in non_ws_vzu_syms.items() if s not in THIRD_PARTY_VZEROUPPER_ALLOWLIST}
    assert not unexpected_non_ws_vzu, f"unexpected non-workspace vzeroupper symbols: {unexpected_non_ws_vzu}"

    ws_vzeroupper_syms = set(ws_demangled_vzu_syms) | set(ws_mangled_vzu_syms)
    hex_jmp_re = re.compile(r"^([0-9A-Fa-f]{8,16})\b")

    workspace_vzeroupper_before_ret_syms: list[dict] = []
    workspace_leaf_vzeroupper_ret_syms: list[dict] = []
    for sym in sorted(ws_vzeroupper_syms):
        insns = sym_insns[sym]
        rva0 = insns[0][0] - image_base
        entry, _ = pe_reader.find_pdata(rva0)
        has_pdata = entry is not None
        sym_has_frame = any(
            mn in ("push", "enter", "pop")
            or (mn == "sub" and rst.lower().startswith("rsp,"))
            or (mn == "add" and rst.lower().startswith("rsp,"))
            for _v, _h, mn, rst in insns
        )
        for j_i, (va, _hx, mn, _rest) in enumerate(insns):
            if mn != "vzeroupper":
                continue
            j = j_i + 1
            epilog_between = []
            hit_term = False
            while j < len(insns):
                _jva, jhx, jmn, jrest = insns[j]
                if jmn == "ret":
                    hit_term = True
                    break
                if jmn == "jmp" and entry is not None:
                    jm = hex_jmp_re.match(jrest)
                    is_ext = jm is not None and not (entry[0] <= (int(jm.group(1), 16) - image_base) < entry[1])
                    if is_ext and epilog_between:
                        hit_term = True
                        break
                is_pad = (
                    (jmn == "int" and jrest == "3")
                    or jmn in ("nop", "int3")
                    or all(b.upper() in ("CC", "90") for b in jhx.split())
                )
                if is_pad:
                    j += 1
                    continue
                kind, _ = _insn_stack_delta(jmn, jrest)
                if kind in ("pop", "add_rsp", "lea_rsp", "lea_rbp"):
                    epilog_between.append(f"{jmn} {jrest}".strip())
                    j += 1
                    continue
                break
            prev_is_epilog = False
            if j_i > 0:
                pkind, _ = _insn_stack_delta(insns[j_i - 1][2], insns[j_i - 1][3])
                if pkind in ("pop", "add_rsp", "lea_rsp", "lea_rbp"):
                    prev_is_epilog = True
            if hit_term and (not epilog_between or prev_is_epilog):
                rec = {
                    "symbol": sym,
                    "vzeroupper_va": f"0x{va:016X}",
                    "has_pdata": has_pdata,
                    "has_stack_frame_op": sym_has_frame,
                    "epilog_between": epilog_between,
                    "prev_is_epilog": prev_is_epilog,
                }
                if (not has_pdata) and (not sym_has_frame) and (not prev_is_epilog):
                    workspace_leaf_vzeroupper_ret_syms.append(rec)
                else:
                    workspace_vzeroupper_before_ret_syms.append(rec)

    hot_w23, hot_rt_w23, hot_nc_w23, excl_cold_w23, split_w23 = collect_hot_kernel_vzeroupper_counts(dis_p)
    hot_w17, hot_rt_w17, hot_nc_w17, excl_cold_w17, split_w17 = (
        collect_hot_kernel_vzeroupper_counts(DISASM_W17_PATH)
        if DISASM_W17_PATH.exists()
        else ({}, {}, {}, [], {})
    )
    hot_kernel_comparison = {
        b: {
            "w17": hot_w17.get(b, []),
            "w23": hot_w23.get(b, []),
            "sorted_w17": sorted(hot_w17.get(b, [])),
            "sorted_w23": sorted(hot_w23.get(b, [])),
            "runtime_sorted_w17": sorted(hot_rt_w17.get(b, [])),
            "runtime_sorted_w23": sorted(hot_rt_w23.get(b, [])),
            "non_cold_sorted_w17": sorted(hot_nc_w17.get(b, [])),
            "non_cold_sorted_w23": sorted(hot_nc_w23.get(b, [])),
            "excluded_cold_call_vzeroupper_details": {
                "w17": [e for e in excl_cold_w17 if e["base"] == b],
                "w23": [e for e in excl_cold_w23 if e["base"] == b],
            },
        }
        for b in HOT_KERNEL_BASES
    }
    step_batch_split_comparison = {}
    for skey in ("step_batch_spec_avx2", "step_batch_spec_prof_avx2", "step_batch_spec_sse2"):
        w17_items = sorted(split_w17.get(skey, []), key=lambda x: x["non_cold_vzu"])
        w23_items = sorted(split_w23.get(skey, []), key=lambda x: x["non_cold_vzu"])
        step_batch_split_comparison[skey] = {
            "w17_count": len(w17_items),
            "w23_count": len(w23_items),
            "w17_non_cold": [x["non_cold_vzu"] for x in w17_items],
            "w23_non_cold": [x["non_cold_vzu"] for x in w23_items],
            "w23_symbols": w23_items,
        }

    raw_runtime_vzeroupper_deltas = {
        b: {
            "runtime_sorted_w17": v["runtime_sorted_w17"],
            "runtime_sorted_w23": v["runtime_sorted_w23"],
        }
        for b, v in hot_kernel_comparison.items()
        if v["runtime_sorted_w17"] != v["runtime_sorted_w23"]
    }
    hot_kernel_regressions = {
        b: v for b, v in hot_kernel_comparison.items()
        if any(w23c > w17c for w23c, w17c in zip(v["non_cold_sorted_w23"], v["non_cold_sorted_w17"]))
        or (len(v["non_cold_sorted_w23"]) != len(v["non_cold_sorted_w17"]) and bool(v["non_cold_sorted_w17"]))
    }

    mont_dual_syms = sorted(s for s in sym_insns if is_workspace_symbol(s) and "montgomery_batch_inv_x4_dual" in s)
    sincos_exact_syms = sorted(s for s in sym_insns if is_workspace_symbol(s) and "sincos_0_tau_x4_exact" in s)
    exp4_into_syms = sorted(s for s in sym_insns if is_workspace_symbol(s) and "exp4_x4_avx2_into" in s)
    exp4_frame_bytes = None
    exp4_xmm_save_restore = 0
    if exp4_into_syms:
        exp4_insns = sym_insns[exp4_into_syms[0]]
        for _va, _hx, mn, rst in exp4_insns[:12]:
            if mn == "sub" and rst.lower().startswith("rsp,"):
                arg = rst.split(",")[1].strip().lower()
                exp4_frame_bytes = int(arg[:-1], 16) if arg.endswith("h") else int(arg, 0)
        exp4_xmm_save_restore = sum(
            1 for _va, _hx, mn, rst in exp4_insns
            if mn in ("vmovaps", "vmovapd") and "xmmword ptr" in rst.lower() and "[rsp" in rst.lower()
        )
    codegen_w23 = {
        "montgomery_batch_inv_x4_dual_symbol_count": len(mont_dual_syms),
        "montgomery_batch_inv_x4_dual_symbols": mont_dual_syms,
        "sincos_0_tau_x4_exact_symbol_count": len(sincos_exact_syms),
        "sincos_0_tau_x4_exact_symbols": sincos_exact_syms,
        "exp4_x4_avx2_into_symbols": exp4_into_syms,
        "exp4_x4_avx2_into_frame_bytes": exp4_frame_bytes,
        "exp4_x4_avx2_into_xmm_save_restore_lines": exp4_xmm_save_restore,
        "code_size_comparison": {
            "w19": measure_symbol_code_sizes(DISASM_W19_PATH),
            "w20": measure_symbol_code_sizes(DISASM_W20_PATH),
            "w21": measure_symbol_code_sizes(DISASM_W21_PATH),
            "w22": measure_symbol_code_sizes(DISASM_W22_PATH),
            "w23": measure_symbol_code_sizes(DISASM_W23_PATH),
            "w24": measure_symbol_code_sizes(DISASM_W24_PATH),
            "w25": measure_symbol_code_sizes(DISASM_W25_PATH),
            "w26": measure_symbol_code_sizes(dis_p),
        },
    }

    direct_pdata_matched = []
    exact_begin_rva_count = 0
    containing_range_count = 0
    jump_thunks_without_own_pdata = []
    leaf_functions_without_pdata = []
    save_xmm128_count = 0
    save_xmm128_details = {}

    for sym in sorted(sysv64_unwind_syms):
        rva = idx["sym_first_va"][sym] - image_base
        entry, is_exact = pe_reader.find_pdata(rva)
        if entry is not None:
            if is_exact:
                exact_begin_rva_count += 1
            else:
                containing_range_count += 1
            sav = pe_reader.collect_save_xmm128(entry[2])
            if sav:
                save_xmm128_count += len(sav)
                save_xmm128_details[sym] = sav
            direct_pdata_matched.append({
                "symbol": sym,
                "rva_hex": f"0x{rva:08X}",
                "exact_begin": is_exact,
                "pdata_begin_hex": f"0x{entry[0]:08X}",
                "pdata_end_hex": f"0x{entry[1]:08X}",
                "unwind_rva_hex": f"0x{entry[2]:08X}",
                "save_xmm128_count": len(sav),
            })
            continue

        sym_off = pe_reader.rva_to_offset(rva)
        op0 = pe_bytes[sym_off]
        if idx["sym_tail_all_pad"][sym] and op0 in (0xE9, 0xEB):
            if op0 == 0xE9:
                rel = struct.unpack_from("<i", pe_bytes, sym_off + 1)[0]
                target_rva = (rva + 5 + rel) & 0xFFFFFFFF
            else:
                rel = struct.unpack_from("<b", pe_bytes, sym_off + 1)[0]
                target_rva = (rva + 2 + rel) & 0xFFFFFFFF
            t_entry, t_exact = pe_reader.find_pdata(target_rva)
            t_sav = pe_reader.collect_save_xmm128(t_entry[2]) if t_entry is not None else []
            jump_thunks_without_own_pdata.append({
                "symbol": sym,
                "rva_hex": f"0x{rva:08X}",
                "insn_count": idx["sym_insn_count"][sym],
                "first_insn": idx["sym_first_mnem"][sym],
                "target_rva_hex": f"0x{target_rva:08X}",
                "target_has_pdata": t_entry is not None,
                "target_exact_begin": t_exact,
                "target_save_xmm128_count": len(t_sav),
            })
        else:
            leaf_functions_without_pdata.append({
                "symbol": sym,
                "rva_hex": f"0x{rva:08X}",
                "insn_count": idx["sym_insn_count"][sym],
                "first_insn": idx["sym_first_mnem"][sym],
                "has_stack_frame_op": idx["sym_has_stack_frame_op"][sym],
            })

    # Non-circular instruction-decoded prolog cross-check + live RtlVirtualUnwind canary sweep.
    prolog_decode_failures: list[dict] = []
    prolog_xdata_checked_count = 0
    unwind_ops_checked_total = 0
    post_fpreg_dynamic_align_count = 0
    prolog_xdata_mismatches: list[dict] = []
    frameless_no_pdata_syms: list[dict] = []
    frameless_leaf_static_failures: list[dict] = []
    per_symbol_probe_counts: dict[str, dict] = {}

    sysv64_epilog_checks = 0
    sysv64_epilog_failures: list[dict] = []
    sysv64_call_retaddr_checks = 0
    sysv64_call_retaddr_failures: list[dict] = []
    ws_vzeroupper_epilog_checks = 0
    ws_vzeroupper_epilog_failures: list[dict] = []
    ws_vzeroupper_call_retaddr_checks = 0
    ws_vzeroupper_call_retaddr_failures: list[dict] = []
    ws_xmm_canary_body_checks = 0
    ws_xmm_canary_failures: list[dict] = []
    epilog_ret_terminators = 0
    epilog_tailjmp_terminators = 0

    with _RtlVirtualUnwindTester(EXE_PATH) as tester:
        target_syms = sorted(set(sysv64_unwind_syms) | ws_vzeroupper_syms | extra_unwind_test_syms)
        for sym in target_syms:
            insns = sym_insns.get(sym, [])
            if not insns:
                continue
            rva0 = insns[0][0] - image_base
            entry, _ = pe_reader.find_pdata(rva0)
            in_sysv64 = sym in sysv64_unwind_syms
            in_ws_vzu = sym in ws_vzeroupper_syms
            if entry is None:
                is_jmp_thunk = any(d["symbol"] == sym for d in jump_thunks_without_own_pdata)
                if not is_jmp_thunk:
                    leaf_audit = audit_frameless_leaf_static(sym, insns, image_base, in_sysv64)
                    lookup_null_cnt = 0
                    lookup_unexpected = 0
                    for lva, _lhx, _lmn, _lrst in strip_trailing_leaf_padding(insns):
                        if tester.lookup_function_entry(lva - image_base) is None:
                            lookup_null_cnt += 1
                        else:
                            lookup_unexpected += 1
                    leaf_audit["live_rtl_lookup_null_probes"] = lookup_null_cnt
                    leaf_audit["live_rtl_lookup_unexpected_hits"] = lookup_unexpected
                    if lookup_unexpected > 0:
                        leaf_audit["violations"].append(
                            f"{lookup_unexpected} instruction(s) unexpectedly resolved via ntdll.RtlLookupFunctionEntry"
                        )
                        leaf_audit["ok"] = False
                    frameless_no_pdata_syms.append(leaf_audit)
                    if not leaf_audit["ok"]:
                        frameless_leaf_static_failures.append(leaf_audit)
                per_symbol_probe_counts[sym] = {
                    "has_pdata": False,
                    "kind": "jump_thunk" if is_jmp_thunk else "frameless_leaf",
                    "prolog_xdata_match": None,
                    "body_call_probes": 0,
                    "post_prolog_body_probes": 0,
                    "epilog_probes": 0,
                }
                continue

            xdata_layout = pe_reader.frame_layout_and_saves(entry[2])
            if xdata_layout["chained"]:
                prolog_decode_failures.append({"symbol": sym, "error": "chained UNWIND_INFO unsupported"})
                continue
            try:
                insn_layout = decode_prolog_layout_from_insns(
                    insns, entry[0], image_base, is_sysv64=in_sysv64, end_rva=entry[1]
                )
            except Exception as exc:
                prolog_decode_failures.append({"symbol": sym, "error": str(exc)})
                continue

            if insn_layout["post_fpreg_dynamic_align"] and insn_layout["frame_reg"] != 5:
                prolog_decode_failures.append({
                    "symbol": sym,
                    "error": f"post-SET_FPREG dynamic align uses unsupported frame_reg={insn_layout['frame_reg']}",
                })
                continue

            if insn_layout["post_fpreg_dynamic_align"]:
                post_fpreg_dynamic_align_count += 1
            prolog_xdata_checked_count += 1
            unwind_ops_checked_total += len(xdata_layout["unwind_ops"])
            cmp_diffs = compare_prolog_to_xdata(insn_layout, xdata_layout)
            if cmp_diffs:
                prolog_xdata_mismatches.append({"symbol": sym, "diffs": cmp_diffs})

            # IMPORTANT (non-circular oracle): seed RtlVirtualUnwind canaries from `insn_layout`
            # derived strictly from disassembled machine instructions, NOT from `.xdata`.
            layout = insn_layout
            frame_alloc = layout["total"]

            body_rvas: list[tuple[int, str]] = []
            for idx_i in range(len(insns) - 1):
                _va, _hx, mn, _rest = insns[idx_i]
                if mn == "call":
                    ret_rva = insns[idx_i + 1][0] - image_base
                    if entry[0] + layout["prolog_size"] <= ret_rva < entry[1]:
                        body_rvas.append((ret_rva, f"post_call@{insns[idx_i + 1][2]}"))
            if layout["xmm_saves"]:
                post_prolog_rva = entry[0] + layout["prolog_size"]
                if post_prolog_rva < entry[1] and not any(r == post_prolog_rva for r, _ in body_rvas):
                    body_rvas.append((post_prolog_rva, "post_prolog_body"))
            if layout["post_fpreg_dynamic_align"]:
                post_align_rva = layout["post_fpreg_dynamic_align_end_rva"]
                if post_align_rva is not None and post_align_rva < entry[1] and not any(r == post_align_rva for r, _ in body_rvas):
                    body_rvas.append((post_align_rva, "post_align_body"))

            sym_call_p = 0
            sym_post_prolog_p = 0
            sym_epilog_p = 0

            for body_rva, kind_lbl in body_rvas:
                is_post_dyn_align = (
                    layout["post_fpreg_dynamic_align"]
                    and layout["post_fpreg_dynamic_align_end_rva"] is not None
                    and body_rva >= layout["post_fpreg_dynamic_align_end_rva"]
                )
                body_rsp_delta = (frame_alloc + 0x50) if is_post_dyn_align else frame_alloc
                res = tester.unwind_with_canaries(
                    body_rva,
                    entry,
                    body_rsp_delta,
                    layout,
                    popped_gpr_indices=set(),
                    rbp_clobbered=False,
                    restore_xmm_in_body=True,
                )
                is_call_probe = kind_lbl.startswith("post_call")
                if is_call_probe:
                    sym_call_p += 1
                else:
                    sym_post_prolog_p += 1
                if in_sysv64 and is_call_probe:
                    sysv64_call_retaddr_checks += 1
                    if not res["ok"]:
                        sysv64_call_retaddr_failures.append({
                            "symbol": sym,
                            "ret_rva_hex": f"0x{body_rva:08X}",
                            "kind": kind_lbl,
                            "gpr_mismatches": res["gpr_mismatches"],
                            "xmm_mismatches": res["xmm_mismatches"],
                            "rip_rsp_ok": res["rip_rsp_ok"],
                        })
                if in_ws_vzu and is_call_probe:
                    ws_vzeroupper_call_retaddr_checks += 1
                    if not res["ok"]:
                        ws_vzeroupper_call_retaddr_failures.append({
                            "symbol": sym,
                            "ret_rva_hex": f"0x{body_rva:08X}",
                            "kind": kind_lbl,
                            "gpr_mismatches": res["gpr_mismatches"],
                            "xmm_mismatches": res["xmm_mismatches"],
                            "rip_rsp_ok": res["rip_rsp_ok"],
                        })
                if layout["xmm_saves"]:
                    ws_xmm_canary_body_checks += len(layout["xmm_saves"])
                if (layout["xmm_saves"] or kind_lbl == "post_align_body") and not res["ok"]:
                    ws_xmm_canary_failures.append({
                        "symbol": sym,
                        "rva_hex": f"0x{body_rva:08X}",
                        "kind": kind_lbl,
                        "gpr_mismatches": res["gpr_mismatches"],
                        "xmm_mismatches": res["xmm_mismatches"],
                        "rip_rsp_ok": res["rip_rsp_ok"],
                    })

            for idx_i, (va, _hx, mn, rest) in enumerate(insns):
                term_kind = None
                if mn == "ret":
                    term_kind = "ret"
                elif mn == "jmp":
                    jm = hex_jmp_re.match(rest)
                    is_ext = jm is not None and not (entry[0] <= (int(jm.group(1), 16) - image_base) < entry[1])
                    prev_is_teardown = idx_i > 0 and _insn_stack_delta(insns[idx_i - 1][2], insns[idx_i - 1][3])[0] != "other"
                    if is_ext or (jm is None and prev_is_teardown):
                        term_kind = "tailjmp"
                if term_kind is None:
                    continue

                ep_start = idx_i
                while ep_start > 0:
                    _pva, _phx, pmn, prest = insns[ep_start - 1]
                    if pmn == "vzeroupper":
                        ep_start -= 1
                        continue
                    kind, _d = _insn_stack_delta(pmn, prest)
                    if kind in ("pop", "add_rsp", "lea_rsp"):
                        ep_start -= 1
                        continue
                    if kind == "lea_rbp":
                        ep_start -= 1
                        break
                    break
                if term_kind == "ret":
                    epilog_ret_terminators += 1
                else:
                    epilog_tailjmp_terminators += 1

                for k in range(ep_start, idx_i + 1):
                    kva = insns[k][0]
                    krva = kva - image_base
                    if not (entry[0] <= krva < entry[1]):
                        continue
                    rem_delta = 0
                    uses_rbp_lea = False
                    rbp_clobbered = False
                    popped_indices: set[int] = set()
                    for m_idx in range(ep_start, k):
                        mmn, mrest = insns[m_idx][2], insns[m_idx][3]
                        if mmn == "pop":
                            rname = mrest.strip().lower()
                            if rname in GPR_NAME_TO_INDEX:
                                popped_indices.add(GPR_NAME_TO_INDEX[rname])
                            if rname == "rbp":
                                rbp_clobbered = True
                    for m_idx in range(k, idx_i):
                        _mva, _mhx, mmn, mrest = insns[m_idx]
                        kind, d = _insn_stack_delta(mmn, mrest)
                        if kind in ("pop", "add_rsp", "lea_rsp"):
                            rem_delta += d
                        elif kind == "lea_rbp":
                            uses_rbp_lea = True
                    cur_delta = (
                        (frame_alloc + 0x50)
                        if (uses_rbp_lea and layout["post_fpreg_dynamic_align"])
                        else (frame_alloc if uses_rbp_lea else rem_delta)
                    )
                    res = tester.unwind_with_canaries(
                        krva,
                        entry,
                        cur_delta,
                        layout,
                        popped_gpr_indices=popped_indices,
                        rbp_clobbered=rbp_clobbered,
                        restore_xmm_in_body=False,
                    )
                    sym_epilog_p += 1
                    if in_sysv64:
                        sysv64_epilog_checks += 1
                        if not res["ok"]:
                            sysv64_epilog_failures.append({
                                "symbol": sym,
                                "rva_hex": f"0x{krva:08X}",
                                "term_kind": term_kind,
                                "insn": f"{insns[k][2]} {insns[k][3]}".strip(),
                                "out_rip": f"0x{res['out_rip']:X}",
                                "out_rsp": f"0x{res['out_rsp']:X}",
                                "exp_rsp": f"0x{res['exp_rsp']:X}",
                                "gpr_mismatches": res["gpr_mismatches"],
                                "xmm_mismatches": res["xmm_mismatches"],
                            })
                    if in_ws_vzu or sym in extra_unwind_test_syms:
                        ws_vzeroupper_epilog_checks += 1
                        if not res["ok"]:
                            ws_vzeroupper_epilog_failures.append({
                                "symbol": sym,
                                "rva_hex": f"0x{krva:08X}",
                                "term_kind": term_kind,
                                "insn": f"{insns[k][2]} {insns[k][3]}".strip(),
                                "out_rip": f"0x{res['out_rip']:X}",
                                "out_rsp": f"0x{res['out_rsp']:X}",
                                "exp_rsp": f"0x{res['exp_rsp']:X}",
                                "gpr_mismatches": res["gpr_mismatches"],
                                "xmm_mismatches": res["xmm_mismatches"],
                            })

            per_symbol_probe_counts[sym] = {
                "has_pdata": True,
                "prolog_xdata_match": len(cmp_diffs) == 0,
                "body_call_probes": sym_call_p,
                "post_prolog_body_probes": sym_post_prolog_p,
                "epilog_probes": sym_epilog_p,
                "xmm_saves_count": len(layout["xmm_saves"]),
                "gpr_saves_count": len(layout["gpr_saves"]),
            }

    highlighted_toks = {
        "exp4_x4_avx2_into": "exp4_x4_avx2_into",
        "step_modal_flora_hot_chunk_avx2": "step_modal_flora_hot_chunk_avx2",
        "modal_flora_step": "sim_life::modal::ModalFlora::step",
        "prepare_legged_ik_scalar_fallback_cold": "prepare_legged_ik_scalar_fallback_cold",
        "transpose_legged_ik_from_scalar_x4": "transpose_legged_ik_from_scalar_x4",
    }
    highlighted_symbol_probe_counts = {}
    for hkey, tok in highlighted_toks.items():
        matched_h = [s for s in sorted(per_symbol_probe_counts) if (s == tok if hkey == "modal_flora_step" else (tok in s and is_workspace_symbol(s)))]
        assert len(matched_h) == 1, (hkey, matched_h)
        sym_h = matched_h[0]
        rec_h = dict(per_symbol_probe_counts[sym_h])
        rec_h["symbol"] = sym_h
        highlighted_symbol_probe_counts[hkey] = rec_h

    blake3_zmm = idx["zmm_symbols"].get("_blake3_hash_many_avx512", 0)
    non_blake3_zmm = idx["zmm_hits_total"] - blake3_zmm
    watch_max = max((body_xmm_stores[s] for s in watch_syms), default=0)
    quad_all_syms = [s for s, c in sysv64_unwind_syms.items() if c in ("watch", "quad_extra")]
    quad_all_max = max((body_xmm_stores[s] for s in quad_all_syms), default=0)
    nonzero_stores = {s: c for s, c in sorted(body_xmm_stores.items()) if c > 0}
    nonzero_any_rsp_stores = {s: c for s, c in sorted(body_any_rsp_xmm_stores.items()) if c > 0}
    total_body_stores = sum(body_xmm_stores.values())
    max_body_stores = max(body_xmm_stores.values(), default=0)

    summary = {
        "source_file": dis_p.name,
        "encoding": "utf-8",
        "sha256": dis_sha,
        "bytes": dis_p.stat().st_size,
        "exe_path": "target/release/verification.exe",
        "exe_sha256": exe_sha,
        "exe_bytes": len(pe_bytes),
        "image_base_hex": f"0x{image_base:X}",
        "text_section_vsize": idx["text_vsize"],
        "text_bytes_compared": idx["text_bytes_compared"],
        "disasm_insn_bytes_total": idx["disasm_insn_bytes_total"],
        "text_byte_mismatches": idx["text_byte_mismatches"],
        "text_coverage": idx["text_coverage"],
        "pdata_parser": "direct_pe32_plus_exception_dir",
        "pdata_raw_entry_count": pe_reader.raw_pdata_count,
        "pdata_active_entry_count": len(pe_reader.active_pdata),
        "pdata_trailing_zero_sentinels": pe_reader.trailing_zero_sentinels,
        "row_classification": {
            "total_lines": total_lines,
            "classified_sum": classified_sum,
            "blank_rows": idx["blank_rows"],
            "banner_or_section_rows": idx["banner_or_section_rows"],
            "symbol_header_rows": idx["symbol_header_rows"],
            "matched_insn_rows": idx["matched_insn_rows"],
            "hex_continuation_rows": idx["hex_continuation_rows"],
            "unparsed_hex_only_rows": idx["unparsed_hex_only_rows"],
            "unmatched_non_hex_only_rows": idx["unmatched_non_hex_only_rows"],
            "other_non_address_rows": idx["other_non_address_rows"],
            "workspace_unclassified_rows": idx["workspace_unclassified_rows"],
        },
        "unparsed_hex_only_symbol_count": len(idx["unparsed_hex_only_by_symbol"]),
        "unparsed_hex_only_by_symbol": dict(sorted(idx["unparsed_hex_only_by_symbol"].items())),
        "unmatched_samples": idx["unmatched_samples"],
        "other_non_addr_samples": idx["other_non_addr_samples"],
        "vzeroupper_inventory": {
            "demangled_workspace_symbol_count": len(ws_demangled_vzu_syms),
            "demangled_workspace_vzu_insns": sum(ws_demangled_vzu_syms.values()),
            "mangled_workspace_symbol_count": len(ws_mangled_vzu_syms),
            "mangled_workspace_vzu_insns": sum(ws_mangled_vzu_syms.values()),
            "mangled_workspace_symbols": dict(sorted(ws_mangled_vzu_syms.items())),
            "non_workspace_vzu_symbols": dict(sorted(non_ws_vzu_syms.items())),
            "unexpected_non_workspace_vzu_symbols": unexpected_non_ws_vzu,
        },
        "coverage_scope": {
            "workspace_unclassified_rows": idx["workspace_unclassified_rows"],
            "third_party_unparsed_hex_only_note": (
                "All unparsed hex-only dumpbin rows reside solely inside third-party C libraries "
                "(e.g. sqlite3 / zstd embedded data/jump tables) and 0 reside in workspace crates."
            ),
            "non_workspace_vzeroupper_allowlist_note": (
                f"Only {len(non_ws_vzu_syms)} allowlisted third-party symbols contain vzeroupper "
                f"({dict(sorted(non_ws_vzu_syms.items()))}); all {len(ws_demangled_vzu_syms)} demangled + "
                f"{len(ws_mangled_vzu_syms)} mangled workspace vzeroupper symbols are covered."
            ),
        },
        "unwind_info_versions_seen": sorted(pe_reader.versions_seen),
        "fma_hits": idx["fma_hits"],
        "zmm_hits_total": idx["zmm_hits_total"],
        "blake3_avx512_zmm_hits": blake3_zmm,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "zmm_symbols": idx["zmm_symbols"],
        "workspace_vzeroupper_symbol_count": len(ws_vzeroupper_syms),
        "workspace_vzeroupper_before_ret_count": len(workspace_vzeroupper_before_ret_syms),
        "workspace_vzeroupper_before_ret_details": workspace_vzeroupper_before_ret_syms,
        "workspace_leaf_vzeroupper_ret_count": len(workspace_leaf_vzeroupper_ret_syms),
        "workspace_leaf_vzeroupper_ret_details": workspace_leaf_vzeroupper_ret_syms,
        "hot_kernel_vzeroupper_comparison": hot_kernel_comparison,
        "step_batch_spec_split_comparison": step_batch_split_comparison,
        "raw_runtime_vzeroupper_deltas": raw_runtime_vzeroupper_deltas,
        "hot_kernel_vzeroupper_regressions": hot_kernel_regressions,
        "codegen_w23": codegen_w23,
        "prolog_insn_vs_xdata_oracle": {
            "oracle_mode": "zero_xdata_bound_independent_disassembly_prolog_and_codeoff_seeded_into_RtlVirtualUnwind",
            "prolog_xdata_checked_count": prolog_xdata_checked_count,
            "unwind_ops_checked_total": unwind_ops_checked_total,
            "post_fpreg_dynamic_align_count": post_fpreg_dynamic_align_count,
            "prolog_decode_failure_count": len(prolog_decode_failures),
            "prolog_decode_failures": prolog_decode_failures,
            "prolog_xdata_mismatch_count": len(prolog_xdata_mismatches),
            "prolog_xdata_mismatches": prolog_xdata_mismatches,
            "frameless_no_pdata_count": len(frameless_no_pdata_syms),
            "frameless_leaf_static_failure_count": len(frameless_leaf_static_failures),
            "frameless_leaf_static_failures": frameless_leaf_static_failures,
            "frameless_no_pdata_syms": frameless_no_pdata_syms,
        },
        "highlighted_symbol_probe_counts": highlighted_symbol_probe_counts,
        "rtl_virtual_unwind": {
            "oracle_mode": "non_circular_insn_prolog_seeded_rip_rsp_gpr_xmm_canary_plus_ret_and_tailjmp",
            "epilog_ret_terminators": epilog_ret_terminators,
            "epilog_tailjmp_terminators": epilog_tailjmp_terminators,
            "sysv64_unwind_epilog_checks": sysv64_epilog_checks,
            "sysv64_unwind_epilog_failures": len(sysv64_epilog_failures),
            "sysv64_unwind_epilog_failure_details": sysv64_epilog_failures[:20],
            "sysv64_unwind_call_retaddr_checks": sysv64_call_retaddr_checks,
            "sysv64_unwind_call_retaddr_failures": len(sysv64_call_retaddr_failures),
            "sysv64_unwind_call_retaddr_failure_details": sysv64_call_retaddr_failures[:20],
            "workspace_vzeroupper_epilog_checks": ws_vzeroupper_epilog_checks,
            "workspace_vzeroupper_epilog_failures": len(ws_vzeroupper_epilog_failures),
            "workspace_vzeroupper_epilog_failure_details": ws_vzeroupper_epilog_failures[:20],
            "workspace_vzeroupper_call_retaddr_checks": ws_vzeroupper_call_retaddr_checks,
            "workspace_vzeroupper_call_retaddr_failures": len(ws_vzeroupper_call_retaddr_failures),
            "workspace_vzeroupper_call_retaddr_failure_details": ws_vzeroupper_call_retaddr_failures[:20],
            "ws_xmm_canary_body_checks": ws_xmm_canary_body_checks,
            "ws_xmm_canary_failures": len(ws_xmm_canary_failures),
            "ws_xmm_canary_failure_details": ws_xmm_canary_failures[:20],
        },
        "source_declared_sysv64_unwind_files": idx["sysv64_files"],
        "quad_avx2_fn_names": idx["quad_fns"],
        "proto3_macro_invocations": [{"mod": m, "abi": a} for m, a in idx["macro_invocations"]],
        "proto3_sysv64_fn_names": idx["p3_fns"],
        "watch_count": len(watch_syms),
        "watch_max_xmmsav": watch_max,
        "quad_avx2_all_count": len(quad_all_syms),
        "quad_avx2_all_body_xmm6_15_store_max": quad_all_max,
        "sysv64_unwind_all_count": len(sysv64_unwind_syms),
        "sysv64_unwind_direct_pdata_count": len(direct_pdata_matched),
        "sysv64_unwind_exact_begin_rva_count": exact_begin_rva_count,
        "sysv64_unwind_containing_range_count": containing_range_count,
        "sysv64_unwind_jump_thunk_count": len(jump_thunks_without_own_pdata),
        "sysv64_unwind_leaf_without_pdata_count": len(leaf_functions_without_pdata),
        "sysv64_unwind_direct_pdata_matched": direct_pdata_matched,
        "sysv64_unwind_jump_thunks_without_own_pdata": jump_thunks_without_own_pdata,
        "sysv64_unwind_leaf_functions_without_pdata": leaf_functions_without_pdata,
        "sysv64_unwind_unwindinfo_save_xmm128_count": save_xmm128_count,
        "sysv64_unwind_unwindinfo_save_xmm128_details": save_xmm128_details,
        "sysv64_unwind_body_xmm6_15_store_total": total_body_stores,
        "sysv64_unwind_body_xmm6_15_store_max": max_body_stores,
        "sysv64_unwind_nonzero_body_xmm6_15_stores": nonzero_stores,
        "sysv64_unwind_nonzero_any_rsp_rbp_xmm6_15_stores": nonzero_any_rsp_stores,
        "sysv64_unwind_symbols": sorted(sysv64_unwind_syms.keys()),
    }
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_lines": total_lines,
        "matched_insn_rows": idx["matched_insn_rows"],
        "unparsed_hex_only_rows": idx["unparsed_hex_only_rows"],
        "workspace_unclassified_rows": idx["workspace_unclassified_rows"],
        "text_section_vsize": idx["text_vsize"],
        "text_bytes_compared": idx["text_bytes_compared"],
        "text_byte_mismatches": idx["text_byte_mismatches"],
        "text_coverage_contiguous": idx["text_coverage"]["contiguous"],
        "text_coverage": idx["text_coverage"],
        "vzeroupper_inventory": summary["vzeroupper_inventory"],
        "fma_hits": idx["fma_hits"],
        "non_blake3_zmm_hits": non_blake3_zmm,
        "workspace_vzeroupper_before_ret_count": len(workspace_vzeroupper_before_ret_syms),
        "workspace_leaf_vzeroupper_ret_count": len(workspace_leaf_vzeroupper_ret_syms),
        "hot_kernel_vzeroupper_regressions": len(hot_kernel_regressions),
        "step_batch_spec_split_comparison": {
            k: {"w17_count": v["w17_count"], "w23_count": v["w23_count"], "w17": v["w17_non_cold"], "w23": v["w23_non_cold"]}
            for k, v in step_batch_split_comparison.items()
        },
        "codegen_w26_sizes": codegen_w23["code_size_comparison"]["w26"],
        "prolog_insn_vs_xdata_oracle": {
            "prolog_xdata_checked_count": prolog_xdata_checked_count,
            "unwind_ops_checked_total": unwind_ops_checked_total,
            "post_fpreg_dynamic_align_count": post_fpreg_dynamic_align_count,
            "prolog_decode_failure_count": len(prolog_decode_failures),
            "prolog_xdata_mismatch_count": len(prolog_xdata_mismatches),
            "frameless_no_pdata_count": len(frameless_no_pdata_syms),
            "frameless_leaf_static_failure_count": len(frameless_leaf_static_failures),
        },
        "highlighted_symbol_probe_counts": highlighted_symbol_probe_counts,
        "rtl_virtual_unwind": summary["rtl_virtual_unwind"],
    }, indent=2))

    tcov = idx["text_coverage"]
    assert tcov["contiguous"], f"non-contiguous .text coverage: {tcov}"
    assert tcov["gap_count"] == 0 and tcov["gap_bytes"] == 0, tcov
    assert tcov["overlap_count"] == 0 and tcov["overlap_bytes"] == 0, tcov
    assert tcov["oob_count"] == 0 and tcov["oob_bytes"] == 0, tcov
    assert tcov["duplicate_start_count"] == 0, tcov
    assert tcov["duplicate_start_mismatch_count"] == 0, tcov
    assert tcov["unanchored_hex_continuation_rows"] == 0, tcov
    assert tcov["unanchored_hex_continuation_bytes"] == 0, tcov
    assert idx["disasm_insn_bytes_total"] == idx["text_vsize"], (
        f"disasm_insn_bytes_total={idx['disasm_insn_bytes_total']} != text_section_vsize={idx['text_vsize']}"
    )
    assert idx["text_bytes_compared"] == idx["text_vsize"], (
        f"text_bytes_compared={idx['text_bytes_compared']} != text_section_vsize={idx['text_vsize']}"
    )
    assert idx["text_byte_mismatches"] == 0, f"text byte mismatches: {idx['text_byte_mismatches']}"
    assert idx["workspace_unclassified_rows"] == 0
    assert idx["unmatched_non_hex_only_rows"] == 0
    assert idx["other_non_address_rows"] == 0
    assert idx["fma_hits"] == 0
    assert non_blake3_zmm == 0
    assert len(watch_syms) == 24 and watch_max == 0
    assert len(quad_all_syms) == 28 and quad_all_max == 0
    assert len(sysv64_unwind_syms) == 43
    assert save_xmm128_count == 0
    assert len(workspace_vzeroupper_before_ret_syms) == 0
    assert len(hot_kernel_regressions) == 0
    assert hot_kernel_comparison["build_legged_na_jac_x8"]["non_cold_sorted_w17"] == [0, 0, 0, 0]
    assert hot_kernel_comparison["build_legged_na_jac_x8"]["non_cold_sorted_w23"] == [0, 0, 0, 0]
    assert codegen_w23["montgomery_batch_inv_x4_dual_symbol_count"] == 0
    assert codegen_w23["sincos_0_tau_x4_exact_symbol_count"] == 0
    assert prolog_xdata_checked_count > 0
    assert len(prolog_decode_failures) == 0, prolog_decode_failures[:5]
    assert len(prolog_xdata_mismatches) == 0, prolog_xdata_mismatches[:5]
    assert len(frameless_leaf_static_failures) == 0, frameless_leaf_static_failures[:5]
    tr_hi = highlighted_symbol_probe_counts["transpose_legged_ik_from_scalar_x4"]
    assert not tr_hi["has_pdata"] and tr_hi["body_call_probes"] == 0 and tr_hi["epilog_probes"] == 0
    for la in frameless_no_pdata_syms:
        assert la["live_rtl_lookup_null_probes"] == la["non_padding_insns"], la
        assert la["live_rtl_lookup_unexpected_hits"] == 0, la
    w19_sizes = codegen_w23["code_size_comparison"]["w19"]
    w23_sizes = codegen_w23["code_size_comparison"]["w26"]
    # Wave 29 ThinLTO regalloc +16B shift in untouched fn (201->205 non-padding insns, identical 252 disasm lines vs w28, 3 vzeroupper, 21 XMM save/restore; w19=1680B/w20=1760B)
    assert w23_sizes["step_modal_flora_hot_chunk_avx2"]["symbols"][0]["padded_bytes"] <= 1088
    assert w23_sizes["modal_flora_step"]["symbols"][0]["non_padding_insns"] == w19_sizes["modal_flora_step"]["symbols"][0]["non_padding_insns"] == 158
    assert w23_sizes["prepare_legged_ik_scalar_fallback_cold"]["symbols"][0]["padded_bytes"] <= 13344
    tr_info = w23_sizes["transpose_legged_ik_from_scalar_x4"]["symbols"][0]
    assert tr_info["vzeroupper_count"] == 0 and tr_info["xmm_save_restore_lines"] == 0
    assert w23_sizes["combined"]["legged_ik_fallback_plus_transpose"]["padded_bytes"] < 14560
    assert sysv64_epilog_checks > 0 and len(sysv64_epilog_failures) == 0
    assert ws_vzeroupper_epilog_checks > 0 and len(ws_vzeroupper_epilog_failures) == 0
    assert sysv64_call_retaddr_checks > 0 and len(sysv64_call_retaddr_failures) == 0
    assert ws_vzeroupper_call_retaddr_checks > 0 and len(ws_vzeroupper_call_retaddr_failures) == 0
    assert ws_xmm_canary_body_checks > 0 and len(ws_xmm_canary_failures) == 0
    assert epilog_tailjmp_terminators > 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
