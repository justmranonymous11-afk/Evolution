import ctypes
import hashlib
import json
import pathlib
import re
import struct
import sys
from ctypes import wintypes

REPO = pathlib.Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
SCRATCH = pathlib.Path(r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch")
EXE_PATH = REPO / "target" / "release" / "verification.exe"
DISASM_W17_PATH = SCRATCH / "disasm_w17.txt"
DISASM_W19_PATH = SCRATCH / "disasm_w19.txt"
DISASM_W20_PATH = SCRATCH / "disasm_w20.txt"
DISASM_W21_PATH = SCRATCH / "disasm_w21.txt"
DISASM_PATH = SCRATCH / "disasm_w22.txt"
OUT_JSON = SCRATCH / "disasm_w22_summary.json"
EXPECTED_EXE_SHA256 = "ADB4DF9C8C24AEF57C5AA505BABDB6AAE6B2AEC1A8885555DDE01DF9EAB3647D"
EXPECTED_EXE_BYTES = 11742720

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

    def collect_save_xmm128(self, unwind_rva: int) -> list[dict]:
        hits = []
        visited = set()
        cur_rva = unwind_rva
        while True:
            assert cur_rva not in visited, f"cycle in UNWIND_INFO chain at 0x{cur_rva:X}"
            visited.add(cur_rva)
            off = self.rva_to_offset(cur_rva)
            ver_flags, _prolog, count_codes, _frame = struct.unpack_from("<BBBB", self.pe, off)
            version = ver_flags & 0x07
            flags = (ver_flags >> 3) & 0x1F
            assert version in (1, 2), f"unexpected UNWIND_INFO version {version} at 0x{cur_rva:X}"
            self.versions_seen.add(version)

            idx = 0
            while idx < count_codes:
                _code_off, op_byte = struct.unpack_from("<BB", self.pe, off + 4 + idx * 2)
                op = op_byte & 0x0F
                op_info = (op_byte >> 4) & 0x0F
                if op == 1:
                    slots = 2 if op_info == 0 else 3
                elif op == 6:
                    slots = 1 if version == 2 else 2
                elif op == 7:
                    if version == 2:
                        raise AssertionError(f"reserved UNWIND_CODE v2 op=7 at 0x{cur_rva:X}")
                    slots = 3
                elif op in _UWOP_BASE_SLOTS:
                    slots = _UWOP_BASE_SLOTS[op]
                else:
                    raise AssertionError(f"unknown UNWIND_CODE op={op} at 0x{cur_rva:X}")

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
        """Parse full UNWIND_INFO chain returning frame layout and exact saved GPR/XMM stack slots.

        Slot offsets returned in `gpr_saves` and `xmm_saves` are byte offsets above
        `(ret_slot_addr - total)` (i.e. post-prolog RSP), where `ret_slot_addr` sits at offset `total`.
        """
        nodes = []
        cur_rva = unwind_rva
        visited = set()
        while True:
            assert cur_rva not in visited
            visited.add(cur_rva)
            off = self.rva_to_offset(cur_rva)
            ver_flags, prolog_size, count_codes, frame_byte = struct.unpack_from("<BBBB", self.pe, off)
            version = ver_flags & 0x07
            flags = (ver_flags >> 3) & 0x1F
            freg = frame_byte & 0x0F
            foff = ((frame_byte >> 4) & 0x0F) * 16
            ops = []
            idx = 0
            while idx < count_codes:
                _code_off, op_byte = struct.unpack_from("<BB", self.pe, off + 4 + idx * 2)
                op = op_byte & 0x0F
                op_info = (op_byte >> 4) & 0x0F
                if op == 0:  # UWOP_PUSH_NONVOL
                    ops.append(("push", op_info, 8))
                    slots = 1
                elif op == 1:  # UWOP_ALLOC_LARGE
                    if op_info == 0:
                        alloc = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 8
                        slots = 2
                    else:
                        alloc = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                        slots = 3
                    ops.append(("alloc", 0, alloc))
                elif op == 2:  # UWOP_ALLOC_SMALL
                    ops.append(("alloc", 0, op_info * 8 + 8))
                    slots = 1
                elif op == 3:  # UWOP_SET_FPREG
                    ops.append(("setfpreg", op_info, foff))
                    slots = 1
                elif op == 4:  # UWOP_SAVE_NONVOL
                    save_off = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 8
                    ops.append(("save_gpr", op_info, save_off))
                    slots = 2
                elif op == 5:  # UWOP_SAVE_NONVOL_FAR
                    save_off = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    ops.append(("save_gpr", op_info, save_off))
                    slots = 3
                elif op == 6:
                    slots = 1 if version == 2 else 2
                elif op == 7:
                    if version == 2:
                        raise AssertionError(f"reserved UNWIND_CODE v2 op=7 at 0x{cur_rva:X}")
                    slots = 3
                elif op == 8:  # UWOP_SAVE_XMM128
                    save_off = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 16
                    ops.append(("save_xmm", op_info, save_off))
                    slots = 2
                elif op == 9:  # UWOP_SAVE_XMM128_FAR
                    save_off = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                    ops.append(("save_xmm", op_info, save_off))
                    slots = 3
                elif op == 10:
                    ops.append(("alloc", 0, 40 if op_info == 0 else 48))
                    slots = 1
                else:
                    raise AssertionError(f"unsupported op={op}")
                idx += slots
            nodes.append((prolog_size, freg, foff, ops))
            if flags & UNW_FLAG_CHAININFO:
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
        for _ps, freg, foff, ops in nodes:
            node_base = cur
            if freg != 0 and frame_reg == 0:
                frame_reg = freg
                frame_off_bytes = foff
            for kind, info, val in ops:
                if kind == "alloc":
                    cur += val
                elif kind == "push":
                    gpr_saves[info] = cur
                    cur += 8
                elif kind == "save_gpr":
                    gpr_saves[info] = node_base + val
                elif kind == "save_xmm":
                    xmm_saves[info] = node_base + val
        return {
            "total": cur,
            "frame_reg": frame_reg,
            "frame_off_bytes": frame_off_bytes,
            "prolog_size": prolog_size0,
            "gpr_saves": gpr_saves,
            "xmm_saves": xmm_saves,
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
    NONVOL_GPRS = (3, 5, 6, 7, 12, 13, 14, 15)  # rbx, rbp, rsi, rdi, r12..r15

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
        ctx_raw = (ctypes.c_ubyte * (1232 + 32))()
        ctx_addr = (ctypes.addressof(ctx_raw) + 15) & ~0xF
        ctypes.memset(ctx_addr, 0, 1232)
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RSP_OFF).value = cur_rsp
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RIP_OFF).value = self.base + rva

        # Populate GPR canaries according to popped vs unpopped state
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
                    # Wait: while in body or before `pop rbp` in a frame-pointer function,
                    # RBP holds frame_base_rsp + frame_off_bytes so RtlVirtualUnwind finds EstablisherFrame!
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

        # Populate XMM6..XMM15 canaries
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
                # Epilog mode: XMMs were restored prior to epilog start, stack slots poisoned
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


def _parse_hex_imm(tok: str) -> int:
    t = tok.strip().lower()
    if t.endswith("h"):
        return int(t[:-1], 16)
    return int(t, 0)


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
    """Return (all_vzu_counts, runtime_call_vzu_counts, non_cold_vzu_counts, excluded_cold_details, step_batch_split)."""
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


def measure_symbol_code_sizes(disasm_path: pathlib.Path, pe_bytes: bytes | None = None) -> dict[str, dict]:
    """Measure non-padding insn count and padded byte span for tracked codegen symbols."""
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


def main() -> int:
    assert EXE_PATH.exists(), f"missing {EXE_PATH}"
    assert DISASM_PATH.exists(), f"missing {DISASM_PATH}"

    pe_bytes = EXE_PATH.read_bytes()
    assert len(pe_bytes) == EXPECTED_EXE_BYTES, (len(pe_bytes), EXPECTED_EXE_BYTES)
    assert sha256_upper(EXE_PATH) == EXPECTED_EXE_SHA256, (sha256_upper(EXE_PATH), EXPECTED_EXE_SHA256)
    pe_reader = PePdataReader(pe_bytes)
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
    hex_jmp_re = re.compile(r"^([0-9A-Fa-f]{8,16})\b")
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
    all_vzeroupper_ret_syms: list[dict] = []

    banner_prefixes = (
        "Microsoft (R)",
        "Copyright (C)",
        "Dump of file ",
        "File Type:",
        "  Summary",
    )
    in_summary_block = False

    with DISASM_PATH.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            total_lines += 1
            s = line.rstrip("\r\n")
            if not s.strip():
                blank_rows += 1
                continue
            if s.startswith("  Summary"):
                in_summary_block = True
                banner_or_section_rows += 1
                continue
            if in_summary_block or s.startswith(banner_prefixes) or re.match(r"^\s+[0-9A-Fa-f]{4,8}\s+\.", s):
                banner_or_section_rows += 1
                continue
            if not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                symbol_header_rows += 1
                current_sym = s[:-1]
                sym_insns.setdefault(current_sym, [])
                if is_workspace_symbol(current_sym) and any(
                    tok in current_sym
                    for tok in (
                        "exp4_x4_avx2_into",
                        "step_modal_flora_scalar_exact",
                        "step_modal_flora_cold_item",
                        "transpose_legged_ik_from_scalar_x4",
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
                    hex_continuation_rows += 1
                    continue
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
                    unparsed_hex_only_rows += 1
                    unparsed_hex_only_by_symbol[current_sym] = unparsed_hex_only_by_symbol.get(current_sym, 0) + 1
                    if is_workspace_symbol(current_sym):
                        workspace_unclassified_rows += 1
                else:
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

            if is_workspace_symbol(current_sym) or current_class is not None:
                sym_insns[current_sym].append((va, hex_bytes_str.strip(), mn_l, rest.strip()))
            if mn_l == "vzeroupper":
                if is_demangled_workspace_symbol(current_sym):
                    ws_demangled_vzu_syms[current_sym] = ws_demangled_vzu_syms.get(current_sym, 0) + 1
                elif is_mangled_workspace_symbol(current_sym):
                    ws_mangled_vzu_syms[current_sym] = ws_mangled_vzu_syms.get(current_sym, 0) + 1
                else:
                    non_ws_vzu_syms[current_sym] = non_ws_vzu_syms.get(current_sym, 0) + 1
                all_vzeroupper_ret_syms.append({"sym": current_sym, "va_hex": va_hex})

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

    ws_vzeroupper_syms = set(ws_demangled_vzu_syms) | set(ws_mangled_vzu_syms)
    keep_insns_for = set(sysv64_unwind_syms) | ws_vzeroupper_syms | extra_unwind_test_syms
    sym_insns = {k: v for k, v in sym_insns.items() if k in keep_insns_for and v}

    classified_sum = (
        blank_rows
        + banner_or_section_rows
        + symbol_header_rows
        + matched_insn_rows
        + hex_continuation_rows
        + unparsed_hex_only_rows
        + unmatched_non_hex_only_rows
        + other_non_address_rows
    )
    assert classified_sum == total_lines, f"classification sum mismatch: {classified_sum} != {total_lines}"

    unexpected_non_ws_vzu = {s: c for s, c in non_ws_vzu_syms.items() if s not in THIRD_PARTY_VZEROUPPER_ALLOWLIST}
    assert not unexpected_non_ws_vzu, f"unexpected non-workspace vzeroupper symbols: {unexpected_non_ws_vzu}"

    # Check workspace vzeroupper placement around epilogs / ret / tail-jmp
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
        for idx, (va, _hx, mn, _rest) in enumerate(insns):
            if mn != "vzeroupper":
                continue
            j = idx + 1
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
            if idx > 0:
                pkind, _ = _insn_stack_delta(insns[idx - 1][2], insns[idx - 1][3])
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

    hot_w22, hot_rt_w22, hot_nc_w22, excl_cold_w22, split_w22 = collect_hot_kernel_vzeroupper_counts(DISASM_PATH)
    hot_w17, hot_rt_w17, hot_nc_w17, excl_cold_w17, split_w17 = (
        collect_hot_kernel_vzeroupper_counts(DISASM_W17_PATH)
        if DISASM_W17_PATH.exists()
        else ({}, {}, {}, [], {})
    )
    hot_kernel_comparison = {
        b: {
            "w17": hot_w17.get(b, []),
            "w22": hot_w22.get(b, []),
            "sorted_w17": sorted(hot_w17.get(b, [])),
            "sorted_w22": sorted(hot_w22.get(b, [])),
            "runtime_sorted_w17": sorted(hot_rt_w17.get(b, [])),
            "runtime_sorted_w22": sorted(hot_rt_w22.get(b, [])),
            "non_cold_sorted_w17": sorted(hot_nc_w17.get(b, [])),
            "non_cold_sorted_w22": sorted(hot_nc_w22.get(b, [])),
            "excluded_cold_call_vzeroupper_details": {
                "w17": [e for e in excl_cold_w17 if e["base"] == b],
                "w22": [e for e in excl_cold_w22 if e["base"] == b],
            },
        }
        for b in HOT_KERNEL_BASES
    }
    step_batch_split_comparison = {}
    for skey in ("step_batch_spec_avx2", "step_batch_spec_prof_avx2", "step_batch_spec_sse2"):
        w17_items = sorted(split_w17.get(skey, []), key=lambda x: x["non_cold_vzu"])
        w22_items = sorted(split_w22.get(skey, []), key=lambda x: x["non_cold_vzu"])
        step_batch_split_comparison[skey] = {
            "w17_count": len(w17_items),
            "w22_count": len(w22_items),
            "w17_non_cold": [x["non_cold_vzu"] for x in w17_items],
            "w22_non_cold": [x["non_cold_vzu"] for x in w22_items],
            "w22_symbols": w22_items,
        }

    raw_runtime_vzeroupper_deltas = {
        b: {
            "runtime_sorted_w17": v["runtime_sorted_w17"],
            "runtime_sorted_w22": v["runtime_sorted_w22"],
        }
        for b, v in hot_kernel_comparison.items()
        if v["runtime_sorted_w17"] != v["runtime_sorted_w22"]
    }
    hot_kernel_regressions = {
        b: v for b, v in hot_kernel_comparison.items()
        if any(w22c > w17c for w22c, w17c in zip(v["non_cold_sorted_w22"], v["non_cold_sorted_w17"]))
        or (len(v["non_cold_sorted_w22"]) != len(v["non_cold_sorted_w17"]) and bool(v["non_cold_sorted_w17"]))
    }

    mont_dual_syms = sorted(
        s for s in sym_insns if is_workspace_symbol(s) and "montgomery_batch_inv_x4_dual" in s
    )
    sincos_exact_syms = sorted(
        s for s in sym_insns if is_workspace_symbol(s) and "sincos_0_tau_x4_exact" in s
    )
    exp4_into_syms = sorted(
        s for s in sym_insns if is_workspace_symbol(s) and "exp4_x4_avx2_into" in s
    )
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
    codegen_w22 = {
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
            "w22": measure_symbol_code_sizes(DISASM_PATH),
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
        rva = sym_first_va[sym] - image_base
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
        if sym_tail_all_pad[sym] and op0 in (0xE9, 0xEB):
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
                "insn_count": sym_insn_count[sym],
                "first_insn": sym_first_mnem[sym],
                "target_rva_hex": f"0x{target_rva:08X}",
                "target_has_pdata": t_entry is not None,
                "target_exact_begin": t_exact,
                "target_save_xmm128_count": len(t_sav),
            })
        else:
            leaf_functions_without_pdata.append({
                "symbol": sym,
                "rva_hex": f"0x{rva:08X}",
                "insn_count": sym_insn_count[sym],
                "first_insn": sym_first_mnem[sym],
                "has_stack_frame_op": sym_has_stack_frame_op[sym],
            })

    # Live RtlVirtualUnwind full register-canary & tail-jump sweep across all sysv64-unwind,
    # all workspace vzeroupper symbols (demangled + mangled), and extra probe targets.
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
            if entry is None:
                continue
            layout = pe_reader.frame_layout_and_saves(entry[2])
            frame_alloc = layout["total"]
            in_sysv64 = sym in sysv64_unwind_syms
            in_ws_vzu = sym in ws_vzeroupper_syms

            # 1. Body `call` return addresses (and post-prolog body point if xmm_saves present)
            body_rvas: list[tuple[int, str]] = []
            for idx in range(len(insns) - 1):
                _va, _hx, mn, _rest = insns[idx]
                if mn == "call":
                    ret_rva = insns[idx + 1][0] - image_base
                    if entry[0] + layout["prolog_size"] <= ret_rva < entry[1]:
                        body_rvas.append((ret_rva, f"post_call@{insns[idx + 1][2]}"))
            if layout["xmm_saves"]:
                # Also probe right after prolog inside body (directly validates XMM6..XMM15 unwind even for leaf/call-free)
                post_prolog_rva = entry[0] + layout["prolog_size"]
                if post_prolog_rva < entry[1] and not any(r == post_prolog_rva for r, _ in body_rvas):
                    body_rvas.append((post_prolog_rva, "post_prolog_body"))

            for body_rva, kind_lbl in body_rvas:
                res = tester.unwind_with_canaries(
                    body_rva,
                    entry,
                    frame_alloc,
                    layout,
                    popped_gpr_indices=set(),
                    rbp_clobbered=False,
                    restore_xmm_in_body=True,
                )
                is_call_probe = kind_lbl.startswith("post_call")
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
                    if not res["ok"]:
                        ws_xmm_canary_failures.append({
                            "symbol": sym,
                            "rva_hex": f"0x{body_rva:08X}",
                            "kind": kind_lbl,
                            "gpr_mismatches": res["gpr_mismatches"],
                            "xmm_mismatches": res["xmm_mismatches"],
                            "rip_rsp_ok": res["rip_rsp_ok"],
                        })

            # 2. Epilog sweep over BOTH `ret` terminators and tail-jump `jmp` terminators
            for idx, (va, _hx, mn, rest) in enumerate(insns):
                term_kind = None
                if mn == "ret":
                    term_kind = "ret"
                elif mn == "jmp":
                    jm = hex_jmp_re.match(rest)
                    is_ext = jm is not None and not (entry[0] <= (int(jm.group(1), 16) - image_base) < entry[1])
                    # Indirect jmp (`jmp rax`, etc.) is only an epilogue if preceded by stack/pop teardown
                    prev_is_teardown = idx > 0 and _insn_stack_delta(insns[idx - 1][2], insns[idx - 1][3])[0] != "other"
                    if is_ext or (jm is None and prev_is_teardown):
                        term_kind = "tailjmp"
                if term_kind is None:
                    continue

                ep_start = idx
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
                if term_kind == "tailjmp" and ep_start == idx:
                    # Standalone external jmp with zero epilogue instructions: test the jmp instruction itself if preceded cleanly
                    pass
                if term_kind == "ret":
                    epilog_ret_terminators += 1
                else:
                    epilog_tailjmp_terminators += 1

                for k in range(ep_start, idx + 1):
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
                    for m_idx in range(k, idx):
                        _mva, _mhx, mmn, mrest = insns[m_idx]
                        kind, d = _insn_stack_delta(mmn, mrest)
                        if kind in ("pop", "add_rsp", "lea_rsp"):
                            rem_delta += d
                        elif kind == "lea_rbp":
                            uses_rbp_lea = True
                    cur_delta = frame_alloc if uses_rbp_lea else rem_delta
                    res = tester.unwind_with_canaries(
                        krva,
                        entry,
                        cur_delta,
                        layout,
                        popped_gpr_indices=popped_indices,
                        rbp_clobbered=rbp_clobbered,
                        restore_xmm_in_body=False,
                    )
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

    blake3_zmm = zmm_symbols.get("_blake3_hash_many_avx512", 0)
    non_blake3_zmm = zmm_hits_total - blake3_zmm
    watch_max = max((body_xmm_stores[s] for s in watch_syms), default=0)
    quad_all_syms = [s for s, c in sysv64_unwind_syms.items() if c in ("watch", "quad_extra")]
    quad_all_max = max((body_xmm_stores[s] for s in quad_all_syms), default=0)
    nonzero_stores = {s: c for s, c in sorted(body_xmm_stores.items()) if c > 0}
    nonzero_any_rsp_stores = {s: c for s, c in sorted(body_any_rsp_xmm_stores.items()) if c > 0}
    total_body_stores = sum(body_xmm_stores.values())
    max_body_stores = max(body_xmm_stores.values(), default=0)

    summary = {
        "source_file": DISASM_PATH.name,
        "encoding": "utf-8",
        "sha256": sha256_upper(DISASM_PATH),
        "bytes": DISASM_PATH.stat().st_size,
        "exe_path": "target/release/verification.exe",
        "exe_sha256": sha256_upper(EXE_PATH),
        "exe_bytes": len(pe_bytes),
        "image_base_hex": f"0x{image_base:X}",
        "pdata_parser": "direct_pe32_plus_exception_dir",
        "pdata_raw_entry_count": pe_reader.raw_pdata_count,
        "pdata_active_entry_count": len(pe_reader.active_pdata),
        "pdata_trailing_zero_sentinels": pe_reader.trailing_zero_sentinels,
        "row_classification": {
            "total_lines": total_lines,
            "classified_sum": classified_sum,
            "blank_rows": blank_rows,
            "banner_or_section_rows": banner_or_section_rows,
            "symbol_header_rows": symbol_header_rows,
            "matched_insn_rows": matched_insn_rows,
            "hex_continuation_rows": hex_continuation_rows,
            "unparsed_hex_only_rows": unparsed_hex_only_rows,
            "unmatched_non_hex_only_rows": unmatched_non_hex_only_rows,
            "other_non_address_rows": other_non_address_rows,
            "workspace_unclassified_rows": workspace_unclassified_rows,
        },
        "unparsed_hex_only_symbol_count": len(unparsed_hex_only_by_symbol),
        "unparsed_hex_only_by_symbol": dict(sorted(unparsed_hex_only_by_symbol.items())),
        "unmatched_samples": unmatched_samples,
        "other_non_addr_samples": other_non_addr_samples,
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
            "workspace_unclassified_rows": workspace_unclassified_rows,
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
        "fma_hits": fma_hits,
        "zmm_hits_total": zmm_hits_total,
        "blake3_avx512_zmm_hits": blake3_zmm,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "zmm_symbols": zmm_symbols,
        "workspace_vzeroupper_symbol_count": len(ws_vzeroupper_syms),
        "workspace_vzeroupper_before_ret_count": len(workspace_vzeroupper_before_ret_syms),
        "workspace_vzeroupper_before_ret_details": workspace_vzeroupper_before_ret_syms,
        "workspace_leaf_vzeroupper_ret_count": len(workspace_leaf_vzeroupper_ret_syms),
        "workspace_leaf_vzeroupper_ret_details": workspace_leaf_vzeroupper_ret_syms,
        "hot_kernel_vzeroupper_comparison": hot_kernel_comparison,
        "step_batch_spec_split_comparison": step_batch_split_comparison,
        "raw_runtime_vzeroupper_deltas": raw_runtime_vzeroupper_deltas,
        "hot_kernel_vzeroupper_regressions": hot_kernel_regressions,
        "codegen_w22": codegen_w22,
        "rtl_virtual_unwind": {
            "oracle_mode": "full_rip_rsp_gpr_xmm_canary_plus_ret_and_tailjmp",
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
        "source_declared_sysv64_unwind_files": sysv64_files,
        "quad_avx2_fn_names": quad_fns,
        "proto3_macro_invocations": [{"mod": m, "abi": a} for m, a in macro_invocations],
        "proto3_sysv64_fn_names": p3_fns,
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
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "total_lines": total_lines,
        "matched_insn_rows": matched_insn_rows,
        "unparsed_hex_only_rows": unparsed_hex_only_rows,
        "workspace_unclassified_rows": workspace_unclassified_rows,
        "vzeroupper_inventory": {
            "demangled_syms": len(ws_demangled_vzu_syms),
            "demangled_insns": sum(ws_demangled_vzu_syms.values()),
            "mangled_syms": len(ws_mangled_vzu_syms),
            "mangled_insns": sum(ws_mangled_vzu_syms.values()),
            "non_ws_syms": dict(sorted(non_ws_vzu_syms.items())),
        },
        "fma_hits": fma_hits,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "workspace_vzeroupper_before_ret_count": len(workspace_vzeroupper_before_ret_syms),
        "workspace_leaf_vzeroupper_ret_count": len(workspace_leaf_vzeroupper_ret_syms),
        "hot_kernel_vzeroupper_regressions": len(hot_kernel_regressions),
        "step_batch_spec_split_comparison": {
            k: {"w17_count": v["w17_count"], "w22_count": v["w22_count"], "w17": v["w17_non_cold"], "w22": v["w22_non_cold"]}
            for k, v in step_batch_split_comparison.items()
        },
        "codegen_w22_sizes": codegen_w22["code_size_comparison"],
        "rtl_virtual_unwind": summary["rtl_virtual_unwind"],
        "watch_count": len(watch_syms),
        "watch_max_xmmsav": watch_max,
        "sysv64_unwind_all_count": len(sysv64_unwind_syms),
        "unwindinfo_save_xmm128_count": save_xmm128_count,
    }, indent=2))

    assert workspace_unclassified_rows == 0, f"workspace unclassified rows: {workspace_unclassified_rows}"
    assert unmatched_non_hex_only_rows == 0, f"unmatched non-hex rows: {unmatched_samples}"
    assert other_non_address_rows == 0, f"other non-address rows: {other_non_addr_samples}"
    assert fma_hits == 0, f"FMA hits detected: {fma_hits}"
    assert non_blake3_zmm == 0, f"non-blake3 ZMM hits: {non_blake3_zmm}"
    assert len(watch_syms) == 24 and watch_max == 0, (len(watch_syms), watch_max)
    assert len(quad_all_syms) == 28 and quad_all_max == 0, (len(quad_all_syms), quad_all_max)
    assert len(sysv64_unwind_syms) == 43, f"expected 43 sysv64-unwind symbols, got {len(sysv64_unwind_syms)}"
    assert save_xmm128_count == 0, f"SAVE_XMM128 detected in UNWINDINFO: {save_xmm128_details}"
    assert len(workspace_vzeroupper_before_ret_syms) == 0, (
        f"workspace vzeroupper-before-ret / post-epilog detected: {workspace_vzeroupper_before_ret_syms}"
    )
    assert len(hot_kernel_regressions) == 0, f"hot kernel vzeroupper regressions: {hot_kernel_regressions}"
    assert hot_kernel_comparison["build_legged_na_jac_x8"]["non_cold_sorted_w17"] == [0, 0, 0, 0]
    assert hot_kernel_comparison["build_legged_na_jac_x8"]["non_cold_sorted_w22"] == [0, 0, 0, 0]
    assert codegen_w22["montgomery_batch_inv_x4_dual_symbol_count"] == 0, codegen_w22
    assert codegen_w22["sincos_0_tau_x4_exact_symbol_count"] == 0, codegen_w22
    w19_sizes = codegen_w22["code_size_comparison"]["w19"]
    w22_sizes = codegen_w22["code_size_comparison"]["w22"]
    flora_hot_info = w22_sizes["step_modal_flora_hot_chunk_avx2"]
    assert flora_hot_info["count"] == 1, flora_hot_info
    assert flora_hot_info["symbols"][0]["padded_bytes"] == 1072 < 1680, w22_sizes
    modal_step_info = w22_sizes["modal_flora_step"]
    assert modal_step_info["count"] == 1, modal_step_info
    assert (
        modal_step_info["symbols"][0]["non_padding_insns"]
        == w19_sizes["modal_flora_step"]["symbols"][0]["non_padding_insns"]
        == 158
    ), (modal_step_info, w19_sizes["modal_flora_step"])
    flora_hot_sym = flora_hot_info["symbols"][0]["symbol"]
    modal_va_int = int(modal_step_info["symbols"][0]["first_va_hex"], 16)
    hot_call_targets = [
        int(rst.split()[0], 16)
        for _va, _hx, mn, rst in sym_insns[flora_hot_sym]
        if mn == "call" and hex_jmp_re.match(rst)
    ]
    assert modal_va_int in hot_call_targets, (hex(modal_va_int), [hex(x) for x in hot_call_targets])
    assert w22_sizes["prepare_legged_ik_scalar_fallback_cold"]["count"] == 1, w22_sizes["prepare_legged_ik_scalar_fallback_cold"]
    assert w22_sizes["prepare_legged_ik_scalar_fallback_cold"]["symbols"][0]["padded_bytes"] <= 13344, w22_sizes
    tr_info = w22_sizes["transpose_legged_ik_from_scalar_x4"]
    assert tr_info["count"] == 1, tr_info
    assert tr_info["symbols"][0]["vzeroupper_count"] == 0, tr_info
    assert tr_info["symbols"][0]["xmm_save_restore_lines"] == 0, tr_info
    assert w22_sizes["combined"]["legged_ik_fallback_plus_transpose"]["padded_bytes"] < 14560, w22_sizes["combined"]
    assert sysv64_epilog_checks > 0 and len(sysv64_epilog_failures) == 0, sysv64_epilog_failures[:5]
    assert ws_vzeroupper_epilog_checks > 0 and len(ws_vzeroupper_epilog_failures) == 0, ws_vzeroupper_epilog_failures[:5]
    assert sysv64_call_retaddr_checks > 0 and len(sysv64_call_retaddr_failures) == 0, sysv64_call_retaddr_failures[:5]
    assert ws_vzeroupper_call_retaddr_checks > 0 and len(ws_vzeroupper_call_retaddr_failures) == 0, ws_vzeroupper_call_retaddr_failures[:5]
    assert ws_xmm_canary_body_checks > 0 and len(ws_xmm_canary_failures) == 0, ws_xmm_canary_failures[:5]
    assert epilog_tailjmp_terminators > 0, "expected tail-jump epilog coverage on step_modal_flora_scalar_exact"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
