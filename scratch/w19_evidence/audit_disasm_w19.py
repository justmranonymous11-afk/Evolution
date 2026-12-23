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
DISASM_PATH = SCRATCH / "disasm_w19.txt"
OUT_JSON = SCRATCH / "disasm_w19_summary.json"

UNW_FLAG_CHAININFO = 0x04
_UWOP_BASE_SLOTS = {
    0: 1,  # UWOP_PUSH_NONVOL
    2: 1,  # UWOP_ALLOC_SMALL
    3: 1,  # UWOP_SET_FPREG
    4: 2,  # UWOP_SAVE_NONVOL
    5: 3,  # UWOP_SAVE_NONVOL_FAR
    8: 2,  # UWOP_SAVE_XMM128
    9: 3,  # UWOP_SAVE_XMM128_FAR
    10: 1,  # UWOP_PUSH_MACHFRAME
}

WORKSPACE_PREFIXES = (
    "protocol::",
    "sim_world::",
    "sim_geo::",
    "sim_life::",
    "sim_patho::",
    "world_server::",
    "verification::",
)

HOT_KERNEL_BASES = [
    "step_batch_spec",
    "step_legged_3d_oct_impl_avx2",
    "step_legged_sweeps_x8_const",
    "step_legged_contacts_sweep_x8",
    "step_legged_na_sweep_x8",
    "build_legged_na_jac_x8",
]


def sha256_upper(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def is_workspace_symbol(sym: str) -> bool:
    return sym.startswith(WORKSPACE_PREFIXES)


def normalize_base_symbol(sym: str) -> str:
    no_hash = re.sub(r"::h[0-9a-f]{16}$", "", sym)
    return re.sub(r"<.*>$", "", no_hash)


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

    def frame_layout_from_unwind(self, unwind_rva: int) -> tuple[int, int, int]:
        """Return (total_stack_bytes_pushed_or_alloc, frame_reg, frame_offset_bytes) across UNWIND_INFO chain."""
        total = 0
        frame_reg = 0
        frame_off_bytes = 0
        cur_rva = unwind_rva
        visited = set()
        while True:
            assert cur_rva not in visited
            visited.add(cur_rva)
            off = self.rva_to_offset(cur_rva)
            ver_flags, _prolog, count_codes, frame_byte = struct.unpack_from("<BBBB", self.pe, off)
            version = ver_flags & 0x07
            flags = (ver_flags >> 3) & 0x1F
            freg = frame_byte & 0x0F
            foff = ((frame_byte >> 4) & 0x0F) * 16
            if freg != 0 and frame_reg == 0:
                frame_reg = freg
                frame_off_bytes = foff
            idx = 0
            while idx < count_codes:
                _code_off, op_byte = struct.unpack_from("<BB", self.pe, off + 4 + idx * 2)
                op = op_byte & 0x0F
                op_info = (op_byte >> 4) & 0x0F
                if op == 0:  # UWOP_PUSH_NONVOL
                    total += 8
                    slots = 1
                elif op == 1:  # UWOP_ALLOC_LARGE
                    if op_info == 0:
                        alloc = struct.unpack_from("<H", self.pe, off + 4 + (idx + 1) * 2)[0] * 8
                        slots = 2
                    else:
                        alloc = struct.unpack_from("<I", self.pe, off + 4 + (idx + 1) * 2)[0]
                        slots = 3
                    total += alloc
                elif op == 2:  # UWOP_ALLOC_SMALL
                    total += op_info * 8 + 8
                    slots = 1
                elif op == 3:  # UWOP_SET_FPREG
                    slots = 1
                elif op in (4, 8):
                    slots = 2
                elif op in (5, 9):
                    slots = 3
                elif op == 6:
                    slots = 1 if version == 2 else 2
                elif op == 10:
                    total += 40 if op_info == 0 else 48
                    slots = 1
                else:
                    raise AssertionError(f"unsupported op={op}")
                idx += slots
            if flags & UNW_FLAG_CHAININFO:
                aligned = (count_codes + 1) & ~1
                _cb, _ce, cu = struct.unpack_from("<III", self.pe, off + 4 + aligned * 2)
                cur_rva = cu
            else:
                break
        return total, frame_reg, frame_off_bytes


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
    REG_OFFSETS = {
        "rax": 0x78, "rcx": 0x80, "rdx": 0x88, "rbx": 0x90,
        "rsp": 0x98, "rbp": 0xA0, "rsi": 0xA8, "rdi": 0xB0,
        "r8": 0xB8, "r9": 0xC0, "r10": 0xC8, "r11": 0xD0,
        "r12": 0xD8, "r13": 0xE0, "r14": 0xE8, "r15": 0xF0,
    }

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

    def unwind_at(
        self,
        rva: int,
        entry: tuple[int, int, int],
        cur_rsp_delta_from_ret: int,
        frame_alloc: int,
        frame_reg: int,
        frame_off_bytes: int,
        rbp_clobbered: bool = False,
    ) -> tuple[bool, int, int, int]:
        stack_buf = (ctypes.c_ubyte * 65536)()
        stack_base = ctypes.addressof(stack_buf)
        # Align ret_slot near upper third so both negative stack_alloc and positive stack args fit
        ret_slot_addr = (stack_base + 49152) & ~0xF
        ctypes.c_uint64.from_address(ret_slot_addr).value = self.SENTINEL_RIP

        cur_rsp = ret_slot_addr - cur_rsp_delta_from_ret
        ctx_raw = (ctypes.c_ubyte * (1232 + 32))()
        ctx_addr = (ctypes.addressof(ctx_raw) + 15) & ~0xF
        ctypes.memset(ctx_addr, 0, 1232)
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RSP_OFF).value = cur_rsp
        ctypes.c_uint64.from_address(ctx_addr + self.REG_RIP_OFF).value = self.base + rva
        if frame_reg == 5:  # RBP
            # If pop rbp already ran in the epilog before control PC, RBP no longer holds our frame base
            rbp_val = 0xBADC0FFEECAFE000 if rbp_clobbered else ((ret_slot_addr - frame_alloc) + frame_off_bytes)
            ctypes.c_uint64.from_address(ctx_addr + self.REG_RBP_OFF).value = rbp_val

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
        ok = (out_rip == self.SENTINEL_RIP) and (out_rsp == ret_slot_addr + 8)
        return ok, out_rip, out_rsp, ret_slot_addr + 8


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
        # Handle e.g. `rsp,[rsp+20h]`
        m_rsp = re.match(r"^rsp,\s*\[rsp\s*\+\s*([0-9a-fA-Fx]+h?)\]$", r)
        if m_rsp:
            return ("lea_rsp", _parse_hex_imm(m_rsp.group(1)))
        return ("lea_rbp", 0)
    return ("other", 0)


VERIFIED_COLD_HELPER_SYM = "sim_life::mechanics::Mechanics::montgomery_batch_inv_x4_inplace_cold"


def collect_hot_kernel_vzeroupper_counts(
    disasm_path: pathlib.Path,
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]], list[dict]]:
    """Return (all_vzu_counts, runtime_call_vzu_counts, non_cold_vzu_counts, excluded_cold_details)."""
    addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):((?: [0-9A-Fa-f]{2})+)\s+(\S+)(.*)$")
    hex_target_re = re.compile(r"^(?:0x)?([0-9A-Fa-f]{8,16})\b")
    counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    runtime_counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    non_cold_counts: dict[str, list[int]] = {b: [] for b in HOT_KERNEL_BASES}
    excluded_cold_details: list[dict] = []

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

    with disasm_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s and not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                _flush_buf()
                current_sym = s[:-1]
                pending_first_va = True
                for b in HOT_KERNEL_BASES:
                    if f"::{b}<" in current_sym or current_sym.endswith(f"::{b}"):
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

    return counts, runtime_counts, non_cold_counts, excluded_cold_details


def main() -> int:
    assert EXE_PATH.exists(), f"missing {EXE_PATH}"
    assert DISASM_PATH.exists(), f"missing {DISASM_PATH}"

    pe_bytes = EXE_PATH.read_bytes()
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
    fma_mnem_re = re.compile(r"^v?f(?:madd|msub|nmadd|nmsub)\w*$")
    zmm_re = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
    xmm_store_re = re.compile(r"\bxmmword ptr \[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)
    xmm_any_store_re = re.compile(r"\[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)

    # Disjoint row classification summing strictly to total_lines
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

    # Track full instruction streams for sysv64-unwind symbols and any workspace symbol containing vzeroupper
    sym_insns: dict[str, list[tuple[int, str, str, str]]] = {}
    ws_vzeroupper_syms: set[str] = set()
    all_vzeroupper_ret_syms: list[dict] = []

    banner_prefixes = (
        "Microsoft (R)",
        "Copyright (C)",
        "Dump of file ",
        "File Type:",
        "  Summary",
    )
    in_summary_block = False

    with DISASM_PATH.open("r", encoding="utf-8", errors="replace") as f:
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
            if is_workspace_symbol(current_sym) and mn_l == "vzeroupper":
                ws_vzeroupper_syms.add(current_sym)
            if mn_l == "vzeroupper":
                # Also record any symbol whose instruction right before ret (ignoring non-workspace body) might be vzeroupper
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

    # Free non-target instruction lists to keep RAM small
    keep_insns_for = set(sysv64_unwind_syms) | ws_vzeroupper_syms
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

    # Check workspace vzeroupper placement around epilogs / ret
    workspace_vzeroupper_before_ret_syms: list[dict] = []
    workspace_leaf_vzeroupper_ret_syms: list[dict] = []
    for sym in sorted(ws_vzeroupper_syms):
        insns = sym_insns[sym]
        rva0 = insns[0][0] - image_base
        has_pdata = pe_reader.find_pdata(rva0)[0] is not None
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
            hit_ret = False
            while j < len(insns):
                _jva, jhx, jmn, jrest = insns[j]
                if jmn == "ret":
                    hit_ret = True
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
            if hit_ret and (not epilog_between or prev_is_epilog):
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

    # Hot-kernel vzeroupper comparison against W17 (preserving raw + verified-cold-filtered views)
    hot_w19, hot_rt_w19, hot_nc_w19, excl_cold_w19 = collect_hot_kernel_vzeroupper_counts(DISASM_PATH)
    hot_w17, hot_rt_w17, hot_nc_w17, excl_cold_w17 = (
        collect_hot_kernel_vzeroupper_counts(DISASM_W17_PATH)
        if DISASM_W17_PATH.exists()
        else ({}, {}, {}, [])
    )
    hot_kernel_comparison = {
        b: {
            "w17": hot_w17.get(b, []),
            "w19": hot_w19.get(b, []),
            "sorted_w17": sorted(hot_w17.get(b, [])),
            "sorted_w19": sorted(hot_w19.get(b, [])),
            "runtime_sorted_w17": sorted(hot_rt_w17.get(b, [])),
            "runtime_sorted_w19": sorted(hot_rt_w19.get(b, [])),
            "non_cold_sorted_w17": sorted(hot_nc_w17.get(b, [])),
            "non_cold_sorted_w19": sorted(hot_nc_w19.get(b, [])),
            "excluded_cold_call_vzeroupper_details": {
                "w17": [e for e in excl_cold_w17 if e["base"] == b],
                "w19": [e for e in excl_cold_w19 if e["base"] == b],
            },
        }
        for b in HOT_KERNEL_BASES
    }
    raw_runtime_vzeroupper_deltas = {
        b: {
            "runtime_sorted_w17": v["runtime_sorted_w17"],
            "runtime_sorted_w19": v["runtime_sorted_w19"],
        }
        for b, v in hot_kernel_comparison.items()
        if v["runtime_sorted_w17"] != v["runtime_sorted_w19"]
    }
    hot_kernel_regressions = {
        b: v for b, v in hot_kernel_comparison.items()
        if any(w19c > w17c for w19c, w17c in zip(v["non_cold_sorted_w19"], v["non_cold_sorted_w17"]))
        or (len(v["non_cold_sorted_w19"]) != len(v["non_cold_sorted_w17"]) and bool(v["non_cold_sorted_w17"]))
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
            kind, delta = _insn_stack_delta(mn, rst)
            if mn == "sub" and rst.lower().startswith("rsp,"):
                arg = rst.split(",")[1].strip().lower()
                exp4_frame_bytes = int(arg[:-1], 16) if arg.endswith("h") else int(arg, 0)
        exp4_xmm_save_restore = sum(
            1 for _va, _hx, mn, rst in exp4_insns
            if mn in ("vmovaps", "vmovapd") and "xmmword ptr" in rst.lower() and "[rsp" in rst.lower()
        )
    codegen_w19 = {
        "montgomery_batch_inv_x4_dual_symbol_count": len(mont_dual_syms),
        "montgomery_batch_inv_x4_dual_symbols": mont_dual_syms,
        "sincos_0_tau_x4_exact_symbol_count": len(sincos_exact_syms),
        "sincos_0_tau_x4_exact_symbols": sincos_exact_syms,
        "exp4_x4_avx2_into_symbols": exp4_into_syms,
        "exp4_x4_avx2_into_frame_bytes": exp4_frame_bytes,
        "exp4_x4_avx2_into_xmm_save_restore_lines": exp4_xmm_save_restore,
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

    # Live RtlVirtualUnwind sweep across all sysv64-unwind & workspace vzeroupper symbols with .pdata
    sysv64_epilog_checks = 0
    sysv64_epilog_failures: list[dict] = []
    sysv64_call_retaddr_checks = 0
    sysv64_call_retaddr_failures: list[dict] = []
    ws_vzeroupper_epilog_checks = 0
    ws_vzeroupper_epilog_failures: list[dict] = []

    with _RtlVirtualUnwindTester(EXE_PATH) as tester:
        target_syms = sorted(set(sysv64_unwind_syms) | ws_vzeroupper_syms)
        for sym in target_syms:
            insns = sym_insns.get(sym, [])
            if not insns:
                continue
            rva0 = insns[0][0] - image_base
            entry, _ = pe_reader.find_pdata(rva0)
            if entry is None:
                continue
            frame_alloc, frame_reg, frame_off_bytes = pe_reader.frame_layout_from_unwind(entry[2])
            in_sysv64 = sym in sysv64_unwind_syms
            in_ws_vzu = sym in ws_vzeroupper_syms

            # 1. Sweep post-call return addresses inside body of sysv64-unwind symbols
            if in_sysv64:
                for idx in range(len(insns) - 1):
                    _va, _hx, mn, _rest = insns[idx]
                    if mn == "call":
                        ret_va = insns[idx + 1][0]
                        ret_rva = ret_va - image_base
                        # Check if inside this entry and not already inside an epilog
                        if entry[0] <= ret_rva < entry[1]:
                            sysv64_call_retaddr_checks += 1
                            ok, out_rip, out_rsp, exp_rsp = tester.unwind_at(
                                ret_rva, entry, frame_alloc, frame_alloc, frame_reg, frame_off_bytes
                            )
                            if not ok:
                                sysv64_call_retaddr_failures.append({
                                    "symbol": sym,
                                    "ret_rva_hex": f"0x{ret_rva:08X}",
                                    "out_rip": f"0x{out_rip:X}",
                                    "out_rsp": f"0x{out_rsp:X}",
                                    "exp_rsp": f"0x{exp_rsp:X}",
                                })

            # 2. Sweep every instruction of every epilog (including any stray vzeroupper inside epilog)
            for idx, (va, _hx, mn, _rest) in enumerate(insns):
                if mn != "ret":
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
                # Walk forward from ep_start..=idx computing exact remaining rsp delta to ret
                for k in range(ep_start, idx + 1):
                    kva = insns[k][0]
                    krva = kva - image_base
                    if not (entry[0] <= krva < entry[1]):
                        continue
                    rem_delta = 0
                    uses_rbp_lea = False
                    rbp_clobbered = False
                    for m_idx in range(ep_start, k):
                        mmn, mrest = insns[m_idx][2], insns[m_idx][3]
                        if mmn == "pop" and mrest.strip().lower() == "rbp":
                            rbp_clobbered = True
                    for m_idx in range(k, idx):
                        _mva, _mhx, mmn, mrest = insns[m_idx]
                        kind, d = _insn_stack_delta(mmn, mrest)
                        if kind in ("pop", "add_rsp", "lea_rsp"):
                            rem_delta += d
                        elif kind == "lea_rbp":
                            uses_rbp_lea = True
                    cur_delta = frame_alloc if uses_rbp_lea else rem_delta
                    ok, out_rip, out_rsp, exp_rsp = tester.unwind_at(
                        krva,
                        entry,
                        cur_delta,
                        frame_alloc,
                        frame_reg,
                        frame_off_bytes,
                        rbp_clobbered=rbp_clobbered,
                    )
                    if in_sysv64:
                        sysv64_epilog_checks += 1
                        if not ok:
                            sysv64_epilog_failures.append({
                                "symbol": sym,
                                "rva_hex": f"0x{krva:08X}",
                                "insn": f"{insns[k][2]} {insns[k][3]}".strip(),
                                "out_rip": f"0x{out_rip:X}",
                                "out_rsp": f"0x{out_rsp:X}",
                                "exp_rsp": f"0x{exp_rsp:X}",
                            })
                    if in_ws_vzu:
                        ws_vzeroupper_epilog_checks += 1
                        if not ok:
                            ws_vzeroupper_epilog_failures.append({
                                "symbol": sym,
                                "rva_hex": f"0x{krva:08X}",
                                "insn": f"{insns[k][2]} {insns[k][3]}".strip(),
                                "out_rip": f"0x{out_rip:X}",
                                "out_rsp": f"0x{out_rsp:X}",
                                "exp_rsp": f"0x{exp_rsp:X}",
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

    frozen_memchr_vzu_ret = sorted({
        entry["sym"]
        for entry in all_vzeroupper_ret_syms
        if not is_workspace_symbol(entry["sym"]) and "memchr" in entry["sym"]
    })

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
        "coverage_scope": {
            "workspace_unclassified_rows": workspace_unclassified_rows,
            "third_party_unparsed_hex_only_note": (
                "All unparsed hex-only dumpbin rows reside solely inside third-party C libraries "
                "(e.g. sqlite3 / zstd embedded data/jump tables) and 0 reside in workspace crates."
            ),
            "frozen_crate_memchr_note": (
                f"Third-party frozen memchr crate retains {len(frozen_memchr_vzu_ret)} leaf symbols "
                f"outside workspace scope ({frozen_memchr_vzu_ret}); workspace framed symbols have "
                f"{len(workspace_vzeroupper_before_ret_syms)} vzeroupper-before-ret / post-epilog issues, "
                f"and {len(workspace_leaf_vzeroupper_ret_syms)} zero-stack pdata-absent sysv64-unwind "
                f"leaf symbols (valid leaf [RSP] unwind)."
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
        "raw_runtime_vzeroupper_deltas": raw_runtime_vzeroupper_deltas,
        "hot_kernel_vzeroupper_regressions": hot_kernel_regressions,
        "codegen_w19": codegen_w19,
        "rtl_virtual_unwind": {
            "sysv64_unwind_epilog_checks": sysv64_epilog_checks,
            "sysv64_unwind_epilog_failures": len(sysv64_epilog_failures),
            "sysv64_unwind_epilog_failure_details": sysv64_epilog_failures[:20],
            "sysv64_unwind_call_retaddr_checks": sysv64_call_retaddr_checks,
            "sysv64_unwind_call_retaddr_failures": len(sysv64_call_retaddr_failures),
            "sysv64_unwind_call_retaddr_failure_details": sysv64_call_retaddr_failures[:20],
            "workspace_vzeroupper_epilog_checks": ws_vzeroupper_epilog_checks,
            "workspace_vzeroupper_epilog_failures": len(ws_vzeroupper_epilog_failures),
            "workspace_vzeroupper_epilog_failure_details": ws_vzeroupper_epilog_failures[:20],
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
        "fma_hits": fma_hits,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "workspace_vzeroupper_before_ret_count": len(workspace_vzeroupper_before_ret_syms),
        "workspace_leaf_vzeroupper_ret_count": len(workspace_leaf_vzeroupper_ret_syms),
        "hot_kernel_vzeroupper_regressions": len(hot_kernel_regressions),
        "raw_runtime_vzeroupper_deltas": raw_runtime_vzeroupper_deltas,
        "codegen_w19": codegen_w19,
        "rtl_virtual_unwind": {
            "sysv64_epilog_checks": sysv64_epilog_checks,
            "sysv64_epilog_failures": len(sysv64_epilog_failures),
            "sysv64_call_retaddr_checks": sysv64_call_retaddr_checks,
            "sysv64_call_retaddr_failures": len(sysv64_call_retaddr_failures),
            "ws_vzeroupper_epilog_checks": ws_vzeroupper_epilog_checks,
            "ws_vzeroupper_epilog_failures": len(ws_vzeroupper_epilog_failures),
        },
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
    assert hot_kernel_comparison["build_legged_na_jac_x8"]["non_cold_sorted_w19"] == [0, 0, 0, 0]
    assert codegen_w19["montgomery_batch_inv_x4_dual_symbol_count"] == 0, codegen_w19
    assert codegen_w19["sincos_0_tau_x4_exact_symbol_count"] == 0, codegen_w19
    assert sysv64_epilog_checks > 0 and len(sysv64_epilog_failures) == 0, sysv64_epilog_failures[:5]
    assert ws_vzeroupper_epilog_checks > 0 and len(ws_vzeroupper_epilog_failures) == 0, ws_vzeroupper_epilog_failures[:5]
    assert sysv64_call_retaddr_checks > 0 and len(sysv64_call_retaddr_failures) == 0, sysv64_call_retaddr_failures[:5]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
