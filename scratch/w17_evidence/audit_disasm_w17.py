import hashlib
import json
import pathlib
import re
import struct
import sys

REPO = pathlib.Path(r"C:\Users\George\.gemini\antigravity\scratch\evolution\Evolution")
SCRATCH = pathlib.Path(r"C:\Users\George\.gemini\antigravity\brain\d983f592-949f-4cbd-a00c-10cf2344e7aa\scratch")
EXE_PATH = REPO / "target" / "release" / "verification.exe"
DISASM_PATH = SCRATCH / "disasm_w17.txt"
OUT_JSON = SCRATCH / "disasm_w17_summary.json"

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


def sha256_upper(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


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
    addr_re = re.compile(r"^\s+([0-9A-Fa-f]{16}):((?: [0-9A-Fa-f]{2})+)\s+(\S+)(.*)$")
    fma_mnem_re = re.compile(r"^v?f(?:madd|msub|nmadd|nmsub)\w*$")
    zmm_re = re.compile(r"\bzmm\d+\b", re.IGNORECASE)
    xmm_store_re = re.compile(r"\bxmmword ptr \[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)
    xmm_any_store_re = re.compile(r"\[[^\]]*(?:rsp|rbp)[^\]]*\],\s*xmm(?:1[0-5]|[6-9])\b", re.IGNORECASE)

    total_address_prefixed_rows = 0
    matched_insn_rows = 0
    unmatched_non_hex_only_count = 0
    unmatched_samples: list[str] = []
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

    with DISASM_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s and not s[0].isspace() and not s.startswith("0000") and s.endswith(":"):
                current_sym = s[:-1]
                m_q = quad_hdr_re.match(current_sym)
                m_p = p3_hdr_re.match(current_sym)
                if m_q:
                    fn_name = m_q.group(1)
                    current_class = "watch" if fn_name in watch_quad_fns else "quad_extra"
                    sysv64_unwind_syms[current_sym] = current_class
                    if current_class == "watch":
                        watch_syms.append(current_sym)
                    body_xmm_stores.setdefault(current_sym, 0)
                    body_any_rsp_xmm_stores.setdefault(current_sym, 0)
                    sym_insn_count.setdefault(current_sym, 0)
                    sym_tail_all_pad.setdefault(current_sym, True)
                    sym_has_stack_frame_op.setdefault(current_sym, False)
                elif m_p:
                    current_class = "p3"
                    sysv64_unwind_syms[current_sym] = "p3"
                    body_xmm_stores.setdefault(current_sym, 0)
                    body_any_rsp_xmm_stores.setdefault(current_sym, 0)
                    sym_insn_count.setdefault(current_sym, 0)
                    sym_tail_all_pad.setdefault(current_sym, True)
                    sym_has_stack_frame_op.setdefault(current_sym, False)
                else:
                    current_class = None
                continue

            m_any = any_addr_re.match(s)
            if not m_any:
                continue
            total_address_prefixed_rows += 1

            m_addr = addr_re.match(s)
            if not m_addr:
                tail = m_any.group(2)
                if not hex_only_re.match(tail):
                    unmatched_non_hex_only_count += 1
                    if len(unmatched_samples) < 5:
                        unmatched_samples.append(s)
                continue

            matched_insn_rows += 1
            va_hex, hex_bytes_str, mnem, rest = m_addr.group(1), m_addr.group(2), m_addr.group(3), m_addr.group(4)
            if fma_mnem_re.match(mnem):
                fma_hits += 1
            z_hits = 1 if zmm_re.search(rest) else 0
            if z_hits > 0:
                zmm_hits_total += z_hits
                zmm_symbols[current_sym] = zmm_symbols.get(current_sym, 0) + z_hits

            if current_class is not None:
                va = int(va_hex, 16)
                if current_sym not in sym_first_va:
                    sym_first_va[current_sym] = va
                    sym_first_mnem[current_sym] = f"{mnem} {rest.strip()}".strip()
                sym_insn_count[current_sym] += 1
                mn_l = mnem.lower()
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

        # Check PE opcode bytes at sym_rva for single-jump thunk (`E9 rel32` or `EB rel8`) with only int3/nop padding after.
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
        "total_address_prefixed_rows": total_address_prefixed_rows,
        "matched_insn_rows": matched_insn_rows,
        "unmatched_address_prefixed_rows": total_address_prefixed_rows - matched_insn_rows,
        "unmatched_non_hex_only_count": unmatched_non_hex_only_count,
        "unmatched_samples": unmatched_samples,
        "unwind_info_versions_seen": sorted(pe_reader.versions_seen),
        "fma_hits": fma_hits,
        "zmm_hits_total": zmm_hits_total,
        "blake3_avx512_zmm_hits": blake3_zmm,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "zmm_symbols": zmm_symbols,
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
        "pdata_active_entry_count": len(pe_reader.active_pdata),
        "total_address_prefixed_rows": total_address_prefixed_rows,
        "matched_insn_rows": matched_insn_rows,
        "unmatched_address_prefixed_rows": total_address_prefixed_rows - matched_insn_rows,
        "unmatched_non_hex_only_count": unmatched_non_hex_only_count,
        "unwind_info_versions_seen": sorted(pe_reader.versions_seen),
        "fma_hits": fma_hits,
        "non_blake3_zmm_hits": non_blake3_zmm,
        "watch_count": len(watch_syms),
        "watch_max_xmmsav": watch_max,
        "quad_avx2_all_count": len(quad_all_syms),
        "quad_avx2_all_body_xmm6_15_store_max": quad_all_max,
        "sysv64_unwind_all_count": len(sysv64_unwind_syms),
        "direct_pdata_count": len(direct_pdata_matched),
        "jump_thunk_count": len(jump_thunks_without_own_pdata),
        "leaf_without_pdata_count": len(leaf_functions_without_pdata),
        "unwindinfo_save_xmm128_count": save_xmm128_count,
        "body_xmm6_15_store_total": total_body_stores,
        "body_xmm6_15_store_max": max_body_stores,
    }, indent=2))

    assert (
        len(direct_pdata_matched) + len(jump_thunks_without_own_pdata) + len(leaf_functions_without_pdata)
        == len(sysv64_unwind_syms)
    ), "disjoint partition sum mismatch"
    assert matched_insn_rows > 2_000_000, f"unexpectedly small disasm: {matched_insn_rows}"
    assert unmatched_non_hex_only_count == 0, f"unmatched non-hex-only rows: {unmatched_samples}"
    assert fma_hits == 0, f"FMA hits detected: {fma_hits}"
    assert non_blake3_zmm == 0, f"non-blake3 ZMM hits: {non_blake3_zmm}"
    assert len(watch_syms) == 24 and watch_max == 0, (len(watch_syms), watch_max)
    assert len(quad_all_syms) == 28 and quad_all_max == 0, (len(quad_all_syms), quad_all_max)
    assert len(sysv64_unwind_syms) == 43, f"expected 43 sysv64-unwind symbols, got {len(sysv64_unwind_syms)}"
    assert save_xmm128_count == 0, f"SAVE_XMM128 detected in UNWINDINFO: {save_xmm128_details}"
    assert all(t["target_has_pdata"] and t["target_save_xmm128_count"] == 0 for t in jump_thunks_without_own_pdata), (
        f"jump thunk target missing pdata or has SAVE_XMM128: {jump_thunks_without_own_pdata}"
    )
    assert all(not lf["has_stack_frame_op"] for lf in leaf_functions_without_pdata), (
        f"stack-frame ops detected in leaf functions without pdata: {leaf_functions_without_pdata}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
