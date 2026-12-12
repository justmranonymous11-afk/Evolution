#!/usr/bin/env python3
"""Static AST/regex ban audit across all simulation crates and scripts.
Enforces Section 0.1 & 0.2 Hard Disqualifiers (zero hardcoded taxa, zero omniscience,
zero fake cataclysms, zero std transcendentals, zero unbounded recursion, zero ulimit -v)."""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIM_CRATES = ["protocol", "sim-world", "sim-geo", "sim-life", "sim-patho"]

_IDENT_TOK_RE = re.compile(r"^(?:r#)?[A-Za-z_][A-Za-z0-9_]*$")
_NON_MACRO_KW = frozenset(
    {
        "for",
        "impl",
        "where",
        "as",
        "in",
        "return",
        "break",
        "match",
        "if",
        "else",
        "loop",
        "while",
        "let",
        "mut",
        "ref",
        "const",
        "static",
        "type",
        "trait",
        "struct",
        "enum",
        "union",
        "fn",
        "pub",
        "unsafe",
        "async",
        "move",
        "dyn",
        "extern",
        "default",
        "auto",
        "self",
        "Self",
        "super",
        "crate",
    }
)


def _is_macro_bang(prev: str, prev2: str) -> bool:
    return prev == "!" and bool(_IDENT_TOK_RE.match(prev2)) and prev2 not in _NON_MACRO_KW


_GLOBAL_RULES = [
    ("banned_body_plan_enum", re.compile(r"\benum\s+(BodyPlan|Taxon|Radial|Bilateral|Medusa|Quadruped|Herbivore|Predator)\b")),
    ("banned_species_strain_shortcut", re.compile(r"\bstrain\s*==\s*species\b")),
    ("banned_controller_flags", re.compile(r"\b(is_land|is_probe|user_cue)\b")),
    ("banned_hashmap_in_sim", re.compile(r"\bHashMap\b|\bHashSet\b")),
    ("banned_thread_count_dep", re.compile(r"\bcurrent_num_threads\s*\(")),
    ("banned_magic_propulsion", re.compile(r"\bmoveTowards\b|\bfleeFrom\b|\bsend_signal\b")),
    ("banned_direct_propulsion", re.compile(r"(?:\*\s*)?\bpos\b\s*\+=\s*[^;]*\bforward(?:_dir)?\b\s*\*[^;]*\bspeed\b|\bforce\b\s*=\s*[^;]*\bforward_dir\b\s*\*[^;]*(?:\babs\s*\(|\.abs\s*\()")),
]
_GEO_ONLY_RULES = [
    ("banned_geo_mortality_shortcut", re.compile(r"\b(kill_fraction|cull|extinct|mortality_rate)\b")),
    ("banned_direct_sea_write", re.compile(r"\bself\.sea\s*=\s*(?!(?:s\b|SeaSolution::default\(\)))\S+")),
]


def strip_comments_and_tests(text: str) -> str:
    """Strip comments, string/char literals (preserving lifetimes), and individual #[cfg(test)] items."""
    n = len(text)
    out: list[str] = []
    i = 0
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append(" ")
            depth = 1
            j = i + 2
            while j + 1 < n and depth > 0:
                if text[j] == "/" and text[j + 1] == "*":
                    depth += 1
                    j += 2
                elif text[j] == "*" and text[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    if text[j] == "\n":
                        out.append("\n")
                    j += 1
            i = j
            continue
        # Raw string r#"..."#, br#"..."#, or cr#"..."#
        raw_hashes = None
        raw_start = None
        if ch == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            raw_start = i + 1
        elif ch in ("b", "c") and i + 1 < n and text[i + 1] == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            raw_start = i + 2
        if raw_start is not None:
            k = raw_start
            while k < n and text[k] == "#":
                k += 1
            if k < n and text[k] == '"':
                raw_hashes = k - raw_start
                end_tok = '"' + ("#" * raw_hashes)
                end_pos = text.find(end_tok, k + 1)
                if end_pos == -1:
                    out.append('""')
                    break
                nl = text[k + 1 : end_pos].count("\n")
                out.append('""' + ("\n" * nl))
                i = end_pos + len(end_tok)
                continue
        # Normal / byte / C string
        if ch == '"' or (ch in ("b", "c") and i + 1 < n and text[i + 1] == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))):
            j = i + (2 if ch in ("b", "c") else 1)
            nl = 0
            while j < n:
                c2 = text[j]
                if c2 == "\\":
                    if j + 1 < n and text[j + 1] == "\n":
                        nl += 1
                    j += 2
                    continue
                if c2 == "\n":
                    nl += 1
                if c2 == '"':
                    j += 1
                    break
                j += 1
            out.append('""' + ("\n" * nl))
            i = j
            continue
        # Char / byte literal (avoid lifetimes like 'a or 'org)
        if ch == "'" or (ch == "b" and i + 1 < n and text[i + 1] == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))):
            c_start = i + (2 if ch == "b" else 1)
            m_char = re.match(r"(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'", text[c_start : c_start + 16])
            if m_char:
                out.append("' '")
                i = c_start + m_char.end()
                continue
        out.append(ch)
        i += 1

    s = "".join(out)
    # Fail-closed whitelist-only stripping of outer #[cfg(test)] items:
    # ONLY strip at true item position in MOD (root or `mod { ... }`) or IMPL (`trait`/`impl { ... }`),
    # NEVER inside expressions, `match` arms, struct literals/fields, enum variants, generics, or macros.
    cfg_test_pat = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
    _HEADER_GEN_KW = frozenset({"fn", "struct", "enum", "trait", "type", "union"})
    _CONTROL_KW = frozenset({"if", "else", "while", "match", "return", "let", "in", "as", "loop", "break", "continue", "yield"})
    _SAFE_INNER_ATTRS = frozenset({"allow", "warn", "deny", "forbid", "doc", "clippy"})
    _QUALIFIER_KWS = frozenset({"default", "const", "async", "unsafe", "auto", "extern"})
    m_len = len(s)

    def _next_ws_idx(idx: int) -> int:
        while idx < m_len and s[idx].isspace():
            idx += 1
        return idx

    def _consume_balanced_bracket(idx: int) -> int | None:
        if idx >= m_len or s[idx] != "[":
            return None
        bd = 0
        k = idx
        while k < m_len:
            if s[k] == "[":
                bd += 1
            elif s[k] == "]":
                bd -= 1
                if bd == 0:
                    return k + 1
            k += 1
        return None

    def _consume_balanced_paren(idx: int) -> int | None:
        if idx >= m_len or s[idx] != "(":
            return None
        pd = 0
        k = idx
        while k < m_len:
            if s[k] == "(":
                pd += 1
            elif s[k] == ")":
                pd -= 1
                if pd == 0:
                    return k + 1
            k += 1
        return None

    def _consume_balanced_brace(start: int) -> int | None:
        if start >= m_len or s[start] != "{":
            return None
        cd = 0
        k = start
        while k < m_len:
            ch2 = s[k]
            if ch2 == "{":
                cd += 1
            elif ch2 == "}":
                cd -= 1
                if cd == 0:
                    return k + 1
            k += 1
        return None

    def _read_ident(idx: int) -> tuple[str, bool, int] | None:
        idx = _next_ws_idx(idx)
        if idx >= m_len:
            return None
        is_raw = False
        if s.startswith("r#", idx) and idx + 2 < m_len and (s[idx + 2].isalpha() or s[idx + 2] == "_"):
            is_raw = True
            k = idx + 2
        elif s[idx].isalpha() or s[idx] == "_":
            k = idx
        else:
            return None
        end = k + 1
        while end < m_len and (s[end].isalnum() or s[end] == "_"):
            end += 1
        return s[k:end], is_raw, end

    def _scan_to_semi_only(start: int) -> int | None:
        j = start
        pd = 0
        bd = 0
        cd = 0
        while j < m_len:
            c = s[j]
            if c == "(":
                pd += 1
            elif c == ")":
                if pd == 0:
                    return None
                pd -= 1
            elif c == "[":
                bd += 1
            elif c == "]":
                if bd == 0:
                    return None
                bd -= 1
            elif c == "{":
                cd += 1
            elif c == "}":
                if cd == 0:
                    return None
                cd -= 1
            elif c == ";" and pd == 0 and bd == 0 and cd == 0:
                return j + 1
            j += 1
        return None

    def _scan_header_to_brace_or_semi(start: int, allow_semi: bool, init_kw: str, init_ident: str) -> int | None:
        j = start
        pd = 0
        bd = 0
        gd = 0
        seen_sig_kw = True
        t_prev2 = init_kw
        t_prev = init_ident
        while j < m_len:
            c = s[j]
            if c.isspace():
                j += 1
                continue
            if pd == 0 and bd == 0:
                if s[j : j + 2] in ("->", "=>", "!="):
                    t_prev2, t_prev = t_prev, s[j : j + 2]
                    j += 2
                    continue
                if gd == 0:
                    if c == "<":
                        if s[j : j + 2] in ("<<", "<=", "<-"):
                            t_prev2, t_prev = t_prev, s[j : j + 2]
                            j += 2
                            continue
                        if (
                            t_prev in ("::", "impl", "for", ":", "where", "fn", "struct", "enum", "trait", "type", "union")
                            or t_prev2 == "::"
                            or t_prev2 in _HEADER_GEN_KW
                            or seen_sig_kw
                        ):
                            gd += 1
                            t_prev2, t_prev = t_prev, "<"
                            j += 1
                            continue
                    if c == ">":
                        return None
                    if c == "{":
                        if _is_macro_bang(t_prev, t_prev2):
                            end_b = _consume_balanced_brace(j)
                            if end_b is None:
                                return None
                            t_prev2, t_prev = t_prev, "{}"
                            j = end_b
                            continue
                        return _consume_balanced_brace(j)
                    if c == ";":
                        return (j + 1) if allow_semi else None
                else:
                    if c == "{":
                        end_b = _consume_balanced_brace(j)
                        if end_b is None:
                            return None
                        j = end_b
                        continue
                    if c == "<":
                        if s[j : j + 2] in ("<<", "<=", "<-"):
                            j += 2
                            continue
                        gd += 1
                        j += 1
                        continue
                    if c == ">":
                        gd -= 1
                        j += 1
                        continue
            if c == "(":
                pd += 1
                t_prev2, t_prev = t_prev, "("
                j += 1
                continue
            if c == ")":
                if pd == 0:
                    return None
                pd -= 1
                t_prev2, t_prev = t_prev, ")"
                j += 1
                continue
            if c == "[":
                bd += 1
                t_prev2, t_prev = t_prev, "["
                j += 1
                continue
            if c == "]":
                if bd == 0:
                    return None
                bd -= 1
                t_prev2, t_prev = t_prev, "]"
                j += 1
                continue
            if c == "{":
                end_b = _consume_balanced_brace(j)
                if end_b is None:
                    return None
                t_prev2, t_prev = t_prev, "{}"
                j = end_b
                continue
            if c == "}":
                return None
            if s[j : j + 2] == "::":
                t_prev2, t_prev = t_prev, "::"
                j += 2
                continue
            id_tok = _read_ident(j)
            if id_tok is not None:
                w2, raw2, end2 = id_tok
                if not raw2 and (w2 in _HEADER_GEN_KW or w2 in ("impl", "where", "for")):
                    seen_sig_kw = True
                t_prev2, t_prev = t_prev, (f"r#{w2}" if raw2 else w2)
                j = end2
                continue
            t_prev2, t_prev = t_prev, c
            j += 1
        return None

    def _scan_fn_end(start: int, fn_ident: str) -> int | None:
        j = start
        pd = 0
        bd = 0
        gd = 0
        seen_params = False
        t_prev2 = "fn"
        t_prev = fn_ident
        while j < m_len:
            c = s[j]
            if c.isspace():
                j += 1
                continue
            if pd == 0 and bd == 0:
                if s[j : j + 2] in ("->", "=>", "!="):
                    t_prev2, t_prev = t_prev, s[j : j + 2]
                    j += 2
                    continue
                if gd == 0:
                    if c == "<":
                        if s[j : j + 2] in ("<<", "<=", "<-"):
                            t_prev2, t_prev = t_prev, s[j : j + 2]
                            j += 2
                            continue
                        if (
                            t_prev in ("::", "impl", "for", ":", "where", "fn")
                            or t_prev2 == "::"
                            or t_prev2 in _HEADER_GEN_KW
                            or seen_params
                        ):
                            gd += 1
                            t_prev2, t_prev = t_prev, "<"
                            j += 1
                            continue
                    if c == ">":
                        return None
                    if seen_params:
                        if c == ";":
                            return j + 1
                        if c == "{":
                            if _is_macro_bang(t_prev, t_prev2):
                                end_b = _consume_balanced_brace(j)
                                if end_b is None:
                                    return None
                                t_prev2, t_prev = t_prev, "{}"
                                j = end_b
                                continue
                            return _consume_balanced_brace(j)
                    elif c in ";{}":
                        return None
                else:
                    if c == "{":
                        end_b = _consume_balanced_brace(j)
                        if end_b is None:
                            return None
                        j = end_b
                        continue
                    if c == "<":
                        if s[j : j + 2] in ("<<", "<=", "<-"):
                            j += 2
                            continue
                        gd += 1
                        j += 1
                        continue
                    if c == ">":
                        gd -= 1
                        j += 1
                        continue
            if c == "(":
                pd += 1
                t_prev2, t_prev = t_prev, "("
                j += 1
                continue
            if c == ")":
                if pd == 0:
                    return None
                pd -= 1
                if pd == 0 and bd == 0 and gd == 0 and not seen_params:
                    seen_params = True
                t_prev2, t_prev = t_prev, ")"
                j += 1
                continue
            if c == "[":
                bd += 1
                t_prev2, t_prev = t_prev, "["
                j += 1
                continue
            if c == "]":
                if bd == 0:
                    return None
                bd -= 1
                t_prev2, t_prev = t_prev, "]"
                j += 1
                continue
            if c == "{":
                end_b = _consume_balanced_brace(j)
                if end_b is None:
                    return None
                t_prev2, t_prev = t_prev, "{}"
                j = end_b
                continue
            if c == "}":
                return None
            if s[j : j + 2] == "::":
                t_prev2, t_prev = t_prev, "::"
                j += 2
                continue
            id_tok = _read_ident(j)
            if id_tok is not None:
                w2, raw2, end2 = id_tok
                t_prev2, t_prev = t_prev, (f"r#{w2}" if raw2 else w2)
                j = end2
                continue
            t_prev2, t_prev = t_prev, c
            j += 1
        return None

    def _scan_whitelisted_item_end(start: int, ctx: str) -> int | None:
        j = _next_ws_idx(start)
        while j < m_len:
            if s.startswith("#[", j):
                end_attr = _consume_balanced_bracket(j + 1)
                if end_attr is None:
                    return None
                j = _next_ws_idx(end_attr)
            else:
                break

        has_pub = False
        tok = _read_ident(j)
        if tok is not None and not tok[1] and tok[0] == "pub":
            has_pub = True
            j = _next_ws_idx(tok[2])
            if j < m_len and s[j] == "(":
                end_p = _consume_balanced_paren(j)
                if end_p is None:
                    return None
                j = _next_ws_idx(end_p)

        qual_list: list[str] = []
        while True:
            tok = _read_ident(j)
            if tok is None or tok[1] or tok[0] not in _QUALIFIER_KWS:
                break
            qkw = tok[0]
            qual_list.append(qkw)
            j = _next_ws_idx(tok[2])
            if qkw == "extern" and s[j : j + 2] == '""':
                j = _next_ws_idx(j + 2)

        qual_set = set(qual_list)
        tok = _read_ident(j)
        if tok is not None and not tok[1]:
            kw, _, after_kw = tok
            # Case 1: fn
            if kw == "fn" and "auto" not in qual_set:
                id_tok = _read_ident(after_kw)
                if id_tok is None or id_tok[1]:
                    return None
                return _scan_fn_end(id_tok[2], id_tok[0])
            # Case 2: static / type
            if kw in ("static", "type"):
                if (kw == "static" and ctx != "MOD") or qual_set & {"async", "auto", "extern", "const"}:
                    return None
                if kw == "static" and "default" in qual_set:
                    return None
                if kw == "type" and "unsafe" in qual_set:
                    return None
                nxt = _read_ident(after_kw)
                if kw == "static" and nxt is not None and not nxt[1] and nxt[0] == "mut":
                    nxt = _read_ident(nxt[2])
                if nxt is None or nxt[1]:
                    return None
                return _scan_to_semi_only(nxt[2])
            # Case 3: use (MOD only)
            if kw == "use" and ctx == "MOD" and not qual_set:
                return _scan_to_semi_only(after_kw)
            # Case 4: mod (MOD only)
            if kw == "mod" and ctx == "MOD" and qual_set.issubset({"unsafe"}):
                id_tok = _read_ident(after_kw)
                if id_tok is None or id_tok[1]:
                    return None
                k2 = _next_ws_idx(id_tok[2])
                if k2 < m_len and s[k2] == ";":
                    return k2 + 1
                if k2 < m_len and s[k2] == "{":
                    return _consume_balanced_brace(k2)
                return None
            # Case 5: extern crate
            if kw == "crate" and ctx == "MOD" and qual_list == ["extern"]:
                return _scan_to_semi_only(after_kw)
            # Case 6: trait / impl (MOD only)
            if kw == "trait" and ctx == "MOD" and qual_set.issubset({"unsafe", "auto"}):
                id_tok = _read_ident(after_kw)
                if id_tok is None or id_tok[1]:
                    return None
                return _scan_header_to_brace_or_semi(id_tok[2], allow_semi=False, init_kw="trait", init_ident=id_tok[0])
            if kw == "impl" and ctx == "MOD" and not has_pub and qual_set.issubset({"default", "unsafe"}):
                return _scan_header_to_brace_or_semi(after_kw, allow_semi=False, init_kw="for", init_ident="impl")
            # Case 7: struct / enum / union (MOD only)
            if kw in ("struct", "enum", "union") and ctx == "MOD" and not qual_set:
                id_tok = _read_ident(after_kw)
                if id_tok is None or id_tok[1]:
                    return None
                return _scan_header_to_brace_or_semi(id_tok[2], allow_semi=(kw == "struct"), init_kw=kw, init_ident=id_tok[0])
            # Case 2b: const item (after qualifier loop consumed `const`)
            if "const" in qual_set and qual_set.issubset({"default", "const"}):
                return _scan_to_semi_only(after_kw)
            return None

        # Case 5b: extern ["ABI"] { ... } (MOD only)
        if ctx == "MOD" and "extern" in qual_set and not (qual_set - {"extern", "unsafe"}) and j < m_len and s[j] == "{":
            return _consume_balanced_brace(j)
        return None

    res: list[str] = []
    stack: list[tuple[str, str]] = []
    last_emit = 0
    i = 0
    last_tok = ""
    prev_tok = ""
    last_raw = False
    prev_raw = False
    at_item_start = True
    pending_brace_kind = "OTHER"
    pub_just_seen = False
    bang_pending = False
    macro_rules_pending = 0  # 1 after `macro_rules!`, 2 after `macro_rules! <ident>`

    def _in_macro() -> bool:
        return any(kind == "MACRO" for _, kind in stack)

    def _top_mod_or_impl() -> str | None:
        if _in_macro():
            return None
        if not stack:
            return "MOD"
        if stack[-1][0] == "{" and stack[-1][1] in ("MOD", "IMPL"):
            return stack[-1][1]
        return None

    def _should_push_generic() -> bool:
        if _in_macro():
            return False
        if s[i : i + 2] in ("<<", "<=", "<-"):
            return False
        in_hdr_ctx = (not stack) or (stack[-1][0] == "{" and stack[-1][1] in ("MOD", "IMPL")) or (stack[-1][1] == "GENERIC")
        if not in_hdr_ctx and not (last_tok == "::" and not last_raw):
            return False
        if stack and stack[-1][1] == "GENERIC":
            return True
        if not last_raw and last_tok in ("::", "impl", "for", "->", ":", "where", "<", "("):
            return True
        if not prev_raw and prev_tok in _HEADER_GEN_KW:
            return True
        if not last_raw and last_tok.isidentifier() and last_tok not in _CONTROL_KW and prev_tok in (",", ":", "->", "::", "where"):
            return True
        return False

    while i < m_len:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue

        # Inner attribute `#![...]`
        if ch == "#":
            k_bang = _next_ws_idx(i + 1)
            if k_bang < m_len and s[k_bang] == "!":
                k_br = _next_ws_idx(k_bang + 1)
                if k_br < m_len and s[k_br] == "[":
                    end_in = _consume_balanced_bracket(k_br)
                    if end_in is not None:
                        inner_id = _read_ident(k_br + 1)
                        if inner_id is None or inner_id[1] or inner_id[0] not in _SAFE_INNER_ATTRS:
                            at_item_start = False
                            pending_brace_kind = "OTHER"
                            pub_just_seen = False
                        bang_pending = False
                        i = end_in
                        continue

        # Outer attribute `#[...]`
        if ch == "#" and i + 1 < m_len and s[i + 1] == "[":
            ctx = _top_mod_or_impl()
            m_cfg = cfg_test_pat.match(s, i)
            if m_cfg and ctx is not None and at_item_start:
                end_item = _scan_whitelisted_item_end(m_cfg.end(), ctx)
                if end_item is not None:
                    res.append(s[last_emit:i])
                    res.append("\n" * s[i:end_item].count("\n"))
                    i = end_item
                    last_emit = i
                    prev_tok, last_tok = "", (";" if s[end_item - 1] == ";" else "}")
                    prev_raw, last_raw = False, False
                    at_item_start = True
                    pending_brace_kind = "OTHER"
                    pub_just_seen = False
                    bang_pending = False
                    macro_rules_pending = 0
                    continue
            end_attr = _consume_balanced_bracket(i + 1)
            at_item_start = False
            pending_brace_kind = "OTHER"
            pub_just_seen = False
            bang_pending = False
            i = end_attr if end_attr is not None else (i + 2)
            continue

        if stack and stack[-1][1] == "GENERIC":
            if s[i : i + 2] == "->":
                prev_tok, last_tok = last_tok, "->"
                prev_raw, last_raw = last_raw, False
                bang_pending = False
                i += 2
                continue
        else:
            if s[i : i + 2] in ("->", "=>", "<=", ">=", "<<", ">>", "<-"):
                prev_tok, last_tok = last_tok, s[i : i + 2]
                prev_raw, last_raw = last_raw, False
                bang_pending = False
                i += 2
                continue

        if ch == "<" and _should_push_generic():
            stack.append(("<", "GENERIC"))
            prev_tok, last_tok = last_tok, "<"
            prev_raw, last_raw = last_raw, False
            pub_just_seen = False
            bang_pending = False
            i += 1
            continue
        if ch == ">" and stack and stack[-1][1] == "GENERIC":
            stack.pop()
            prev_tok, last_tok = last_tok, ">"
            prev_raw, last_raw = last_raw, False
            bang_pending = False
            i += 1
            continue

        if ch in "([{":
            in_mac = _in_macro() or bang_pending or (macro_rules_pending == 2)
            if in_mac:
                kind = "MACRO"
            elif ch == "{":
                if not stack or stack[-1][1] == "MOD":
                    kind = pending_brace_kind
                else:
                    kind = "OTHER"
                pending_brace_kind = "OTHER"
                at_item_start = (kind in ("MOD", "IMPL"))
            elif ch == "(" and pub_just_seen and (_top_mod_or_impl() == "MOD" or _top_mod_or_impl() == "IMPL"):
                kind = "PUB_VIS"
            else:
                kind = "DELIM"
            stack.append((ch, kind))
            pub_just_seen = False
            bang_pending = False
            macro_rules_pending = 0
            prev_tok, last_tok = last_tok, ch
            prev_raw, last_raw = last_raw, False
            i += 1
            continue

        if ch in ")]}":
            expected = {")": "(", "]": "[", "}": "{"}[ch]
            while stack and stack[-1][1] == "GENERIC":
                stack.pop()
            popped_kind = None
            if stack and stack[-1][0] == expected:
                _, popped_kind = stack.pop()
            if popped_kind == "PUB_VIS":
                at_item_start = True
            elif ch == "}" and not _in_macro() and (not stack or (stack[-1][0] == "{" and stack[-1][1] in ("MOD", "IMPL"))):
                at_item_start = True
                pending_brace_kind = "OTHER"
            else:
                at_item_start = False
            pub_just_seen = False
            bang_pending = False
            macro_rules_pending = 0
            prev_tok, last_tok = last_tok, ch
            prev_raw, last_raw = last_raw, False
            i += 1
            continue

        if ch in ";,":
            macro_rules_pending = 0
            bang_pending = False
            pub_just_seen = False
            if ch == ";" and not _in_macro() and (not stack or (stack[-1][0] == "{" and stack[-1][1] in ("MOD", "IMPL"))):
                at_item_start = True
                pending_brace_kind = "OTHER"
            else:
                at_item_start = False
            prev_tok, last_tok = last_tok, ch
            prev_raw, last_raw = last_raw, False
            i += 1
            continue

        if s[i : i + 2] == "::":
            prev_tok, last_tok = last_tok, "::"
            prev_raw, last_raw = last_raw, False
            pub_just_seen = False
            bang_pending = False
            i += 2
            continue

        if s[i : i + 2] == "!=":
            prev_tok, last_tok = last_tok, "!="
            prev_raw, last_raw = last_raw, False
            pub_just_seen = False
            bang_pending = False
            i += 2
            continue

        if ch == "!":
            if last_tok == "macro_rules" and not last_raw:
                macro_rules_pending = 1
            elif _is_macro_bang("!", last_tok):
                bang_pending = True
            pub_just_seen = False
            at_item_start = False
            prev_tok, last_tok = last_tok, "!"
            prev_raw, last_raw = last_raw, False
            i += 1
            continue

        # Identifier or raw identifier `r#ident`
        is_raw = False
        if s.startswith("r#", i) and i + 2 < m_len and (s[i + 2].isalpha() or s[i + 2] == "_"):
            is_raw = True
            tok_start = i + 2
        elif ch.isalpha() or ch == "_":
            tok_start = i
        else:
            tok_start = -1

        if tok_start != -1:
            k = tok_start + 1
            while k < m_len and (s[k].isalnum() or s[k] == "_"):
                k += 1
            w = s[tok_start:k]
            if macro_rules_pending == 1 and not is_raw:
                macro_rules_pending = 2
                at_item_start = False
                pending_brace_kind = "OTHER"
                pub_just_seen = False
            else:
                macro_rules_pending = 0
                if not _in_macro() and at_item_start:
                    if not stack or (stack[-1][0] == "{" and stack[-1][1] == "MOD"):
                        if not is_raw and w == "pub":
                            pub_just_seen = True
                        elif not is_raw and w in ("unsafe", "default", "auto"):
                            pub_just_seen = False
                        elif not is_raw and w == "mod":
                            pending_brace_kind = "MOD"
                            at_item_start = False
                            pub_just_seen = False
                        elif not is_raw and w in ("trait", "impl"):
                            pending_brace_kind = "IMPL"
                            at_item_start = False
                            pub_just_seen = False
                        else:
                            pending_brace_kind = "OTHER"
                            at_item_start = False
                            pub_just_seen = False
                    else:
                        at_item_start = False
                        pub_just_seen = False
                else:
                    pub_just_seen = False
            bang_pending = False
            prev_tok, last_tok = last_tok, (f"r#{w}" if is_raw else w)
            prev_raw, last_raw = last_raw, is_raw
            i = k
            continue

        macro_rules_pending = 0
        bang_pending = False
        pub_just_seen = False
        at_item_start = False
        prev_tok, last_tok = last_tok, ch
        prev_raw, last_raw = last_raw, False
        i += 1

    res.append(s[last_emit:])
    return "".join(res)


def _skip_ws_clean(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def _skip_char_literal(s: str, i: int) -> int:
    """If `s[i:]` begins a valid Rust char literal `'...'`, return index right after closing `'`; else `i`."""
    n = len(s)
    if i >= n or s[i] != "'":
        return i
    if i + 2 >= n:
        return i
    if s[i + 1] == "\\":
        if i + 3 < n and s[i + 2] == "u" and s[i + 3] == "{":
            j = i + 4
            while j < n and s[j] in "0123456789abcdefABCDEF_":
                j += 1
            if j > i + 4 and j + 1 < n and s[j] == "}" and s[j + 1] == "'":
                return j + 2
            return i
        if i + 5 < n and s[i + 2] == "x" and s[i + 3] in "01234567" and s[i + 4] in "0123456789abcdefABCDEF" and s[i + 5] == "'":
            return i + 6
        if i + 3 < n and s[i + 3] == "'":
            return i + 4
        return i
    if s[i + 1] not in ("\\", "'", "\n", "\r") and s[i + 2] == "'":
        return i + 3
    return i


def _scan_balanced(s: str, start: int, open_ch: str, close_ch: str) -> int:
    n = len(s)
    depth = 0
    paren_d = 0
    bracket_d = 0
    brace_d = 0
    i = start
    while i < n:
        if s[i] == "'":
            ni = _skip_char_literal(s, i)
            if ni > i:
                i = ni
                continue
        if i + 1 < n and s[i : i + 2] in ("->", "=>"):
            i += 2
            continue
        ch = s[i]
        if open_ch == "<":
            if ch == "(":
                paren_d += 1
            elif ch == ")" and paren_d > 0:
                paren_d -= 1
            elif ch == "[":
                bracket_d += 1
            elif ch == "]" and bracket_d > 0:
                bracket_d -= 1
            elif ch == "{":
                brace_d += 1
            elif ch == "}" and brace_d > 0:
                brace_d -= 1
            elif paren_d == 0 and bracket_d == 0 and brace_d == 0:
                if ch == "<":
                    depth += 1
                elif ch == ">":
                    depth -= 1
                    if depth == 0:
                        return i
        else:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _rs_file_mod_path(src_dir: Path, rs: Path) -> tuple[str, ...]:
    rel = rs.relative_to(src_dir).with_suffix("")
    parts = rel.parts
    if not parts or parts in (("lib",), ("main",)) or (len(parts) >= 2 and parts[0] == "bin"):
        return ()
    if parts[-1] == "mod":
        parts = parts[:-1]
    return parts


def _resolve_mod_prefix(segs: list[str], cur_mod: tuple[str, ...]) -> tuple[str, ...] | None:
    if not segs:
        return None
    if segs[0] == "crate":
        return tuple(segs[1:])
    if segs[0] == "self":
        return cur_mod + tuple(segs[1:])
    if segs[0] == "super":
        sup = 0
        while sup < len(segs) and segs[sup] == "super":
            sup += 1
        if sup > len(cur_mod):
            return None
        base = list(cur_mod[: len(cur_mod) - sup])
        for rest_s in segs[sup:]:
            if rest_s in ("crate", "self", "super"):
                return None
            base.append(rest_s)
        return tuple(base)
    return None


def _cps_to_char_class(cps: list[int]) -> str:
    parts: list[str] = []
    esc = {"\\": "\\\\", "-": "\\-", "]": "\\]", "^": "\\^", "[": "\\["}

    def fmt(cp: int) -> str:
        ch = chr(cp)
        return esc.get(ch, ch)

    start = prev = cps[0]
    for cp in cps[1:]:
        if cp == prev + 1:
            prev = cp
        else:
            parts.append(fmt(start) if start == prev else f"{fmt(start)}-{fmt(prev)}")
            start = prev = cp
    parts.append(fmt(start) if start == prev else f"{fmt(start)}-{fmt(prev)}")
    return "[" + "".join(parts) + "]"


_IDENT_START_CLS = _cps_to_char_class([cp for cp in range(0x110000) if chr(cp).isidentifier()])
_IDENT_CONT_CLS = _cps_to_char_class([cp for cp in range(0x110000) if ("a" + chr(cp)).isidentifier()])
_IDENT_WORD_RE = re.compile(rf"{_IDENT_START_CLS}{_IDENT_CONT_CLS}*")
_IDENT_RAW_RE = re.compile(rf"(?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*)")
_TRANS_FN = (
    r"(?:sin_cos|sin|cos|tan|asinh|asin|acosh|acos|atanh|atan2|atan|"
    r"sinh|cosh|tanh|exp_m1|expm1|exp2|exp|ln_1p|ln|log2|log10|log|"
    r"hypot|sqrt|cbrt|powf)"
)
_STD_TRANSCENDENTALS_DOT = re.compile(
    rf"\.\s*(?:r#)?{_TRANS_FN}(?!{_IDENT_CONT_CLS})(?:\s*::\s*<[^>]*>)?\s*\("
)
_STD_TRANSCENDENTALS_PATH = re.compile(
    rf"(?:<\s*(?:(?:::\s*)?(?:r#)?(?:std|core)\s*::\s*(?:r#)?primitive\s*::\s*)?(?:r#)?f(?:32|64)\s*>|"
    rf"(?<![A-Za-z0-9_])(?<!::)(?:(?:::\s*)?(?:r#)?(?:std|core)\s*::\s*(?:(?:r#)?primitive\s*::\s*)?)?(?:r#)?f(?:32|64)(?:\s*::\s*(?:r#)?[a-zA-Z0-9_]+)*)"
    rf"\s*::\s*(?:r#)?{_TRANS_FN}(?!{_IDENT_CONT_CLS})(?:\s*::\s*<[^>]*>)?(?:\s*\))*\s*\("
)
_EXPR_PREFIX_WORDS = {
    "return", "else", "match", "if", "while", "for", "in", "yield",
    "break", "as", "let", "mut", "ref", "box", "unsafe", "async", "move",
}


def _is_ident_cont(ch: str) -> bool:
    return bool(ch) and ("a" + ch).isidentifier()


def _scan_delim_back(src: str, close_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = close_idx
    while i >= 0:
        ch = src[i]
        if ch == close_ch:
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                return i
        i -= 1
    return -1


def _scan_paren_back(src: str, close_idx: int) -> int:
    return _scan_delim_back(src, close_idx, "(", ")")


_STMT_CONT_WORDS = {"else", "as"}
_BLOCK_STMT_KW = {
    "if", "match", "loop", "while", "for",
    "fn", "struct", "enum", "union", "trait", "impl", "mod", "macro_rules", "try",
}
_BLOCK_QUAL_KW = {"default", "unsafe", "const", "async", "move"}


def _consume_balanced_header_to_brace(inner: str, pos: int) -> int:
    """Scan forward from `pos` to the first `{` at `()[]` depth 0 (returns -1 if `;` or EOF first)."""
    n = len(inner)
    dp = db = 0
    i = pos
    while i < n:
        ch = inner[i]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == ";" and dp == 0 and db == 0:
            return -1
        elif ch == "{" and dp == 0 and db == 0:
            return i
        elif ch == "{" and (dp > 0 or db > 0):
            end_b = _scan_balanced(inner, i, "{", "}")
            if end_b == -1:
                return -1
            i = end_b + 1
            continue
        i += 1
    return -1


def _match_leading_block_stmt(inner: str, stmt_start: int) -> int | None:
    """If `inner[stmt_start:]` begins with a semicolon-less block statement/item, return its end index."""
    n = len(inner)
    cur = _skip_ws_clean(inner, stmt_start)
    if cur >= n:
        return None
    # Skip leading outer attributes `#[...]`.
    while cur < n and inner[cur] == "#":
        nxt = _skip_ws_clean(inner, cur + 1)
        if nxt < n and inner[nxt] == "[":
            end_attr = _scan_balanced(inner, nxt, "[", "]")
            if end_attr == -1:
                return None
            cur = _skip_ws_clean(inner, end_attr + 1)
        else:
            break
    if cur >= n:
        return None
    # Skip optional visibility `pub` / `pub(...)`.
    m_pub = _IDENT_WORD_RE.match(inner, cur)
    if m_pub and m_pub.group(0) == "pub":
        after_pub = _skip_ws_clean(inner, m_pub.end())
        if after_pub < n and inner[after_pub] == "(":
            end_vp = _scan_balanced(inner, after_pub, "(", ")")
            if end_vp != -1:
                cur = _skip_ws_clean(inner, end_vp + 1)
        elif after_pub > m_pub.end():
            cur = after_pub
    # Skip optional qualifiers (`unsafe`, `const`, `async`, `move`, `default`) when followed by ws/`{`.
    while cur < n:
        mq = _IDENT_WORD_RE.match(inner, cur)
        if not mq or mq.group(0) not in _BLOCK_QUAL_KW:
            break
        after_q = _skip_ws_clean(inner, mq.end())
        if after_q < n and (after_q > mq.end() or inner[after_q] == "{"):
            if inner[after_q : after_q + 2] == "::" or inner[after_q] == "(":
                break
            cur = after_q
        else:
            break
    # Skip optional block/loop label `'label:`.
    if cur < n and inner[cur] == "'":
        ml = _IDENT_WORD_RE.match(inner, cur + 1)
        if ml:
            after_l = _skip_ws_clean(inner, ml.end())
            if after_l < n and inner[after_l] == ":" and inner[after_l : after_l + 2] != "::":
                cur = _skip_ws_clean(inner, after_l + 1)
    if cur >= n:
        return None

    if inner[cur] == "{":
        end_b = _scan_balanced(inner, cur, "{", "}")
        return end_b + 1 if end_b != -1 else None

    mk = _IDENT_WORD_RE.match(inner, cur)
    if not mk or mk.group(0) not in _BLOCK_STMT_KW:
        return None
    kw = mk.group(0)
    if kw in ("unsafe", "const", "async", "try") and _skip_ws_clean(inner, mk.end()) == cur:
        return None
    after_kw = _skip_ws_clean(inner, mk.end())
    if inner[after_kw : after_kw + 2] == "::":
        return None
    if after_kw == mk.end():
        if kw in ("if", "while", "for", "match"):
            if after_kw >= n or inner[after_kw] not in "{([!&*'\"":
                return None
        elif after_kw >= n or inner[after_kw] != "{":
            return None

    brace_pos = _consume_balanced_header_to_brace(inner, after_kw)
    if brace_pos == -1:
        return None
    end_b = _scan_balanced(inner, brace_pos, "{", "}")
    if end_b == -1:
        return None
    end_pos = end_b + 1

    if kw == "if":
        while True:
            nxt = _skip_ws_clean(inner, end_pos)
            me = _IDENT_WORD_RE.match(inner, nxt)
            if not me or me.group(0) != "else":
                break
            pos_after_else = _skip_ws_clean(inner, me.end())
            if pos_after_else >= n:
                break
            mi2 = _IDENT_WORD_RE.match(inner, pos_after_else)
            if mi2 and mi2.group(0) == "if":
                b2 = _consume_balanced_header_to_brace(inner, _skip_ws_clean(inner, mi2.end()))
            elif inner[pos_after_else] == "{":
                b2 = pos_after_else
            else:
                break
            if b2 == -1:
                break
            eb2 = _scan_balanced(inner, b2, "{", "}")
            if eb2 == -1:
                break
            end_pos = eb2 + 1

    return end_pos


def _block_tail_expr(inner: str, has_following_expr: bool = False) -> str:
    n = len(inner)
    stmt_start = 0
    while stmt_start < n:
        cur = _skip_ws_clean(inner, stmt_start)
        if cur >= n:
            return ""
        if inner[cur] == ";":
            stmt_start = cur + 1
            continue

        blk_end = _match_leading_block_stmt(inner, cur)
        if blk_end is not None:
            rem_start = _skip_ws_clean(inner, blk_end)
            if rem_start < n and inner[rem_start] == ";":
                stmt_start = rem_start + 1
                continue
            if rem_start >= n:
                if has_following_expr:
                    return ""
                return inner[stmt_start:]
            rem_ch = inner[rem_start]
            if rem_ch in (".", "?", "(", "[", ",", ":", "=", "+", "-", "*", "/", "%", "|", "^", "<", ">"):
                # Might still be binary continuation unless earlier statement had `;`, fall through to `;` scan.
                pass
            else:
                mw = _IDENT_WORD_RE.match(inner, rem_start)
                if mw and mw.group(0) in _STMT_CONT_WORDS:
                    pass
                else:
                    stmt_start = rem_start
                    continue

        d_paren = d_brack = d_brace = 0
        found_semi = -1
        for idx in range(cur, n):
            ch = inner[idx]
            if ch == "(":
                d_paren += 1
            elif ch == ")" and d_paren > 0:
                d_paren -= 1
            elif ch == "[":
                d_brack += 1
            elif ch == "]" and d_brack > 0:
                d_brack -= 1
            elif ch == "{":
                d_brace += 1
            elif ch == "}" and d_brace > 0:
                d_brace -= 1
            elif ch == ";" and d_paren == 0 and d_brack == 0 and d_brace == 0:
                found_semi = idx
                break
        if found_semi == -1:
            return inner[stmt_start:]
        stmt_start = found_semi + 1
    return ""


def _is_self_expr(expr: str) -> bool:
    s = expr.strip()
    while True:
        if s.startswith("(") and s.endswith(")"):
            end = _scan_balanced(s, 0, "(", ")")
            if end == len(s) - 1:
                s = s[1:-1].strip()
                continue
        m_kw = re.match(rf"^(?:unsafe|const|async)(?!{_IDENT_CONT_CLS})\s*\{{", s)
        if m_kw and s.endswith("}"):
            b_idx = len(m_kw.group(0)) - 1
            if _scan_balanced(s, b_idx, "{", "}") == len(s) - 1:
                s = _block_tail_expr(s[b_idx + 1 : -1]).strip()
                continue
        if s.startswith("{") and s.endswith("}"):
            if _scan_balanced(s, 0, "{", "}") == len(s) - 1:
                s = _block_tail_expr(s[1:-1]).strip()
                continue
        m_ref = re.match(rf"^&(?:\s*'(?:r#)?{_IDENT_START_CLS}{_IDENT_CONT_CLS}*)?\s*", s)
        if m_ref:
            s = s[m_ref.end() :].strip()
            continue
        if re.match(rf"^mut(?!{_IDENT_CONT_CLS})\s*", s):
            s = re.sub(rf"^mut(?!{_IDENT_CONT_CLS})\s*", "", s, count=1).strip()
            continue
        if s.startswith("*"):
            s = s[1:].strip()
            continue
        break
    return s == "self"


_STD_PRELUDE_CANON: dict[str, tuple[str, ...]] = {
    "Copy": ("__std__", "marker", "Copy"),
    "Send": ("__std__", "marker", "Send"),
    "Sized": ("__std__", "marker", "Sized"),
    "Sync": ("__std__", "marker", "Sync"),
    "Unpin": ("__std__", "marker", "Unpin"),
    "Drop": ("__std__", "ops", "Drop"),
    "Fn": ("__std__", "ops", "Fn"),
    "FnMut": ("__std__", "ops", "FnMut"),
    "FnOnce": ("__std__", "ops", "FnOnce"),
    "Default": ("__std__", "default", "Default"),
    "Clone": ("__std__", "clone", "Clone"),
    "PartialEq": ("__std__", "cmp", "PartialEq"),
    "Eq": ("__std__", "cmp", "Eq"),
    "PartialOrd": ("__std__", "cmp", "PartialOrd"),
    "Ord": ("__std__", "cmp", "Ord"),
    "AsRef": ("__std__", "convert", "AsRef"),
    "AsMut": ("__std__", "convert", "AsMut"),
    "From": ("__std__", "convert", "From"),
    "Into": ("__std__", "convert", "Into"),
    "TryFrom": ("__std__", "convert", "TryFrom"),
    "TryInto": ("__std__", "convert", "TryInto"),
    "Iterator": ("__std__", "iter", "Iterator"),
    "Extend": ("__std__", "iter", "Extend"),
    "IntoIterator": ("__std__", "iter", "IntoIterator"),
    "FromIterator": ("__std__", "iter", "FromIterator"),
    "DoubleEndedIterator": ("__std__", "iter", "DoubleEndedIterator"),
    "ExactSizeIterator": ("__std__", "iter", "ExactSizeIterator"),
    "ToOwned": ("__std__", "borrow", "ToOwned"),
    "ToString": ("__std__", "string", "ToString"),
    "FromStr": ("__std__", "str", "FromStr"),
    "Future": ("__std__", "future", "Future"),
    "IntoFuture": ("__std__", "future", "IntoFuture"),
}


def _normalize_std_canon_path(path: tuple[str, ...]) -> tuple[str, ...]:
    if not path or path[0] not in ("std", "core", "alloc"):
        return path
    if len(path) >= 3 and path[1] == "prelude" and path[-1] in _STD_PRELUDE_CANON:
        return _STD_PRELUDE_CANON[path[-1]]
    return ("__std__",) + path[1:]


def _follow_mod_exports(
    path: tuple[str, ...], mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None
) -> tuple[str, ...] | None:
    if not mod_exports:
        return path
    cur = path
    for _ in range(8):
        if len(cur) < 1:
            return cur
        parent = cur[:-1]
        leaf = cur[-1]
        exp_map = mod_exports.get(parent)
        if exp_map is None or leaf not in exp_map:
            return cur
        mapped = exp_map[leaf]
        if mapped is None or mapped == cur:
            return cur
        cur = _normalize_std_canon_path(mapped)
        if cur and cur[0] == "__std__":
            return cur
    return cur


def _resolve_canonical_path(
    segs: list[str],
    has_leading: bool,
    cur_mod: tuple[str, ...],
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    is_trait: bool = False,
) -> tuple[str, ...] | None:
    if not segs:
        return None
    if segs == ["Self"] and not has_leading:
        return ("Self",)
    if has_leading:
        if segs[0] == "crate":
            return _follow_mod_exports(tuple(segs[1:]), mod_exports)
        if segs[0] in ("std", "core", "alloc"):
            return _normalize_std_canon_path(tuple(segs))
        return _follow_mod_exports(tuple(segs), mod_exports)
    if segs[0] in ("crate", "self", "super"):
        res = _resolve_mod_prefix(segs, cur_mod)
        if res is None:
            return None
        return _follow_mod_exports(res, mod_exports)
    if aliases and segs[0] in aliases:
        mapped = aliases[segs[0]]
        if mapped is None:
            return _follow_mod_exports(cur_mod + tuple(segs), mod_exports)
        if mapped and mapped[0] == "__std__":
            return _normalize_std_canon_path(mapped + tuple(segs[1:]))
        comb = mapped + tuple(segs[1:])
        if comb and comb[0] in ("std", "core", "alloc"):
            return _normalize_std_canon_path(comb)
        return _follow_mod_exports(comb, mod_exports)
    if segs[0] in ("std", "core", "alloc"):
        return _normalize_std_canon_path(tuple(segs))
    if is_trait and len(segs) == 1 and segs[0] in _STD_PRELUDE_CANON:
        return _STD_PRELUDE_CANON[segs[0]]
    return _follow_mod_exports(cur_mod + tuple(segs), mod_exports)


def _resolve_canonical_candidates(
    segs: list[str],
    has_leading: bool,
    cur_mod: tuple[str, ...],
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    is_trait: bool = False,
) -> set[tuple[str, ...]]:
    cands: set[tuple[str, ...]] = set()
    primary = _resolve_canonical_path(
        segs, has_leading, cur_mod, aliases, mod_exports, is_trait=is_trait
    )
    if primary is not None:
        cands.add(primary)
    opaque = aliases.get("*") if aliases else None
    if (
        opaque
        and segs
        and not has_leading
        and segs[0] not in ("crate", "self", "super", "std", "core", "alloc", "Self")
        and (not aliases or segs[0] not in aliases)
    ):
        for g_mod in opaque:
            comb = g_mod + tuple(segs)
            res = _follow_mod_exports(comb, mod_exports)
            cands.add(res if res is not None else comb)
    return cands


def _split_top_level_use_items(src: str) -> list[str]:
    parts: list[str] = []
    dc = dp = db = 0
    start = 0
    for idx, ch in enumerate(src):
        if ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "," and dc == 0 and dp == 0 and db == 0:
            item = src[start:idx].strip()
            if item:
                parts.append(item)
            start = idx + 1
    tail = src[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_use_tree_entries(tree_src: str) -> list[tuple[list[str], bool, str]]:
    """Iteratively flatten a Rust `use` tree into `(full_segs, has_leading_colons, local_alias)`."""
    out: list[tuple[list[str], bool, str]] = []
    stack: list[tuple[list[str], bool, str]] = [([], False, tree_src.strip())]
    while stack:
        pref_segs, pref_lead, frag = stack.pop()
        frag = frag.strip()
        if not frag:
            continue
        brace_pos = -1
        for idx, ch in enumerate(frag):
            if ch == "{":
                brace_pos = idx
                break
        if brace_pos != -1:
            close_b = _scan_balanced(frag, brace_pos, "{", "}")
            if close_b == -1 or frag[close_b + 1 :].strip() != "":
                continue
            head = frag[:brace_pos].strip()
            inner = frag[brace_pos + 1 : close_b]
            if head:
                while head.endswith("::"):
                    head = head[:-2].strip()
                if head:
                    head_segs, head_lead = _extract_path_segs_ex(head)
                    comb_lead = pref_lead or (head_lead and not pref_segs)
                    comb_segs = pref_segs + head_segs
                else:
                    comb_lead = True if not pref_segs else pref_lead
                    comb_segs = pref_segs
            else:
                comb_lead = True if (not pref_segs and frag[:brace_pos].strip() == "::") else pref_lead
                comb_segs = pref_segs
            items = _split_top_level_use_items(inner)
            for item in reversed(items):
                stack.append((comb_segs, comb_lead, item))
            continue

        # Leaf item: `[::]a::b [as Alias]`
        m_as = re.search(rf"(?<!{_IDENT_CONT_CLS})(?<!r#)as(?!{_IDENT_CONT_CLS})", frag)
        alias_name: str | None = None
        path_part = frag
        if m_as:
            path_part = frag[: m_as.start()].strip()
            alias_tok = frag[m_as.end() :].strip()
            if alias_tok == "*":
                continue
            m_al = _IDENT_RAW_RE.fullmatch(alias_tok)
            if not m_al:
                continue
            alias_name = m_al.group(1)
            if alias_name == "_":
                continue
        if path_part.strip() == "*" or path_part.rstrip().endswith("::*"):
            if alias_name is not None:
                continue
            star_base = path_part.strip()
            if star_base == "*":
                if pref_segs:
                    out.append((list(pref_segs), pref_lead, "*"))
                continue
            star_base = star_base[:-1].rstrip()
            if star_base.endswith("::"):
                star_base = star_base[:-2].strip()
            if not star_base:
                if pref_segs:
                    out.append((list(pref_segs), pref_lead, "*"))
                continue
            base_segs, base_lead = _extract_path_segs_ex(star_base)
            if base_segs:
                full_segs = pref_segs + base_segs
                full_lead = pref_lead or (base_lead and not pref_segs)
                out.append((full_segs, full_lead, "*"))
            continue
        leaf_segs, leaf_lead = _extract_path_segs_ex(path_part)
        if not leaf_segs:
            continue
        if leaf_segs == ["self"]:
            if not pref_segs:
                if alias_name is not None:
                    out.append((["self"], False, alias_name))
                continue
            full_segs = list(pref_segs)
            local = alias_name if alias_name is not None else full_segs[-1]
            out.append((full_segs, pref_lead, local))
            continue
        full_segs = pref_segs + leaf_segs
        full_lead = pref_lead or (leaf_lead and not pref_segs)
        local = alias_name if alias_name is not None else full_segs[-1]
        out.append((full_segs, full_lead, local))
    return out


def _extract_path_segs_ex(type_src: str) -> tuple[list[str], bool]:
    """Extract leading Rust path segments `(segs, has_leading_colons)` ignoring `<...>` generic args."""
    s = type_src.strip()
    n = len(s)
    i = _skip_ws_clean(s, 0)
    has_leading = False
    if i + 1 < n and s[i : i + 2] == "::":
        has_leading = True
        i = _skip_ws_clean(s, i + 2)
    segs: list[str] = []
    while i < n:
        m = _IDENT_RAW_RE.match(s, i)
        if not m:
            break
        segs.append(m.group(1))
        i = _skip_ws_clean(s, m.end())
        if s[i : i + 2] == "::":
            after_col = _skip_ws_clean(s, i + 2)
            if after_col < n and s[after_col] == "<":
                g_end = _scan_balanced(s, after_col, "<", ">")
                if g_end == -1:
                    break
                i = _skip_ws_clean(s, g_end + 1)
                if s[i : i + 2] == "::":
                    i = _skip_ws_clean(s, i + 2)
                    continue
                break
            i = after_col
            continue
        if i < n and s[i] == "<":
            g_end = _scan_balanced(s, i, "<", ">")
            if g_end == -1:
                break
            i = _skip_ws_clean(s, g_end + 1)
            if s[i : i + 2] == "::":
                i = _skip_ws_clean(s, i + 2)
                continue
        break
    return segs, has_leading


def _extract_path_segs(type_src: str) -> list[str]:
    """Extract leading Rust path identifier segments `[seg0, seg1, ...]` ignoring `<...>` generic args."""
    return _extract_path_segs_ex(type_src)[0]


def _qualify_segs(
    segs: list[str],
    cur_mod: tuple[str, ...],
    has_leading: bool = False,
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    is_trait: bool = False,
) -> tuple[str, ...] | None:
    if not segs or segs[0] == "Self":
        return None
    return _resolve_canonical_path(segs, has_leading, cur_mod, aliases, mod_exports, is_trait=is_trait)


def _parse_impl_target(
    header_src: str,
    cur_mod: tuple[str, ...],
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
) -> tuple[
    tuple[str, ...] | None,
    tuple[str, ...] | None,
    frozenset[tuple[str, ...]],
    frozenset[tuple[str, ...]],
]:
    """Resolve `impl [<...>] [<Trait> for] <TargetType> [where ...]` into `(target, trait, target_cands, trait_cands)`."""
    s = header_src.strip()
    n = len(s)
    i = _skip_ws_clean(s, 0)
    if i < n and s[i] == "<":
        g_end = _scan_balanced(s, i, "<", ">")
        if g_end == -1:
            return (None, None, frozenset(), frozenset())
        s = s[g_end + 1 :]
        n = len(s)
    # Find top-level `for` (split Trait for Type) and top-level `where`
    paren_d = bracket_d = brace_d = angle_d = 0
    for_pos = None
    where_pos = None
    p = 0
    while p < n:
        if s[p] == "'":
            np = _skip_char_literal(s, p)
            if np > p:
                p = np
                continue
        if s[p : p + 2] in ("->", "=>"):
            p += 2
            continue
        ch = s[p]
        if ch == "(":
            paren_d += 1
        elif ch == ")" and paren_d > 0:
            paren_d -= 1
        elif ch == "[":
            bracket_d += 1
        elif ch == "]" and bracket_d > 0:
            bracket_d -= 1
        elif ch == "{":
            brace_d += 1
        elif ch == "}" and brace_d > 0:
            brace_d -= 1
        elif brace_d == 0 and paren_d == 0 and bracket_d == 0:
            if ch == "<":
                angle_d += 1
            elif ch == ">" and angle_d > 0:
                angle_d -= 1
            elif angle_d == 0:
                left_ok = p == 0 or not (s[p - 1].isalnum() or s[p - 1] == "_")
                if left_ok and s[p : p + 3] == "for" and (p + 3 == n or not (s[p + 3].isalnum() or s[p + 3] == "_")):
                    for_pos = p + 3
                elif left_ok and s[p : p + 5] == "where" and (p + 5 == n or not (s[p + 5].isalnum() or s[p + 5] == "_")):
                    where_pos = p
                    break
        p += 1
    end_idx = where_pos if where_pos is not None else n
    if for_pos is not None and for_pos < end_idx:
        trait_str = s[: for_pos - 3].strip()
        target_str = s[for_pos:end_idx].strip()
        tr_segs, tr_lead = _extract_path_segs_ex(trait_str)
        trait_path = _qualify_segs(tr_segs, cur_mod, tr_lead, aliases, mod_exports, is_trait=True)
        trait_cands = (
            frozenset()
            if (not tr_segs or tr_segs[0] == "Self")
            else frozenset(
                _resolve_canonical_candidates(
                    tr_segs, tr_lead, cur_mod, aliases, mod_exports, is_trait=True
                )
            )
        )
    else:
        target_str = s[:end_idx].strip()
        trait_path = None
        trait_cands = frozenset()
    tg_segs, tg_lead = _extract_path_segs_ex(target_str)
    target_path = _qualify_segs(tg_segs, cur_mod, tg_lead, aliases, mod_exports, is_trait=False)
    target_cands = (
        frozenset()
        if (not tg_segs or tg_segs[0] == "Self")
        else frozenset(
            _resolve_canonical_candidates(
                tg_segs, tg_lead, cur_mod, aliases, mod_exports, is_trait=False
            )
        )
    )
    return (target_path, trait_path, target_cands, trait_cands)


def _scan_angle_back(s: str, close_gt_idx: int) -> int:
    """Given `s[close_gt_idx] == '>'`, scan backward to matching `<` ignoring `{..}`/`(..)`/`[..]`/`->`/`=>`."""
    angle_d = 0
    paren_d = 0
    bracket_d = 0
    brace_d = 0
    p = close_gt_idx
    while p >= 0:
        if p > 0 and s[p - 1 : p + 1] in ("->", "=>"):
            p -= 2
            continue
        ch = s[p]
        if ch == "}":
            brace_d += 1
        elif ch == "{" and brace_d > 0:
            brace_d -= 1
        elif ch == ")":
            paren_d += 1
        elif ch == "(" and paren_d > 0:
            paren_d -= 1
        elif ch == "]":
            bracket_d += 1
        elif ch == "[" and bracket_d > 0:
            bracket_d -= 1
        elif brace_d == 0 and paren_d == 0 and bracket_d == 0:
            if ch == ">":
                angle_d += 1
            elif ch == "<":
                angle_d -= 1
                if angle_d == 0:
                    return p
        p -= 1
    return -1


def _extract_ufcs_parts_ex(inside_angles: str) -> tuple[list[str], bool, list[str] | None, bool]:
    """Inside `<Base [as Trait]>`, return `(base_segs, base_leading, trait_segs, trait_leading)`."""
    s = inside_angles.strip()
    n = len(s)
    paren_d = bracket_d = brace_d = angle_d = 0
    as_pos = None
    p = 0
    while p < n:
        if s[p] == "'":
            np = _skip_char_literal(s, p)
            if np > p:
                p = np
                continue
        if s[p : p + 2] in ("->", "=>"):
            p += 2
            continue
        ch = s[p]
        if ch == "(":
            paren_d += 1
        elif ch == ")" and paren_d > 0:
            paren_d -= 1
        elif ch == "[":
            bracket_d += 1
        elif ch == "]" and bracket_d > 0:
            bracket_d -= 1
        elif ch == "{":
            brace_d += 1
        elif ch == "}" and brace_d > 0:
            brace_d -= 1
        elif brace_d == 0 and paren_d == 0 and bracket_d == 0:
            if ch == "<":
                angle_d += 1
            elif ch == ">" and angle_d > 0:
                angle_d -= 1
            elif angle_d == 0 and s[p : p + 2] == "as":
                left_ok = p == 0 or not (s[p - 1].isalnum() or s[p - 1] == "_")
                right_ok = p + 2 == n or not (s[p + 2].isalnum() or s[p + 2] == "_")
                if left_ok and right_ok:
                    as_pos = p
                    break
        p += 1
    if as_pos is not None:
        base_str = s[:as_pos].strip()
        trait_str = s[as_pos + 2 :].strip()
        b_segs, b_lead = _extract_path_segs_ex(base_str)
        t_segs, t_lead = _extract_path_segs_ex(trait_str)
        return (b_segs, b_lead, t_segs, t_lead)
    b_segs, b_lead = _extract_path_segs_ex(s)
    return (b_segs, b_lead, None, False)


def _extract_ufcs_parts(inside_angles: str) -> tuple[list[str], list[str] | None]:
    """Inside `<Base [as Trait]>`, return `(base_segs, trait_segs)`."""
    b_segs, _b_lead, t_segs, _t_lead = _extract_ufcs_parts_ex(inside_angles)
    return (b_segs, t_segs)


def _extract_back_qualifier(
    fn_body: str, ident_start: int
) -> tuple[str, list[str], int, list[str] | None, bool, bool]:
    """Classify receiver/path qualifier immediately preceding identifier at `ident_start`.

    Returns `(kind, segs, qual_start, ufcs_trait_segs, leading_colons, ufcs_trait_leading)`.
    """
    j = ident_start - 1
    while j >= 0 and fn_body[j].isspace():
        j -= 1
    if j < 0:
        return ("none", [], ident_start, None, False, False)
    if fn_body[j] == ".":
        k = j - 1
        while k >= 0 and fn_body[k].isspace():
            k -= 1
        if k >= 0 and fn_body[k] in (")", "}"):
            open_ch = "(" if fn_body[k] == ")" else "{"
            p_open = _scan_delim_back(fn_body, k, open_ch, fn_body[k])
            if p_open != -1 and _is_self_expr(fn_body[p_open : k + 1]):
                expr_open = p_open
                pk = p_open - 1
                while pk >= 0 and fn_body[pk].isspace():
                    pk -= 1
                if open_ch == "{" and pk >= 0 and _is_ident_cont(fn_body[pk]):
                    end_kw = pk + 1
                    kwi = pk
                    while kwi >= 0 and _is_ident_cont(fn_body[kwi]):
                        kwi -= 1
                    kw_tok = fn_body[kwi + 1 : end_kw]
                    if kw_tok in ("unsafe", "const") and (kwi < 0 or not _is_ident_cont(fn_body[kwi])):
                        expr_open = kwi + 1
                        pk = kwi
                        while pk >= 0 and fn_body[pk].isspace():
                            pk -= 1
                if pk >= 0:
                    ch_p = fn_body[pk]
                    if ch_p in (".", ")", "]") or fn_body[max(0, pk - 1) : pk + 1] == "::":
                        return ("dot", [""], k + 1, None, False, False)
                    if _is_ident_cont(ch_p):
                        end_w = pk + 1
                        while pk >= 0 and _is_ident_cont(fn_body[pk]):
                            pk -= 1
                        if fn_body[pk + 1 : end_w] not in _EXPR_PREFIX_WORDS:
                            return ("dot", [""], k + 1, None, False, False)
                return ("dot", ["self"], expr_open, None, False, False)
            return ("dot", [""], k + 1, None, False, False)
        if k < 0 or not _is_ident_cont(fn_body[k]):
            return ("dot", [""], k + 1, None, False, False)
        end_r = k + 1
        while k >= 0 and _is_ident_cont(fn_body[k]):
            k -= 1
        recv = fn_body[k + 1 : end_r]
        if k >= 1 and fn_body[k - 1 : k + 1] == "r#" and (k - 1 == 0 or not _is_ident_cont(fn_body[k - 2])):
            k -= 2
        pk = k
        while pk >= 0 and fn_body[pk].isspace():
            pk -= 1
        if pk >= 0 and ((fn_body[pk] == "." and not (pk >= 1 and fn_body[pk - 1] == ".")) or fn_body[max(0, pk - 1) : pk + 1] == "::"):
            return ("dot", [""], k + 1, None, False, False)
        return ("dot", [recv], k + 1, None, False, False)

    if not (j >= 1 and fn_body[j - 1 : j + 1] == "::"):
        return ("none", [], ident_start, None, False, False)

    segs: list[str] = []
    ufcs_trait_segs: list[str] | None = None
    leading_colons = False
    ufcs_trait_leading = False
    cur_col_idx = j - 1
    qual_start = j - 1
    while True:
        k = cur_col_idx - 1
        while k >= 0 and fn_body[k].isspace():
            k -= 1
        if k < 0:
            if segs:
                qual_start = cur_col_idx
                leading_colons = True
                break
            return ("bad", [], qual_start, None, False, False)
        if fn_body[k] == ">":
            p_open = _scan_angle_back(fn_body, k)
            if p_open == -1:
                return ("bad", [], qual_start, None, False, False)
            pk = p_open - 1
            while pk >= 0 and fn_body[pk].isspace():
                pk -= 1
            if pk >= 1 and fn_body[pk - 1 : pk + 1] == "::":
                cur_col_idx = pk - 1
                qual_start = cur_col_idx
                continue
            if pk >= 0 and _is_ident_cont(fn_body[pk]):
                k = pk
            else:
                ufcs_segs, ufcs_base_lead, ufcs_trait_segs, ufcs_trait_leading = _extract_ufcs_parts_ex(
                    fn_body[p_open + 1 : k]
                )
                segs = ufcs_segs + segs
                qual_start = p_open
                leading_colons = ufcs_base_lead
                break
        if not _is_ident_cont(fn_body[k]):
            if fn_body[k] == "." and not (k >= 1 and fn_body[k - 1] == "."):
                return ("bad", [], qual_start, None, False, False)
            if segs:
                qual_start = cur_col_idx
                leading_colons = True
                break
            return ("bad", [], qual_start, None, False, False)
        end_seg = k + 1
        while k >= 0 and _is_ident_cont(fn_body[k]):
            k -= 1
        seg = fn_body[k + 1 : end_seg]
        is_raw_seg = False
        if k >= 1 and fn_body[k - 1 : k + 1] == "r#" and (k - 1 == 0 or not _is_ident_cont(fn_body[k - 2])):
            is_raw_seg = True
            k -= 2
        if (
            segs
            and not is_raw_seg
            and seg
            in (
                "return",
                "else",
                "match",
                "if",
                "while",
                "for",
                "loop",
                "unsafe",
                "async",
                "const",
                "move",
                "yield",
                "break",
                "in",
            )
        ):
            qual_start = cur_col_idx
            leading_colons = True
            break
        segs.insert(0, seg)
        qual_start = k + 1
        pk = k
        while pk >= 0 and fn_body[pk].isspace():
            pk -= 1
        if pk >= 1 and fn_body[pk - 1 : pk + 1] == "::":
            cur_col_idx = pk - 1
            continue
        if pk >= 0 and fn_body[pk] == "." and not (pk >= 1 and fn_body[pk - 1] == "."):
            return ("bad", [], qual_start, None, False, False)
        break
    return ("path", segs, qual_start, ufcs_trait_segs, leading_colons, ufcs_trait_leading)


def _path_matches_target(
    path_segs: list[str],
    target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...],
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    has_leading: bool = False,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    if target is None or not path_segs:
        return False
    if path_segs == ["Self"] and not has_leading:
        return True
    call_cands = _resolve_canonical_candidates(
        path_segs, has_leading, cur_mod, aliases, mod_exports, is_trait=False
    )
    if target_cands:
        return bool(call_cands & target_cands)
    return target in call_cands


def _trait_matches_target(
    path_segs: list[str],
    impl_trait: tuple[str, ...] | None,
    cur_mod: tuple[str, ...],
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    has_leading: bool = False,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    trait_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    if impl_trait is None or not path_segs:
        return False
    call_cands = _resolve_canonical_candidates(
        path_segs, has_leading, cur_mod, aliases, mod_exports, is_trait=True
    )
    if trait_cands:
        return bool(call_cands & trait_cands)
    return impl_trait in call_cands


def _unwrap_group_or_block_once(fn_body: str, cur_s: int, cur_e: int) -> tuple[int, int] | None:
    """If `[cur_s, cur_e)` is the exact value inside `(...)` or a value-block `{...}`, return outer span."""
    n_body = len(fn_body)
    q = cur_s - 1
    while q >= 0 and fn_body[q].isspace():
        q -= 1
    e = cur_e
    while e < n_body and fn_body[e].isspace():
        e += 1
    if q >= 0 and fn_body[q] == "(" and e < n_body and fn_body[e] == ")":
        if _scan_balanced(fn_body, q, "(", ")") == e:
            pq = q - 1
            while pq >= 0 and fn_body[pq].isspace():
                pq -= 1
            if pq >= 0 and (_is_ident_cont(fn_body[pq]) or fn_body[max(0, pq - 1) : pq + 1] == "::"):
                if _is_ident_cont(fn_body[pq]):
                    w_i = pq
                    while w_i >= 0 and _is_ident_cont(fn_body[w_i]):
                        w_i -= 1
                    if fn_body[w_i + 1 : pq + 1] not in _EXPR_PREFIX_WORDS:
                        return None
                else:
                    return None
            return (q, e + 1)
    # Find nearest unmatched `{` enclosing `cur_s` cleanly at value tail.
    depth_p = depth_b = depth_c = 0
    k = cur_s - 1
    open_c = -1
    while k >= 0:
        ch = fn_body[k]
        if ch == ")":
            depth_p += 1
        elif ch == "(":
            if depth_p == 0:
                break
            depth_p -= 1
        elif ch == "]":
            depth_b += 1
        elif ch == "[":
            if depth_b == 0:
                break
            depth_b -= 1
        elif ch == "}":
            depth_c += 1
        elif ch == "{":
            if depth_c == 0:
                open_c = k
                break
            depth_c -= 1
        k -= 1
    if open_c == -1:
        return None
    close_c = _scan_balanced(fn_body, open_c, "{", "}")
    if close_c == -1 or close_c < cur_e:
        return None
    if fn_body[cur_e:close_c].strip() != "":
        return None
    if _block_tail_expr(fn_body[open_c + 1 : cur_s], has_following_expr=True).strip() != "":
        return None
    pk = open_c - 1
    while pk >= 0 and fn_body[pk].isspace():
        pk -= 1
    if pk >= 0 and _is_ident_cont(fn_body[pk]):
        w_i = pk
        while w_i >= 0 and _is_ident_cont(fn_body[w_i]):
            w_i -= 1
        kw = fn_body[w_i + 1 : pk + 1]
        if kw in ("unsafe", "const", "async"):
            return (w_i + 1, close_c + 1)
        if kw == "match":
            after_c = _skip_ws_clean(fn_body, close_c + 1)
            if after_c < n_body and fn_body[after_c] == "{":
                return (open_c, close_c + 1)
        if kw == "else":
            # Scan backwards to the matching `if` header; assume block belongs to `if`/`else`.
            scan_k = w_i
            while scan_k >= 0 and fn_body[scan_k].isspace():
                scan_k -= 1
            if scan_k >= 0 and fn_body[scan_k] == "}":
                b2_open = _scan_delim_back(fn_body, scan_k, "{", "}")
                if b2_open != -1:
                    # Find leading `if` keyword before the chain (monotone backward progress).
                    cur_head = b2_open
                    for _ in range(len(fn_body) + 1):
                        h_k = cur_head - 1
                        d_p = d_br = 0
                        found_if = -1
                        while h_k >= 0:
                            c2 = fn_body[h_k]
                            if c2 == ")":
                                d_p += 1
                            elif c2 == "(":
                                d_p = max(0, d_p - 1)
                            elif c2 == "]":
                                d_br += 1
                            elif c2 == "[":
                                d_br = max(0, d_br - 1)
                            elif c2 in (";", "{", "}", "=") and d_p == 0 and d_br == 0:
                                break
                            h_k -= 1
                        seg = fn_body[h_k + 1 : cur_head]
                        m_if = re.search(rf"(?<!{_IDENT_CONT_CLS})if(?!{_IDENT_CONT_CLS})", seg)
                        if not m_if:
                            return None
                        if_idx = h_k + 1 + m_if.start()
                        pk_if = if_idx - 1
                        while pk_if >= 0 and fn_body[pk_if].isspace():
                            pk_if -= 1
                        if pk_if >= 0 and _is_ident_cont(fn_body[pk_if]):
                            ew_i = pk_if
                            while ew_i >= 0 and _is_ident_cont(fn_body[ew_i]):
                                ew_i -= 1
                            if fn_body[ew_i + 1 : pk_if + 1] == "else":
                                ek = ew_i
                                while ek >= 0 and fn_body[ek].isspace():
                                    ek -= 1
                                if ek >= 0 and fn_body[ek] == "}":
                                    prev_b = _scan_delim_back(fn_body, ek, "{", "}")
                                    if prev_b != -1:
                                        cur_head = prev_b
                                        continue
                        found_if = if_idx
                        break
                    if found_if != -1:
                        return (found_if, close_c + 1)
            return None
        return None
    is_dotdot = (
        pk >= 1
        and fn_body[pk - 1 : pk + 1] == ".."
        and (pk < 2 or fn_body[pk - 2] != ".")
    )
    if pk >= 0 and not is_dotdot and fn_body[pk] not in (";", "{", "(", "=", ">", ","):
        return None
    if pk >= 0 and fn_body[pk] == ">" and not (pk >= 1 and fn_body[pk - 1 : pk + 1] == "=>"):
        return None
    return (open_c, close_c + 1)


def _extract_struct_literal_path(fn_body: str, open_pos: int) -> tuple[list[str], bool]:
    """Given `fn_body[open_pos] == '{'` of a struct literal, extract `(segs, has_leading)`."""
    segs: list[str] = []
    k = open_pos - 1
    while True:
        while k >= 0 and fn_body[k].isspace():
            k -= 1
        if k < 0:
            break
        if fn_body[k] == ">":
            p_open = _scan_angle_back(fn_body, k)
            if p_open == -1:
                return ([], False)
            pk = p_open - 1
            while pk >= 0 and fn_body[pk].isspace():
                pk -= 1
            if pk >= 1 and fn_body[pk - 1 : pk + 1] == "::":
                k = pk - 2
                continue
            k = pk
            continue
        if not _is_ident_cont(fn_body[k]):
            return ([], False)
        end_seg = k + 1
        while k >= 0 and _is_ident_cont(fn_body[k]):
            k -= 1
        seg = fn_body[k + 1 : end_seg]
        is_raw_seg = (
            k >= 1
            and fn_body[k - 1 : k + 1] == "r#"
            and (k - 1 == 0 or not _is_ident_cont(fn_body[k - 2]))
        )
        if is_raw_seg:
            k -= 2
        if (
            segs
            and not is_raw_seg
            and seg
            in (
                "return",
                "else",
                "match",
                "if",
                "while",
                "for",
                "loop",
                "unsafe",
                "async",
                "const",
                "move",
                "yield",
                "break",
                "in",
                "box",
            )
        ):
            return (segs, True)
        segs.insert(0, seg)
        pk = k
        while pk >= 0 and fn_body[pk].isspace():
            pk -= 1
        if pk >= 1 and fn_body[pk - 1 : pk + 1] == "::":
            k = pk - 2
            while k >= 0 and fn_body[k].isspace():
                k -= 1
            if k < 0 or (not _is_ident_cont(fn_body[k]) and fn_body[k] != ">"):
                return (segs, True)
            continue
        return (segs, False)
    return (segs, False)


def _expr_span_is_self_struct_update_base(
    fn_body: str,
    s: int,
    e: int,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    """Return True iff `[s, e)` supplies the `..base` struct-update expression of a `Self`/`impl_target` literal."""
    if not impl_target:
        return False
    cur_s, cur_e = s, e
    n_body = len(fn_body)
    for _ in range(n_body + 1):
        q = cur_s - 1
        while q >= 0 and fn_body[q].isspace():
            q -= 1
        if q >= 1 and fn_body[q - 1 : q + 1] == ".." and (q < 2 or fn_body[q - 2] != "."):
            pq = q - 2
            while pq >= 0 and fn_body[pq].isspace():
                pq -= 1
            if pq >= 0 and fn_body[pq] in (",", "{"):
                m_close = re.match(r"^\s*,?\s*\}", fn_body[cur_e:])
                if m_close:
                    close_b = cur_e + m_close.end() - 1
                    open_b = _scan_delim_back(fn_body, close_b, "{", "}")
                    if (
                        open_b != -1
                        and open_b <= pq
                        and _is_struct_literal_open_brace(fn_body, open_b)
                    ):
                        s_segs, s_lead = _extract_struct_literal_path(fn_body, open_b)
                        return _path_matches_target(
                            s_segs,
                            impl_target,
                            cur_mod,
                            aliases,
                            s_lead,
                            mod_exports,
                            target_cands,
                        )
            return False
        next_span = _climb_enclosing_branch(fn_body, cur_s, cur_e)
        if (
            next_span is None
            or next_span == (cur_s, cur_e)
            or next_span[0] > cur_s
            or next_span[1] < cur_e
        ):
            return False
        cur_s, cur_e = next_span
    return False


def _strip_match_arm_guard(raw_pat: str) -> str:
    """Remove trailing top-level `if <guard>` from a match arm pattern before `=>`."""
    n = len(raw_pat)
    dp = db = dc = da = 0
    k = 0
    while k < n:
        if raw_pat[k] == "'":
            nk = _skip_char_literal(raw_pat, k)
            if nk > k:
                k = nk
                continue
        if k + 1 < n and raw_pat[k : k + 2] in ("->", "=>"):
            k += 2
            continue
        ch = raw_pat[k]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0:
            if ch == "<":
                da += 1
            elif ch == ">" and da > 0:
                da -= 1
            elif (
                da == 0
                and raw_pat[k : k + 2] == "if"
                and (k == 0 or not _is_ident_cont(raw_pat[k - 1]))
                and (k + 2 >= n or not _is_ident_cont(raw_pat[k + 2]))
            ):
                return raw_pat[:k]
        k += 1
    return raw_pat


def _extract_whole_scrutinee_bindings(raw_pat: str) -> list[str]:
    """Return binder names in `raw_pat` that bind the entire scrutinee value directly."""
    or_parts = _split_top_level_or(raw_pat.strip())
    if len(or_parts) > 1:
        names: list[str] = []
        for part in or_parts:
            for nm in _extract_whole_scrutinee_bindings(part):
                if nm not in names:
                    names.append(nm)
        return names
    p = raw_pat.strip()
    while p:
        if p.startswith("(") and _scan_balanced(p, 0, "(", ")") == len(p) - 1:
            p = p[1:-1].strip()
            continue
        m_mut = re.match(r"^mut\s+", p)
        if m_mut:
            p = p[m_mut.end() :].strip()
            continue
        m_at = re.match(
            rf"^((?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*))\s*@\s*(.+)$",
            p,
            flags=re.S,
        )
        if m_at:
            is_raw = m_at.group(1).startswith("r#")
            nm = m_at.group(2)
            if (is_raw or nm not in ("_", "true", "false", "self", "Self")) and nm:
                return [nm]
            return []
        m_bare = re.fullmatch(rf"(?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*)", p)
        if m_bare:
            is_raw = p.startswith("r#")
            nm = m_bare.group(1)
            if is_raw or nm not in ("_", "true", "false", "self", "Self", "None"):
                return [nm]
        break
    return []


def _arm_body_returns_var(
    arm_body: str,
    bind_name: str,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
    require_explicit_return: bool = False,
) -> bool:
    if not bind_name or not arm_body.strip():
        return False
    bindings, by_let_pos, decl_ident_spans = _collect_let_bindings(arm_body)
    pat = re.compile(
        rf"(?<!{_IDENT_CONT_CLS})(?<!r#)(?:r#)?{re.escape(bind_name)}(?!{_IDENT_CONT_CLS}|!)"
    )
    ret_check = (
        _expr_span_in_explicit_return if require_explicit_return else _expr_span_in_return_pos
    )
    arm_returned: set[int] = set()
    if bindings:
        by_name_arm: dict[str, re.Pattern[str]] = {}
        for _lp, _as, _se, vn, _ann in bindings:
            if vn not in by_name_arm:
                by_name_arm[vn] = re.compile(
                    rf"(?<!{_IDENT_CONT_CLS})(?<!r#)(?:r#)?{re.escape(vn)}(?!{_IDENT_CONT_CLS}|!)"
                )
        for bid, (_lp, a_s, s_e, vn, _ann) in enumerate(bindings):
            if a_s >= s_e:
                continue
            for mv in by_name_arm[vn].finditer(arm_body, a_s, s_e):
                if _is_non_local_ident_use(arm_body, mv.start(), mv.end(), decl_ident_spans):
                    continue
                if _resolve_binding(bindings, mv.start(), vn) != bid:
                    continue
                if ret_check(
                    arm_body, mv.start(), mv.end()
                ) or _expr_span_is_self_struct_update_base(
                    arm_body,
                    mv.start(),
                    mv.end(),
                    impl_target,
                    cur_mod,
                    aliases,
                    mod_exports,
                    target_cands,
                ):
                    arm_returned.add(bid)
                    break
        changed = True
        while changed:
            changed = False
            for bid, (_lp, a_s, s_e, vn, _ann) in enumerate(bindings):
                if bid in arm_returned or a_s >= s_e:
                    continue
                for mv in by_name_arm[vn].finditer(arm_body, a_s, s_e):
                    if _is_non_local_ident_use(arm_body, mv.start(), mv.end(), decl_ident_spans):
                        continue
                    if _resolve_binding(bindings, mv.start(), vn) != bid:
                        continue
                    if _expr_span_is_rhs_for(
                        arm_body,
                        mv.start(),
                        mv.end(),
                        impl_target,
                        arm_returned,
                        bindings,
                        by_let_pos,
                        cur_mod,
                        aliases,
                        mod_exports,
                        target_cands,
                    ):
                        arm_returned.add(bid)
                        changed = True
                        break
    for mv in pat.finditer(arm_body):
        if _is_non_local_ident_use(arm_body, mv.start(), mv.end(), decl_ident_spans):
            continue
        if bindings and _resolve_binding(bindings, mv.start(), bind_name) is not None:
            continue
        after_mv = _skip_ws_clean(arm_body, mv.end())
        if after_mv < len(arm_body) and arm_body[after_mv] == "(":
            continue
        if ret_check(arm_body, mv.start(), mv.end()):
            return True
        if _expr_span_is_self_struct_update_base(
            arm_body,
            mv.start(),
            mv.end(),
            impl_target,
            cur_mod,
            aliases,
            mod_exports,
            target_cands,
        ):
            return True
        if arm_returned and _expr_span_is_rhs_for(
            arm_body,
            mv.start(),
            mv.end(),
            impl_target,
            arm_returned,
            bindings,
            by_let_pos,
            cur_mod,
            aliases,
            mod_exports,
            target_cands,
        ):
            return True
    return False


def _expr_span_is_self_match_scrutinee(
    fn_body: str,
    s: int,
    e: int,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    returned_vars: set[int] | set[str] | None = None,
    bindings: list[tuple[int, int, int, str, str | None]] | None = None,
    by_let_pos: dict[int, int] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    """Return True if `[s, e)` is the scrutinee of `match <expr> { <SelfPat|pass-through> => ... }`."""
    if not impl_target:
        return False
    cur_s, cur_e = s, e
    n_body = len(fn_body)
    for _ in range(n_body + 1):
        q = cur_s - 1
        while q >= 0 and fn_body[q].isspace():
            q -= 1
        after_e = _skip_ws_clean(fn_body, cur_e)
        if (
            q >= 0
            and after_e < n_body
            and fn_body[after_e] == "{"
            and re.search(rf"(?<!{_IDENT_CONT_CLS})(?<!r#)match$", fn_body[: q + 1])
        ):
            before_m = q - 4
            bm = before_m - 1
            while bm >= 0 and fn_body[bm].isspace():
                bm -= 1
            if not (bm >= 0 and (fn_body[bm] == "." or fn_body[max(0, bm - 1) : bm + 1] == "::")):
                m_close = _scan_balanced(fn_body, after_e, "{", "}")
                if m_close != -1:
                    match_start = before_m
                    match_end = m_close + 1
                    mrs_cache: bool | None = None

                    def _match_returns_self() -> bool:
                        nonlocal mrs_cache
                        if mrs_cache is None:
                            mrs_cache = (
                                _expr_span_in_return_pos(fn_body, match_start, match_end)
                                or _expr_span_is_self_struct_update_base(
                                    fn_body,
                                    match_start,
                                    match_end,
                                    impl_target,
                                    cur_mod,
                                    aliases,
                                    mod_exports,
                                    target_cands,
                                )
                                or (
                                    returned_vars is not None
                                    and _expr_span_is_rhs_for(
                                        fn_body,
                                        match_start,
                                        match_end,
                                        impl_target,
                                        returned_vars,
                                        bindings,
                                        by_let_pos,
                                        cur_mod,
                                        aliases,
                                        mod_exports,
                                        target_cands,
                                    )
                                )
                            )
                        return mrs_cache

                    dp = db = dc = 0
                    in_pat = True
                    arm_start = after_e + 1
                    arm_body_start = -1
                    pending_whole_binds: list[str] = []

                    def _arm_binds_returned_self(arm_end_idx: int) -> bool:
                        if not pending_whole_binds or arm_body_start == -1:
                            return False
                        req_explicit = not _match_returns_self()
                        arm_slice = fn_body[arm_body_start:arm_end_idx]
                        return any(
                            _arm_body_returns_var(
                                arm_slice,
                                bn,
                                impl_target,
                                cur_mod,
                                aliases,
                                mod_exports,
                                target_cands,
                                require_explicit_return=req_explicit,
                            )
                            for bn in pending_whole_binds
                        )

                    idx = after_e + 1
                    while idx < m_close:
                        if fn_body[idx] == "'":
                            ni = _skip_char_literal(fn_body, idx)
                            if ni > idx:
                                idx = ni
                                continue
                        ch = fn_body[idx]
                        if in_pat:
                            if idx + 1 < m_close and fn_body[idx : idx + 2] == "->" and dp == 0 and db == 0:
                                idx += 2
                                continue
                            if ch == "(":
                                dp += 1
                            elif ch == ")" and dp > 0:
                                dp -= 1
                            elif ch == "[":
                                db += 1
                            elif ch == "]" and db > 0:
                                db -= 1
                            elif ch == "{":
                                dc += 1
                            elif ch == "}" and dc > 0:
                                dc -= 1
                            elif dp == 0 and db == 0 and dc == 0 and fn_body[idx : idx + 2] == "=>":
                                arm_pat = _strip_match_arm_guard(fn_body[arm_start:idx])
                                if _pat_invokes_self_ctor(
                                    arm_pat,
                                    impl_target,
                                    cur_mod,
                                    aliases,
                                    mod_exports,
                                    target_cands,
                                ):
                                    return True
                                pending_whole_binds = _extract_whole_scrutinee_bindings(arm_pat)
                                arm_body_start = idx + 2
                                in_pat = False
                                idx += 2
                                continue
                        else:
                            if ch == "(":
                                dp += 1
                            elif ch == ")" and dp > 0:
                                dp -= 1
                            elif ch == "[":
                                db += 1
                            elif ch == "]" and db > 0:
                                db -= 1
                            elif ch == "{":
                                dc += 1
                            elif ch == "}":
                                if dc > 0:
                                    dc -= 1
                                    if dp == 0 and db == 0 and dc == 0:
                                        nxt = _skip_ws_clean(fn_body, idx + 1)
                                        if nxt < m_close:
                                            if fn_body[nxt] == ",":
                                                if _arm_binds_returned_self(nxt):
                                                    return True
                                                pending_whole_binds = []
                                                arm_body_start = -1
                                                arm_start = nxt + 1
                                                in_pat = True
                                                idx = nxt + 1
                                                continue
                                            if fn_body[nxt] not in (".", "?", ";", "=", "+", "-", "*", "/", "&", "|"):
                                                if _arm_binds_returned_self(idx + 1):
                                                    return True
                                                pending_whole_binds = []
                                                arm_body_start = -1
                                                arm_start = idx + 1
                                                in_pat = True
                            elif ch == "," and dp == 0 and db == 0 and dc == 0:
                                if _arm_binds_returned_self(idx):
                                    return True
                                pending_whole_binds = []
                                arm_body_start = -1
                                arm_start = idx + 1
                                in_pat = True
                        idx += 1
                    if not in_pat and _arm_binds_returned_self(m_close):
                        return True
            return False
        next_span = _climb_enclosing_branch(fn_body, cur_s, cur_e)
        if (
            next_span is None
            or next_span == (cur_s, cur_e)
            or next_span[0] > cur_s
            or next_span[1] < cur_e
        ):
            return False
        cur_s, cur_e = next_span
    return False


def _extract_cond_let_pat(stmt_prefix: str) -> tuple[str, int] | None:
    """Return `(pat_src, let_offset_in_prefix)` for the last top-level `if let` / `while let` / `&& let`."""
    n = len(stmt_prefix)
    dp = db = dc = 0
    k = 0
    last_hit: tuple[int, int] | None = None
    while k < n:
        if stmt_prefix[k] == "'":
            nk = _skip_char_literal(stmt_prefix, k)
            if nk > k:
                k = nk
                continue
        ch = stmt_prefix[k]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0:
            if (
                stmt_prefix[k : k + 3] == "let"
                and (k == 0 or not _is_ident_cont(stmt_prefix[k - 1]))
                and (k + 3 >= n or not _is_ident_cont(stmt_prefix[k + 3]))
                and (k < 2 or stmt_prefix[k - 2 : k] != "r#")
            ):
                bk = k - 1
                while bk >= 0 and stmt_prefix[bk].isspace():
                    bk -= 1
                ok = False
                if bk >= 1 and stmt_prefix[bk - 1 : bk + 1] == "&&":
                    ok = True
                elif bk >= 0 and _is_ident_cont(stmt_prefix[bk]):
                    wk = bk
                    while wk >= 0 and _is_ident_cont(stmt_prefix[wk]):
                        wk -= 1
                    prev_kw = stmt_prefix[wk + 1 : bk + 1]
                    if prev_kw in ("if", "while") and (wk < 1 or stmt_prefix[wk - 1 : wk + 1] != "r#"):
                        ok = True
                if ok:
                    last_hit = (k, k + 3)
        k += 1
    if last_hit is None:
        return None
    let_off, pat_s = last_hit
    return (stmt_prefix[pat_s:].strip(), let_off)


def _climb_enclosing_branch(fn_body: str, cur_s: int, cur_e: int) -> tuple[int, int] | None:
    """Step outward from a value inside an `if { ... }`, `else`, or `match` arm to the full expression."""
    outer = _unwrap_group_or_block_once(fn_body, cur_s, cur_e)
    if outer is not None:
        return outer
    n_body = len(fn_body)
    # Check `if <cond> { cur } [else if ...]* [else { ... }]`.
    depth_p = depth_b = depth_c = 0
    k = cur_s - 1
    open_c = -1
    while k >= 0:
        ch = fn_body[k]
        if ch == ")":
            depth_p += 1
        elif ch == "(":
            if depth_p == 0:
                break
            depth_p -= 1
        elif ch == "]":
            depth_b += 1
        elif ch == "[":
            if depth_b == 0:
                break
            depth_b -= 1
        elif ch == "}":
            depth_c += 1
        elif ch == "{":
            if depth_c == 0:
                open_c = k
                break
            depth_c -= 1
        k -= 1
    if open_c != -1:
        close_c = _scan_balanced(fn_body, open_c, "{", "}")
        if close_c != -1 and close_c >= cur_e and fn_body[cur_e:close_c].strip() == "" and _block_tail_expr(fn_body[open_c + 1 : cur_s]).strip() == "":
            # Walk back across header before `open_c` for `if`.
            h_k = open_c - 1
            d_p = d_br = 0
            while h_k >= 0:
                c2 = fn_body[h_k]
                if c2 == ")":
                    d_p += 1
                elif c2 == "(":
                    d_p = max(0, d_p - 1)
                elif c2 == "]":
                    d_br += 1
                elif c2 == "[":
                    d_br = max(0, d_br - 1)
                elif c2 in (";", "{", "}", "=") and d_p == 0 and d_br == 0:
                    break
                h_k -= 1
            seg = fn_body[h_k + 1 : open_c]
            m_if = re.search(rf"(?<!{_IDENT_CONT_CLS})if(?!{_IDENT_CONT_CLS})", seg)
            if m_if:
                if_start = h_k + 1 + m_if.start()
                # Walk backward across earlier `else if` if present.
                while True:
                    pk_if = if_start - 1
                    while pk_if >= 0 and fn_body[pk_if].isspace():
                        pk_if -= 1
                    if pk_if >= 0 and _is_ident_cont(fn_body[pk_if]):
                        ew = pk_if
                        while ew >= 0 and _is_ident_cont(fn_body[ew]):
                            ew -= 1
                        if fn_body[ew + 1 : pk_if + 1] == "else":
                            ek = ew
                            while ek >= 0 and fn_body[ek].isspace():
                                ek -= 1
                            if ek >= 0 and fn_body[ek] == "}":
                                pb = _scan_delim_back(fn_body, ek, "{", "}")
                                if pb != -1:
                                    hk2 = pb - 1
                                    dp2 = db2 = 0
                                    while hk2 >= 0:
                                        cc = fn_body[hk2]
                                        if cc == ")":
                                            dp2 += 1
                                        elif cc == "(":
                                            dp2 = max(0, dp2 - 1)
                                        elif cc == "]":
                                            db2 += 1
                                        elif cc == "[":
                                            db2 = max(0, db2 - 1)
                                        elif cc in (";", "{", "}", "=") and dp2 == 0 and db2 == 0:
                                            break
                                        hk2 -= 1
                                    m_pif = re.search(rf"(?<!{_IDENT_CONT_CLS})if(?!{_IDENT_CONT_CLS})", fn_body[hk2 + 1 : pb])
                                    if m_pif:
                                        if_start = hk2 + 1 + m_pif.start()
                                        continue
                    break
                # Walk forward across trailing `else [if ...] { ... }` chains.
                if_end = close_c + 1
                while True:
                    fw = _skip_ws_clean(fn_body, if_end)
                    m_el = re.match(rf"else(?!{_IDENT_CONT_CLS})", fn_body[fw:])
                    if not m_el:
                        break
                    pos = _skip_ws_clean(fn_body, fw + 4)
                    if fn_body[pos : pos + 2] == "if" and (pos + 2 >= n_body or not _is_ident_cont(fn_body[pos + 2])):
                        pos += 2
                        dp3 = db3 = dc3 = 0
                        while pos < n_body:
                            c3 = fn_body[pos]
                            if c3 == "(":
                                dp3 += 1
                            elif c3 == ")":
                                dp3 = max(0, dp3 - 1)
                            elif c3 == "[":
                                db3 += 1
                            elif c3 == "]":
                                db3 = max(0, db3 - 1)
                            elif c3 == "{":
                                if dp3 == 0 and db3 == 0 and dc3 == 0:
                                    break
                                dc3 += 1
                            elif c3 == "}":
                                dc3 = max(0, dc3 - 1)
                            pos += 1
                    if pos < n_body and fn_body[pos] == "{":
                        nb = _scan_balanced(fn_body, pos, "{", "}")
                        if nb == -1:
                            break
                        if_end = nb + 1
                        continue
                    break
                return (if_start, if_end)
    # Check `match <scrutinee> { ... => cur , ... }`.
    dp = db = dc = 0
    k = cur_s - 1
    found_arrow = False
    while k >= 0:
        ch = fn_body[k]
        if ch == ")":
            dp += 1
        elif ch == "(":
            if dp == 0:
                break
            dp -= 1
        elif ch == "]":
            db += 1
        elif ch == "[":
            if db == 0:
                break
            db -= 1
        elif ch == "}":
            dc += 1
        elif ch == "{":
            if dc == 0:
                break
            dc -= 1
        elif ch in (",", ";") and dp == 0 and db == 0 and dc == 0:
            break
        elif k >= 1 and fn_body[k - 1 : k + 1] == "=>" and dp == 0 and db == 0 and dc == 0:
            found_arrow = True
            k -= 2
            break
        k -= 1
    if found_arrow:
        dp = db = dc = 0
        m_open = -1
        while k >= 0:
            ch = fn_body[k]
            if ch == ")":
                dp += 1
            elif ch == "(":
                if dp == 0:
                    break
                dp -= 1
            elif ch == "]":
                db += 1
            elif ch == "[":
                if db == 0:
                    break
                db -= 1
            elif ch == "}":
                dc += 1
            elif ch == "{":
                if dc == 0:
                    m_open = k
                    break
                dc -= 1
            k -= 1
        if m_open != -1:
            m_close = _scan_balanced(fn_body, m_open, "{", "}")
            if m_close != -1 and m_close >= cur_e:
                aft = fn_body[cur_e:m_close].strip()
                if aft == "" or aft.startswith(","):
                    if aft.startswith(","):
                        pass
                    # Locate `match` keyword before `m_open`.
                    hk = m_open - 1
                    dp2 = db2 = 0
                    while hk >= 0:
                        cc = fn_body[hk]
                        if cc == ")":
                            dp2 += 1
                        elif cc == "(":
                            dp2 = max(0, dp2 - 1)
                        elif cc == "]":
                            db2 += 1
                        elif cc == "[":
                            db2 = max(0, db2 - 1)
                        elif cc in (";", "{", "}", "=") and dp2 == 0 and db2 == 0:
                            break
                        hk -= 1
                    m_match = re.search(rf"(?<!{_IDENT_CONT_CLS})match(?!{_IDENT_CONT_CLS})", fn_body[hk + 1 : m_open])
                    if m_match:
                        return (hk + 1 + m_match.start(), m_close + 1)
    return None


def _is_struct_literal_open_brace(fn_body: str, open_pos: int) -> bool:
    """Return True if `{` at `open_pos` opens a struct literal (`Path { ... }`), not a block."""
    if open_pos <= 0 or fn_body[open_pos] != "{":
        return False
    pk = open_pos - 1
    while pk >= 0 and fn_body[pk].isspace():
        pk -= 1
    if pk < 0:
        return False
    if fn_body[pk] == ">":
        if pk >= 1 and fn_body[pk - 1 : pk + 1] == "=>":
            return False
    elif _is_ident_cont(fn_body[pk]):
        wk = pk
        while wk >= 0 and _is_ident_cont(fn_body[wk]):
            wk -= 1
        word = fn_body[wk + 1 : pk + 1]
        if word in ("else", "loop", "unsafe", "try", "async", "const", "do", "match", "if", "while", "for", "return", "break", "yield"):
            return False
    else:
        return False

    dp = db = dc = 0
    i = pk
    seg_start = 0
    while i >= 0:
        ch = fn_body[i]
        if ch == ")":
            dp += 1
        elif ch == "(" and dp > 0:
            dp -= 1
        elif ch == "]":
            db += 1
        elif ch == "[" and db > 0:
            db -= 1
        elif ch == "}":
            dc += 1
        elif ch == "{" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0:
            if ch in (";", "{", "}", ",", "(", "["):
                seg_start = i + 1
                break
            if i >= 1 and fn_body[i - 1 : i + 1] == "=>":
                seg_start = i + 1
                break
            if (
                ch == "="
                and not (i >= 1 and fn_body[i - 1] in ("=", "!", "<", ">"))
                and not (i + 1 < len(fn_body) and fn_body[i + 1] == "=")
            ):
                seg_start = i + 1
                break
        i -= 1
    header = fn_body[seg_start:open_pos]
    return re.search(rf"(?<!{_IDENT_CONT_CLS})(?:if|match|while|for)(?!{_IDENT_CONT_CLS})", header) is None


def _expr_span_in_explicit_return(fn_body: str, s: int, e: int) -> bool:
    cur_s, cur_e = s, e
    for _ in range(len(fn_body) + 1):
        q = cur_s - 1
        while q >= 0 and fn_body[q].isspace():
            q -= 1
        tail_stmt_end = re.match(r"^\s*(?:[;,]|$|\})", fn_body[cur_e:]) is not None
        if q >= 0 and re.search(rf"(?<!{_IDENT_CONT_CLS})return\s*$", fn_body[: q + 1]) and tail_stmt_end:
            return True
        next_span = _climb_enclosing_branch(fn_body, cur_s, cur_e)
        if (
            next_span is None
            or next_span == (cur_s, cur_e)
            or next_span[0] > cur_s
            or next_span[1] < cur_e
        ):
            return False
        cur_s, cur_e = next_span
    return False


def _expr_span_in_return_pos(fn_body: str, s: int, e: int) -> bool:
    cur_s, cur_e = s, e
    for _ in range(len(fn_body) + 1):
        q = cur_s - 1
        while q >= 0 and fn_body[q].isspace():
            q -= 1
        tail = fn_body[cur_e:].strip()
        tail_is_ret_pos = re.fullmatch(r"(?:[;,]\s*)?(?:\}\s*)*", tail) is not None
        tail_stmt_end = re.match(r"^\s*(?:[;,]|$|\})", fn_body[cur_e:]) is not None
        if q >= 0 and re.search(rf"(?<!{_IDENT_CONT_CLS})return\s*$", fn_body[: q + 1]) and tail_stmt_end:
            return True
        if (q < 0 or fn_body[q] not in (":", "=")) and tail_is_ret_pos:
            if q >= 0 and (fn_body[q] == "," or (fn_body[q] == "{" and _is_struct_literal_open_brace(fn_body, q))):
                return False
            if q >= 0 and _is_ident_cont(fn_body[q]):
                wk = q
                while wk >= 0 and _is_ident_cont(fn_body[wk]):
                    wk -= 1
                if fn_body[wk + 1 : q + 1] not in _EXPR_PREFIX_WORDS:
                    return False
            elif q >= 0 and fn_body[q] in (".", "+", "-", "*", "/", "%", "&", "|", "^", "<", ">"):
                if not (fn_body[q] == ">" and q >= 1 and fn_body[q - 1 : q + 1] == "=>"):
                    return False
            return True
        next_span = _climb_enclosing_branch(fn_body, cur_s, cur_e)
        if (
            next_span is None
            or next_span == (cur_s, cur_e)
            or next_span[0] > cur_s
            or next_span[1] < cur_e
        ):
            return False
        cur_s, cur_e = next_span
    return False


def _stmt_prefix_start(fn_body: str, eq_pos: int) -> int:
    """Scan backward from an `=` token at depth 0 to the beginning of its enclosing statement."""
    dp = db = dc = 0
    i = eq_pos - 1
    while i >= 0:
        ch = fn_body[i]
        if ch == ")":
            dp += 1
        elif ch == "(" and dp > 0:
            dp -= 1
        elif ch == "]":
            db += 1
        elif ch == "[" and db > 0:
            db -= 1
        elif ch == "}":
            if dp == 0 and db == 0 and dc == 0:
                tail_s = fn_body[i + 1 : eq_pos].lstrip()
                is_single_colon = tail_s.startswith(":") and not tail_s.startswith("::")
                if tail_s and not is_single_colon and not tail_s.startswith((".", ",", ">")):
                    return i + 1
            dc += 1
        elif ch == "{":
            if dc > 0:
                dc -= 1
            elif dp == 0 and db == 0:
                return i + 1
        elif ch == ";" and dp == 0 and db == 0 and dc == 0:
            return i + 1
        i -= 1
    return 0


_NON_DEFAULTING_STD_CONTAINERS = frozenset({
    "Option",
    "Vec",
    "VecDeque",
    "LinkedList",
    "BinaryHeap",
    "BTreeSet",
    "BTreeMap",
    "HashSet",
    "HashMap",
    "PhantomData",
    "OnceCell",
    "OnceLock",
    "Weak",
})

_PAT_SKIP_KW = frozenset({
    "_",
    "ref",
    "mut",
    "box",
    "true",
    "false",
    "Self",
    "self",
    "super",
    "crate",
    "in",
    "if",
    "else",
    "let",
    "while",
    "for",
    "match",
    "loop",
    "where",
    "as",
    "const",
    "unsafe",
    "async",
    "move",
    "dyn",
})


def _extract_pattern_bindings(pat_text: str, base_off: int) -> list[tuple[int, int, str]]:
    """Extract bound variable `(start, end, ident)` tuples from a Rust pattern slice."""
    out: list[tuple[int, int, str]] = []
    n = len(pat_text)
    scope_stack: list[str] = []
    prev_kw = ""
    i = 0
    while i < n:
        ch = pat_text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "'":
            ni = _skip_char_literal(pat_text, i)
            if ni > i:
                prev_kw = ""
                i = ni
                continue
            i += 1
            ml = _IDENT_WORD_RE.match(pat_text, i)
            if ml:
                i = ml.end()
            prev_kw = ""
            continue
        if ch in "([{":
            scope_stack.append(ch)
            prev_kw = ""
            i += 1
            continue
        if ch in ")]}":
            if scope_stack:
                scope_stack.pop()
            prev_kw = ""
            i += 1
            continue
        if pat_text[i : i + 2] == "r#" or _IDENT_WORD_RE.match(pat_text, i):
            m = _IDENT_RAW_RE.match(pat_text, i)
            if m:
                s, e = m.start(), m.end()
                full = m.group(0)
                ident = m.group(1)
                is_raw = full.startswith("r#")
                bp = s - 1
                while bp >= 0 and pat_text[bp].isspace():
                    bp -= 1
                preceded_colon2 = bp >= 1 and pat_text[bp - 1 : bp + 1] == "::"
                ap = _skip_ws_clean(pat_text, e)
                followed_colon2 = pat_text[ap : ap + 2] == "::"
                followed_ctor = ap < n and pat_text[ap] in ("(", "{")
                in_struct_pat = bool(scope_stack and scope_stack[-1] == "{")
                followed_field_colon = (
                    in_struct_pat and ap < n and pat_text[ap] == ":" and not followed_colon2
                )
                is_unit_variant = (
                    (not is_raw)
                    and ident[0].isupper()
                    and prev_kw not in ("mut", "ref")
                    and (ap >= n or pat_text[ap] != "@")
                )
                if not is_raw and ident in _PAT_SKIP_KW:
                    prev_kw = ident
                else:
                    if (
                        not preceded_colon2
                        and not followed_colon2
                        and not followed_ctor
                        and not followed_field_colon
                        and not is_unit_variant
                    ):
                        out.append((base_off + s, base_off + e, ident))
                    prev_kw = ""
                i = e
                continue
        if ch not in ",|@&*":
            prev_kw = ""
        i += 1
    return out


def _find_control_body_brace(fn_body: str, expr_start: int) -> int:
    """Find opening `{` of an `if let` / `while let` / `for` body, skipping block-structured scrutinees."""
    n = len(fn_body)
    s0 = _skip_ws_clean(fn_body, expr_start)
    dp = db = 0
    i = s0
    last_sig_ch = ""
    while i < n:
        ch = fn_body[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "'":
            ni = _skip_char_literal(fn_body, i)
            if ni > i:
                last_sig_ch = "'"
                i = ni
                continue
        if ch == "(":
            dp += 1
            last_sig_ch = "("
        elif ch == ")" and dp > 0:
            dp -= 1
            last_sig_ch = ")"
        elif ch == "[":
            db += 1
            last_sig_ch = "["
        elif ch == "]" and db > 0:
            db -= 1
            last_sig_ch = "]"
        elif dp == 0 and db == 0:
            if fn_body[i : i + 2] == "::":
                last_sig_ch = "::"
                i += 2
                continue
            if ch == "<" and last_sig_ch == "::":
                gt_pos = _consume_type_angles(fn_body, i)
                if gt_pos != -1:
                    last_sig_ch = "T"
                    i = gt_pos + 1
                    continue
            if ch == ";":
                return -1
            if ch != "{":
                can_start_expr = (
                    i == s0
                    or (
                        not _is_ident_cont(fn_body[i - 1])
                        and fn_body[max(0, i - 2) : i] != "::"
                        and fn_body[i - 1] != "."
                    )
                )
                if can_start_expr:
                    blk_end = _match_leading_block_stmt(fn_body, i)
                    if blk_end is not None:
                        last_sig_ch = "}"
                        i = blk_end
                        continue
            else:
                eb = _scan_balanced(fn_body, i, "{", "}")
                if eb == -1:
                    return -1
                nxt = _skip_ws_clean(fn_body, eb + 1)
                is_postfix = (
                    nxt < n
                    and (
                        fn_body[nxt] in (".", "?", "+", "-", "*", "/", "%", "&", "|", "^", "<", ">", "=")
                        or re.match(rf"^as(?!{_IDENT_CONT_CLS})", fn_body[nxt:]) is not None
                    )
                )
                is_scrutinee_block = (
                    i == s0
                    or last_sig_ch in ("+", "-", "*", "/", "%", "&", "|", "^", "!", "=", "<", ">", ",", ":", "?")
                    or is_postfix
                )
                if is_scrutinee_block:
                    last_sig_ch = "}"
                    i = eb + 1
                    continue
                return i
            last_sig_ch = ch
        else:
            if ch == "{":
                eb = _scan_balanced(fn_body, i, "{", "}")
                if eb == -1:
                    return -1
                last_sig_ch = "}"
                i = eb + 1
                continue
            last_sig_ch = ch
        i += 1
    return -1


def _extract_pattern_typed_bindings(
    pat_text: str,
    base_off: int,
    ann: str | None,
) -> list[tuple[int, int, str, str | None]]:
    """Project element types from `ann` onto destructured pattern variables without tainting unrelated fields."""
    if ann is None or not ann.strip():
        return [(ps, pe, pname, None) for ps, pe, pname in _extract_pattern_bindings(pat_text, base_off)]

    n_p = len(pat_text)
    ls = 0
    while ls < n_p and pat_text[ls].isspace():
        ls += 1
    le = n_p
    while le > ls and pat_text[le - 1].isspace():
        le -= 1
    p = pat_text[ls:le]
    off = base_off + ls
    if not p:
        return []

    t = ann.strip()
    while t.startswith("(") and _scan_balanced(t, 0, "(", ")") == len(t) - 1:
        t_parts = _split_top_level_type(t[1:-1], ",")
        if len(t_parts) == 1:
            t = t[1:-1].strip()
        else:
            break

    # Unwrap reference patterns alongside one reference type layer.
    m_pref = re.match(r"^&\s*(?:mut\s+)?", p)
    if m_pref:
        m_tref = re.match(rf"^&\s*(?:'(?:r#)?{_IDENT_START_CLS}{_IDENT_CONT_CLS}*\s+)?(?:mut\s+)?(.+)$", t, flags=re.S)
        return _extract_pattern_typed_bindings(
            p[m_pref.end() :],
            off + m_pref.end(),
            m_tref.group(1).strip() if m_tref else None,
        )

    # Parenthesized grouping vs tuple pattern `(p0, p1, ...)`.
    if p.startswith("(") and _scan_balanced(p, 0, "(", ")") == len(p) - 1:
        inner_p = p[1:-1]
        p_raw = _split_top_level_type(inner_p, ",")
        if len(p_raw) == 1:
            return _extract_pattern_typed_bindings(inner_p, off + 1, t)
        p_slots: list[tuple[str, int]] = []
        cursor = off + 1
        for seg in p_raw:
            if seg.strip():
                p_slots.append((seg, cursor))
            cursor += len(seg) + 1
        if p_raw[-1].strip() == "" and len(p_slots) == 0:
            return []
        t_slots: list[str] | None = None
        if t.startswith("(") and _scan_balanced(t, 0, "(", ")") == len(t) - 1:
            t_raw = _split_top_level_type(t[1:-1], ",")
            if len(t_raw) >= 2:
                t_cand = [el.strip() for el in t_raw[:-1]] if t_raw[-1].strip() == "" else [el.strip() for el in t_raw]
                if all(t_cand):
                    t_slots = t_cand
        if t_slots is not None:
            rest_indices = [idx for idx, (seg, _so) in enumerate(p_slots) if seg.strip() == ".."]
            if not rest_indices and len(p_slots) == len(t_slots):
                out_t: list[tuple[int, int, str, str | None]] = []
                for (seg, so), ty_slot in zip(p_slots, t_slots):
                    out_t.extend(_extract_pattern_typed_bindings(seg, so, ty_slot))
                return out_t
            if len(rest_indices) == 1 and len(t_slots) >= len(p_slots) - 1:
                r_idx = rest_indices[0]
                out_t = []
                for j in range(r_idx):
                    seg, so = p_slots[j]
                    out_t.extend(_extract_pattern_typed_bindings(seg, so, t_slots[j]))
                tail_count = len(p_slots) - 1 - r_idx
                for k_off in range(tail_count):
                    seg, so = p_slots[r_idx + 1 + k_off]
                    out_t.extend(_extract_pattern_typed_bindings(seg, so, t_slots[len(t_slots) - tail_count + k_off]))
                return out_t
        return [(ps, pe, pname, None) for ps, pe, pname in _extract_pattern_bindings(p, off)]

    # Array / slice pattern `[p0, p1, ...]`.
    if p.startswith("[") and _scan_balanced(p, 0, "[", "]") == len(p) - 1:
        inner_p = p[1:-1]
        p_raw = _split_top_level_type(inner_p, ",")
        elem_ty: str | None = None
        if t.startswith("[") and _scan_balanced(t, 0, "[", "]") == len(t) - 1:
            arr_parts = _split_top_level_type(t[1:-1], ";")
            if len(arr_parts) == 2 and arr_parts[0].strip():
                elem_ty = arr_parts[0].strip()
            elif len(arr_parts) == 1 and arr_parts[0].strip():
                elem_ty = arr_parts[0].strip()
        if elem_ty is not None:
            out_a: list[tuple[int, int, str, str | None]] = []
            cursor = off + 1
            for seg in p_raw:
                seg_s = seg.strip()
                if seg_s and seg_s != "..":
                    if re.search(r"@\s*\.\.$", seg_s):
                        out_a.extend((ps, pe, pn, None) for ps, pe, pn in _extract_pattern_bindings(seg, cursor))
                    else:
                        out_a.extend(_extract_pattern_typed_bindings(seg, cursor, elem_ty))
                cursor += len(seg) + 1
            return out_a
        return [(ps, pe, pname, None) for ps, pe, pname in _extract_pattern_bindings(p, off)]

    # `@` subpattern binding: `ident @ subpat`.
    m_at = re.match(
        rf"^\s*(?:(?:ref\s+)?(?:mut\s+)?|(?:mut\s+)?)((?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*))\s*@\s*(.+)$",
        p,
        flags=re.S,
    )
    if m_at:
        bvars = _extract_pattern_bindings(p[: m_at.start(3)], off)
        res_at = [(ps, pe, pn, t) for ps, pe, pn in bvars]
        res_at.extend(_extract_pattern_typed_bindings(m_at.group(3), off + m_at.start(3), t))
        return res_at

    # Simple single-variable binding `[ref] [mut] ident`.
    if (
        re.fullmatch(
            rf"(?:(?:ref\s+)?(?:mut\s+)?|(?:mut\s+)?)(?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*)",
            p,
        )
        and len(_extract_pattern_bindings(p, off)) == 1
    ):
        return [(ps, pe, pn, t) for ps, pe, pn in _extract_pattern_bindings(p, off)]

    # Struct / tuple-struct / enum-variant / or-patterns: avoid propagating composite type to fields.
    return [(ps, pe, pname, None) for ps, pe, pname in _extract_pattern_bindings(p, off)]


def _split_top_level_type(text: str, sep: str) -> list[str]:
    """Split a Rust type string on `sep` at `()[]{}<>` depth 0 (skipping `->` and `=>`)."""
    parts: list[str] = []
    n = len(text)
    dp = db = dc = da = 0
    start = 0
    i = 0
    while i < n:
        if i + 1 < n and text[i : i + 2] in ("->", "=>"):
            i += 2
            continue
        ch = text[i]
        if ch == "'":
            ni = _skip_char_literal(text, i)
            if ni > i:
                i = ni
                continue
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif ch == "<":
            da += 1
        elif ch == ">" and da > 0:
            da -= 1
        elif ch == sep and dp == 0 and db == 0 and dc == 0 and da == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _consume_type_angles(text: str, lt_pos: int) -> int:
    """Find matching `>` for `<` at `lt_pos` in a Rust type, skipping `->` and `=>`."""
    n = len(text)
    dp = db = dc = da = 0
    i = lt_pos
    while i < n:
        if i + 1 < n and text[i : i + 2] in ("->", "=>"):
            i += 2
            continue
        ch = text[i]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif ch == "<":
            da += 1
        elif ch == ">":
            da -= 1
            if da == 0 and dp == 0 and db == 0 and dc == 0:
                return i
        i += 1
    return -1


def _ann_invokes_self_default(
    ann: str,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    """Return True iff `Default::default()` at type `ann` can invoke `Self::default()`."""
    if not impl_target:
        return False
    tgt_last = impl_target[-1]
    t = ann.strip()
    if not t:
        return False

    while t.startswith("(") and _scan_balanced(t, 0, "(", ")") == len(t) - 1:
        inner = t[1:-1]
        elems = _split_top_level_type(inner, ",")
        if len(elems) == 1:
            t = inner.strip()
            if not t:
                return False
            continue
        return any(
            _ann_invokes_self_default(
                el, impl_target, cur_mod, aliases, mod_exports, target_cands
            )
            for el in elems
            if el.strip()
        )

    if t.startswith("&") or t.startswith("*"):
        return False

    if t.startswith("[") and _scan_balanced(t, 0, "[", "]") == len(t) - 1:
        parts = _split_top_level_type(t[1:-1], ";")
        if len(parts) != 2:
            return False
        elem_ty, count_s = parts[0].strip(), parts[1].strip()
        count_norm = count_s.replace("_", "").removesuffix("usize").strip()
        if count_norm == "0":
            return False
        return _ann_invokes_self_default(
            elem_ty, impl_target, cur_mod, aliases, mod_exports, target_cands
        )

    lt_pos = -1
    dp = db = dc = 0
    k = 0
    nt = len(t)
    while k < nt:
        if k + 1 < nt and t[k : k + 2] in ("->", "=>"):
            k += 2
            continue
        ch = t[k]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif ch == "<" and dp == 0 and db == 0 and dc == 0:
            lt_pos = k
            break
        k += 1

    if lt_pos != -1:
        gt_pos = _consume_type_angles(t, lt_pos)
        head = t[:lt_pos].strip()
        while head.endswith("::"):
            head = head[:-2].strip()
        args_inner = t[lt_pos + 1 : gt_pos] if gt_pos != -1 else ""
    else:
        head = t
        args_inner = ""

    head_segs, head_lead = _extract_path_segs_ex(head)
    last_seg = head_segs[-1] if head_segs else head.split("::")[-1].strip().removeprefix("r#")
    if head_segs == ["Self"] and not head_lead:
        return True
    if head_segs and (
        len(head_segs) > 1
        or head_lead
        or (aliases and (head_segs[0] in aliases or "*" in aliases))
    ):
        if _path_matches_target(
            head_segs, impl_target, cur_mod, aliases, head_lead, mod_exports, target_cands
        ):
            return True
    elif last_seg == tgt_last:
        return True
    if last_seg in _NON_DEFAULTING_STD_CONTAINERS:
        return False
    if args_inner:
        for arg in _split_top_level_type(args_inner, ","):
            a = arg.strip()
            if not a or a.startswith("'"):
                continue
            if _ann_invokes_self_default(
                a, impl_target, cur_mod, aliases, mod_exports, target_cands
            ):
                return True
    return False


def _ann_may_defer_to_inferred_self(ann: str, impl_target: tuple[str, ...] | None) -> bool:
    """Return True if type `ann` contains an inferred `_` slot that could resolve to `Self`."""
    if not impl_target:
        return False
    t = ann.strip()
    if not t:
        return False

    while t.startswith("(") and _scan_balanced(t, 0, "(", ")") == len(t) - 1:
        inner = t[1:-1]
        elems = _split_top_level_type(inner, ",")
        if len(elems) == 1:
            t = inner.strip()
            if not t:
                return False
            continue
        return any(
            _ann_may_defer_to_inferred_self(el, impl_target) for el in elems if el.strip()
        )

    if t.startswith("&") or t.startswith("*"):
        return False

    if t.startswith("[") and _scan_balanced(t, 0, "[", "]") == len(t) - 1:
        parts = _split_top_level_type(t[1:-1], ";")
        if len(parts) != 2:
            return False
        elem_ty, count_s = parts[0].strip(), parts[1].strip()
        count_norm = count_s.replace("_", "").removesuffix("usize").strip()
        if count_norm == "0":
            return False
        return _ann_may_defer_to_inferred_self(elem_ty, impl_target)

    lt_pos = -1
    dp = db = dc = 0
    k = 0
    nt = len(t)
    while k < nt:
        if k + 1 < nt and t[k : k + 2] in ("->", "=>"):
            k += 2
            continue
        ch = t[k]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif ch == "<" and dp == 0 and db == 0 and dc == 0:
            lt_pos = k
            break
        k += 1

    if lt_pos != -1:
        gt_pos = _consume_type_angles(t, lt_pos)
        head = t[:lt_pos].strip()
        while head.endswith("::"):
            head = head[:-2].strip()
        args_inner = t[lt_pos + 1 : gt_pos] if gt_pos != -1 else ""
    else:
        head = t
        args_inner = ""

    last_seg = head.split("::")[-1].strip()
    if last_seg.startswith("r#"):
        last_seg = last_seg[2:]
    if last_seg == "_":
        return True
    if last_seg in _NON_DEFAULTING_STD_CONTAINERS:
        return False
    if args_inner:
        for arg in _split_top_level_type(args_inner, ","):
            a = arg.strip()
            if not a or a.startswith("'"):
                continue
            if _ann_may_defer_to_inferred_self(a, impl_target):
                return True
    return False


def _parse_pattern_head_path(p: str) -> tuple[str, int, bool] | None:
    """Parse leading qualified path `(head_path, next_idx, has_colons)`, allowing whitespace around `::` and `<...>`."""
    n = len(p)
    i = _skip_ws_clean(p, 0)
    has_colons = False
    segs: list[str] = []
    if i + 1 < n and p[i : i + 2] == "::":
        has_colons = True
        i = _skip_ws_clean(p, i + 2)
    m0 = _IDENT_RAW_RE.match(p, i)
    if not m0:
        return None
    segs.append(m0.group(0))
    i = _skip_ws_clean(p, m0.end())
    while True:
        if i < n and p[i] == "<":
            gt = _consume_type_angles(p, i)
            if gt == -1:
                return None
            i = _skip_ws_clean(p, gt + 1)
            continue
        if i + 1 < n and p[i : i + 2] == "::":
            after_col = _skip_ws_clean(p, i + 2)
            if after_col < n and p[after_col] == "<":
                gt = _consume_type_angles(p, after_col)
                if gt == -1:
                    return None
                has_colons = True
                i = _skip_ws_clean(p, gt + 1)
                continue
            m_seg = _IDENT_RAW_RE.match(p, after_col)
            if not m_seg:
                return None
            has_colons = True
            segs.append(m_seg.group(0))
            i = _skip_ws_clean(p, m_seg.end())
            continue
        break
    return "::".join(segs), i, has_colons


def _split_top_level_or(pat: str) -> list[str]:
    parts: list[str] = []
    dp = db = dc = da = 0
    start = 0
    n = len(pat)
    i = 0
    while i < n:
        if pat[i] == "'":
            ni = _skip_char_literal(pat, i)
            if ni > i:
                i = ni
                continue
        if i + 1 < n and pat[i : i + 2] in ("->", "=>"):
            i += 2
            continue
        ch = pat[i]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0:
            if ch == "<":
                da += 1
            elif ch == ">" and da > 0:
                da -= 1
            elif da == 0 and ch == "|":
                if i + 1 < n and pat[i + 1] == "|":
                    i += 2
                    continue
                parts.append(pat[start:i])
                start = i + 1
        i += 1
    parts.append(pat[start:])
    return parts


def _pat_invokes_self_ctor(
    pat_str: str,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    """Return True if a pattern explicitly names a `Self`/`impl_target` struct, tuple-struct, or unit-struct pattern."""
    if not impl_target:
        return False
    p = pat_str.strip()
    or_parts = _split_top_level_or(p)
    if len(or_parts) > 1:
        return any(
            _pat_invokes_self_ctor(
                arm, impl_target, cur_mod, aliases, mod_exports, target_cands
            )
            for arm in or_parts
            if arm.strip()
        )
    saw_binding_kw = False
    for _ in range(len(pat_str) + 1):
        if not p:
            return False
        if p.startswith("(") and _scan_balanced(p, 0, "(", ")") == len(p) - 1:
            return any(
                _pat_invokes_self_ctor(
                    el, impl_target, cur_mod, aliases, mod_exports, target_cands
                )
                for el in _split_top_level_type(p[1:-1], ",")
                if el.strip()
            )
        if p.startswith("[") and _scan_balanced(p, 0, "[", "]") == len(p) - 1:
            return any(
                _pat_invokes_self_ctor(
                    el, impl_target, cur_mod, aliases, mod_exports, target_cands
                )
                for el in _split_top_level_type(p[1:-1], ",")
                if el.strip()
            )
        m_ref = re.match(r"^&\s*(?:mut\b\s*)?", p)
        if m_ref:
            p = p[m_ref.end() :].strip()
            continue
        m_kw = re.match(r"^(box|ref|mut)\s+", p)
        if m_kw:
            if m_kw.group(1) in ("ref", "mut"):
                saw_binding_kw = True
            p = p[m_kw.end() :].strip()
            continue
        m_at = re.match(
            rf"^(?:r#)?{_IDENT_START_CLS}{_IDENT_CONT_CLS}*\s*@\s*",
            p,
        )
        if m_at:
            p = p[m_at.end() :].strip()
            continue
        break
    parsed = _parse_pattern_head_path(p)
    if parsed is None:
        return False
    head_path, idx, has_colons = parsed
    tail = p[idx:].strip()
    if tail.startswith("(") and _scan_balanced(tail, 0, "(", ")") == len(tail) - 1:
        if _ann_invokes_self_default(
            head_path, impl_target, cur_mod, aliases, mod_exports, target_cands
        ):
            return True
        last_seg = head_path.split("::")[-1]
        if last_seg.startswith("r#"):
            last_seg = last_seg[2:]
        if last_seg in (_NON_DEFAULTING_STD_CONTAINERS | {"Some", "None", "Ok", "Err"}):
            return False
        return any(
            _pat_invokes_self_ctor(
                el, impl_target, cur_mod, aliases, mod_exports, target_cands
            )
            for el in _split_top_level_type(tail[1:-1], ",")
            if el.strip()
        )
    if tail.startswith("{") and _scan_balanced(tail, 0, "{", "}") == len(tail) - 1:
        if _ann_invokes_self_default(
            head_path, impl_target, cur_mod, aliases, mod_exports, target_cands
        ):
            return True
        for fld in _split_top_level_type(tail[1:-1], ","):
            f_s = fld.strip()
            if not f_s or f_s == "..":
                continue
            dp = db = dc = da = 0
            fk = 0
            nf = len(f_s)
            colon_f = -1
            while fk < nf:
                if fk + 1 < nf and f_s[fk : fk + 2] in ("->", "=>"):
                    fk += 2
                    continue
                fch = f_s[fk]
                if fch == "(":
                    dp += 1
                elif fch == ")" and dp > 0:
                    dp -= 1
                elif fch == "[":
                    db += 1
                elif fch == "]" and db > 0:
                    db -= 1
                elif fch == "{":
                    dc += 1
                elif fch == "}" and dc > 0:
                    dc -= 1
                elif fch == "<" and dp == 0 and db == 0 and dc == 0:
                    da += 1
                elif fch == ">" and dp == 0 and db == 0 and dc == 0 and da > 0:
                    da -= 1
                elif (
                    fch == ":"
                    and dp == 0
                    and db == 0
                    and dc == 0
                    and da == 0
                    and f_s[fk : fk + 2] != "::"
                    and (fk == 0 or f_s[fk - 1] != ":")
                ):
                    colon_f = fk
                    break
                fk += 1
            if colon_f != -1 and _pat_invokes_self_ctor(
                f_s[colon_f + 1 :], impl_target, cur_mod, aliases, mod_exports, target_cands
            ):
                return True
        return False
    if tail == "":
        return (
            head_path == "Self"
            or (
                has_colons
                and _ann_invokes_self_default(
                    head_path, impl_target, cur_mod, aliases, mod_exports, target_cands
                )
            )
            or (
                not saw_binding_kw
                and _ann_invokes_self_default(
                    head_path, impl_target, cur_mod, aliases, mod_exports, target_cands
                )
            )
        )
    return False


def _collect_let_bindings(
    fn_body: str,
) -> tuple[
    list[tuple[int, int, int, str, str | None]],
    dict[int, int],
    set[tuple[int, int]],
]:
    """Return `(bindings, by_let_pos, decl_ident_spans)` where each binding is
    `(decl_pos, active_start, scope_end, name, annotation)`.
    Includes `let`, `if let`, `while let`, and `for` pattern bindings in strict lexical scope.
    """
    n = len(fn_body)
    brace_spans: list[tuple[int, int]] = []
    stack: list[int] = []
    i = 0
    while i < n:
        if fn_body[i] == "'":
            ni = _skip_char_literal(fn_body, i)
            if ni > i:
                i = ni
                continue
        ch = fn_body[i]
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            brace_spans.append((stack.pop(), i + 1))
        i += 1

    def enclosing_scope(pos: int) -> tuple[int, int]:
        best_s, best_e = 0, n
        best_len = n
        for bs, be in brace_spans:
            if bs < pos < be and (be - bs) < best_len:
                best_s, best_e = bs, be
                best_len = be - bs
        return best_s, best_e

    pat_let_kw = re.compile(rf"(?<!{_IDENT_CONT_CLS})(?<!r#)let(?!{_IDENT_CONT_CLS})")
    pat_if_while_let = re.compile(
        rf"(?<!{_IDENT_CONT_CLS})(?<!r#)(?:if|while)\s+let(?!{_IDENT_CONT_CLS})"
    )
    pat_for = re.compile(rf"(?<!{_IDENT_CONT_CLS})(?<!r#)for(?!{_IDENT_CONT_CLS})")

    bindings: list[tuple[int, int, int, str, str | None]] = []
    by_let_pos: dict[int, int] = {}
    decl_ident_spans: set[tuple[int, int]] = set()

    for m in pat_let_kw.finditer(fn_body):
        bp = m.start() - 1
        while bp >= 0 and fn_body[bp].isspace():
            bp -= 1
        if bp >= 0 and _is_ident_cont(fn_body[bp]):
            wp = bp
            while wp >= 0 and _is_ident_cont(fn_body[wp]):
                wp -= 1
            if fn_body[wp + 1 : bp + 1] in ("if", "while"):
                continue
        if (bp >= 0 and fn_body[bp] == ".") or (bp >= 1 and fn_body[bp - 1 : bp + 1] == "::"):
            continue
        after_kw = _skip_ws_clean(fn_body, m.end())
        if after_kw <= m.end() or after_kw >= n:
            continue

        _scope_s, scope_e = enclosing_scope(m.start())
        pos_pat_start = after_kw
        dp = db = dc = da = 0
        k = pos_pat_start
        colon_pos = -1
        eq_pos = -1
        semi_pos = -1
        while k < scope_e:
            if fn_body[k] == "'":
                nk = _skip_char_literal(fn_body, k)
                if nk > k:
                    k = nk
                    continue
            if k + 1 < scope_e and fn_body[k : k + 2] in ("->", "=>"):
                k += 2
                continue
            ch = fn_body[k]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{":
                dc += 1
            elif ch == "}" and dc > 0:
                dc -= 1
            elif dp == 0 and db == 0 and dc == 0:
                if eq_pos == -1 and colon_pos == -1:
                    if ch == "<":
                        da += 1
                    elif ch == ">" and da > 0:
                        da -= 1
                    elif da == 0 and fn_body[k : k + 2] == "::":
                        k += 2
                        continue
                    elif da == 0 and fn_body[k : k + 2] in ("==", "!=", "<=", ">="):
                        k += 2
                        continue
                    elif da == 0 and ch == ":":
                        colon_pos = k
                        k += 1
                        continue
                    elif da == 0 and ch == "=":
                        eq_pos = k
                        k += 1
                        continue
                    elif da == 0 and ch == ";":
                        semi_pos = k
                        break
                elif eq_pos == -1 and colon_pos != -1:
                    if ch == "<":
                        da += 1
                    elif ch == ">" and da > 0:
                        da -= 1
                    elif da == 0 and fn_body[k : k + 2] == "::":
                        k += 2
                        continue
                    elif da == 0 and fn_body[k : k + 2] in ("==", "!=", "<=", ">="):
                        k += 2
                        continue
                    elif da == 0 and ch == "=":
                        eq_pos = k
                        k += 1
                        continue
                    elif da == 0 and ch == ";":
                        semi_pos = k
                        break
                else:
                    if ch == ";":
                        semi_pos = k
                        break
            k += 1

        pat_end = colon_pos if colon_pos != -1 else (eq_pos if eq_pos != -1 else semi_pos)
        if pat_end == -1:
            continue
        ann = (
            fn_body[colon_pos + 1 : (eq_pos if eq_pos != -1 else semi_pos)].strip()
            if colon_pos != -1 and (eq_pos != -1 or semi_pos != -1)
            else None
        )
        active_start = (semi_pos + 1) if semi_pos != -1 else scope_e
        pat_slice = fn_body[pos_pat_start:pat_end]
        pat_vars = _extract_pattern_bindings(pat_slice, pos_pat_start)
        m_simple = re.fullmatch(
            rf"\s*(?:mut\s+)?((?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*))\s*",
            pat_slice,
        )
        if m_simple and len(pat_vars) == 1:
            bid = len(bindings)
            bindings.append((m.start(), active_start, scope_e, m_simple.group(2), ann))
            by_let_pos[m.start()] = bid
            decl_ident_spans.add((pos_pat_start + m_simple.start(1), pos_pat_start + m_simple.end(1)))
        else:
            for ps, pe, pname, p_ann in _extract_pattern_typed_bindings(pat_slice, pos_pat_start, ann):
                bindings.append((m.start(), active_start, scope_e, pname, p_ann))
                decl_ident_spans.add((ps, pe))

    for m in pat_if_while_let.finditer(fn_body):
        bp = m.start() - 1
        while bp >= 0 and fn_body[bp].isspace():
            bp -= 1
        if (bp >= 0 and fn_body[bp] == ".") or (bp >= 1 and fn_body[bp - 1 : bp + 1] == "::"):
            continue
        pat_start = m.end()
        dp = db = dc = 0
        k = pat_start
        eq_pos = -1
        while k < n:
            if fn_body[k] == "'":
                nk = _skip_char_literal(fn_body, k)
                if nk > k:
                    k = nk
                    continue
            ch = fn_body[k]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{":
                dc += 1
            elif ch == "}" and dc > 0:
                dc -= 1
            elif dp == 0 and db == 0 and dc == 0:
                if ch in ("{", ";"):
                    break
                if ch == "=" and fn_body[k : k + 2] not in ("==", "=>") and (k == 0 or fn_body[k - 1] not in ("!", "<", ">", "=")):
                    eq_pos = k
                    break
            k += 1
        if eq_pos == -1:
            continue
        body_brace = _find_control_body_brace(fn_body, eq_pos + 1)
        if body_brace == -1:
            continue
        body_end = _scan_balanced(fn_body, body_brace, "{", "}")
        if body_end == -1:
            continue
        for ps, pe, pname in _extract_pattern_bindings(fn_body[pat_start:eq_pos], pat_start):
            bindings.append((m.start(), body_brace + 1, body_end + 1, pname, None))
            decl_ident_spans.add((ps, pe))

    for m in pat_for.finditer(fn_body):
        bp = m.start() - 1
        while bp >= 0 and fn_body[bp].isspace():
            bp -= 1
        if (bp >= 0 and fn_body[bp] == ".") or (bp >= 1 and fn_body[bp - 1 : bp + 1] == "::"):
            continue
        if m.end() >= n or (not fn_body[m.end()].isspace() and fn_body[m.end()] not in "(&*[{'"):
            continue
        stmt_start = _stmt_prefix_start(fn_body, m.start())
        if re.search(rf"(?<!{_IDENT_CONT_CLS})(?<!r#)impl(?!{_IDENT_CONT_CLS})", fn_body[stmt_start : m.start()]):
            continue
        pat_start = m.end()
        dp = db = dc = 0
        k = pat_start
        in_pos = -1
        while k < n:
            if fn_body[k] == "'":
                nk = _skip_char_literal(fn_body, k)
                if nk > k:
                    k = nk
                    continue
            ch = fn_body[k]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{":
                dc += 1
            elif ch == "}" and dc > 0:
                dc -= 1
            elif dp == 0 and db == 0 and dc == 0:
                if ch in ("{", ";"):
                    break
                if (
                    fn_body[k : k + 2] == "in"
                    and (k == 0 or not _is_ident_cont(fn_body[k - 1]))
                    and (k + 2 >= n or not _is_ident_cont(fn_body[k + 2]))
                    and fn_body[k + 2 : k + 4] != "::"
                    and not (k >= 2 and fn_body[k - 2 : k] == "::")
                    and not (k >= 1 and fn_body[k - 1] in ("'", "."))
                ):
                    in_pos = k
                    break
            k += 1
        if in_pos == -1:
            continue
        body_brace = _find_control_body_brace(fn_body, in_pos + 2)
        if body_brace == -1:
            continue
        body_end = _scan_balanced(fn_body, body_brace, "{", "}")
        if body_end == -1:
            continue
        for ps, pe, pname in _extract_pattern_bindings(fn_body[pat_start:in_pos], pat_start):
            bindings.append((m.start(), body_brace + 1, body_end + 1, pname, None))
            decl_ident_spans.add((ps, pe))

    return bindings, by_let_pos, decl_ident_spans


def _resolve_binding(
    bindings: list[tuple[int, int, int, str, str | None]],
    use_pos: int,
    var_name: str,
) -> int | None:
    best_id: int | None = None
    best_active = -1
    for bid, (_let_pos, active_start, scope_end, name, _ann) in enumerate(bindings):
        if name == var_name and active_start <= use_pos < scope_end:
            if active_start >= best_active:
                best_active = active_start
                best_id = bid
    return best_id


def _is_non_local_ident_use(
    fn_body: str,
    s: int,
    e: int,
    decl_ident_spans: set[tuple[int, int]],
) -> bool:
    if (s, e) in decl_ident_spans:
        return True
    bp = s - 1
    while bp >= 0 and fn_body[bp].isspace():
        bp -= 1
    if bp >= 0 and fn_body[bp] == "." and not (bp >= 1 and fn_body[bp - 1] == "."):
        return True
    if bp >= 1 and fn_body[bp - 1 : bp + 1] == "::":
        return True
    ap = _skip_ws_clean(fn_body, e)
    if ap + 1 < len(fn_body) and fn_body[ap : ap + 2] == "::":
        return True
    return False


def _expr_span_is_rhs_for(
    fn_body: str,
    s: int,
    e: int,
    impl_target: tuple[str, ...] | None,
    returned_vars: set[int] | set[str],
    bindings: list[tuple[int, int, int, str, str | None]] | None = None,
    by_let_pos: dict[int, int] | None = None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> bool:
    cur_s, cur_e = s, e
    for _ in range(len(fn_body) + 1):
        q = cur_s - 1
        while q >= 0 and fn_body[q].isspace():
            q -= 1
        tail_semi = re.match(r"^\s*;", fn_body[cur_e:]) is not None
        tail_let_else = re.match(rf"^\s*else(?!{_IDENT_CONT_CLS})", fn_body[cur_e:]) is not None
        tail_cond_let = re.match(r"^\s*(?:\{|&&)", fn_body[cur_e:]) is not None
        is_single_eq = (
            q >= 0
            and fn_body[q] == "="
            and not (q >= 1 and fn_body[q - 1] in ("=", "!", "<", ">"))
            and not (q + 1 < len(fn_body) and fn_body[q + 1] == "=")
        )
        if is_single_eq and tail_cond_let:
            stmt_start = _stmt_prefix_start(fn_body, q)
            stmt_prefix = fn_body[stmt_start:q]
            cond_let = _extract_cond_let_pat(stmt_prefix)
            if cond_let is not None:
                pat_only, let_off = cond_let
                if _pat_invokes_self_ctor(
                    pat_only, impl_target, cur_mod, aliases, mod_exports, target_cands
                ):
                    return True
                m_cvar = re.fullmatch(
                    rf"\s*(?:mut\s+)?((?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*))\s*",
                    pat_only,
                )
                if m_cvar and bindings is not None:
                    vn = m_cvar.group(2)
                    target_lp = stmt_start + let_off
                    best_bid: int | None = None
                    best_lp = -1
                    for bid, (lp, _as, _se, bvn, _ann) in enumerate(bindings):
                        if bvn == vn and stmt_start <= lp <= target_lp and lp >= best_lp:
                            best_lp = lp
                            best_bid = bid
                    if best_bid is not None and best_bid in returned_vars:
                        return True
                return False
        if is_single_eq and (
            tail_semi
            or (tail_let_else and re.match(rf"^\s*let(?!{_IDENT_CONT_CLS})", fn_body[_stmt_prefix_start(fn_body, q):q]))
        ):
            stmt_start = _stmt_prefix_start(fn_body, q)
            stmt_prefix = fn_body[stmt_start:q]
            m_let = re.match(
                rf"^\s*let\s+(?:(mut)\s+)?(?:(r#))?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*)\s*(?::(?!:)\s*(.+))?$",
                stmt_prefix,
                flags=re.S,
            )
            if m_let:
                is_mut = m_let.group(1) is not None
                is_raw = m_let.group(2) is not None
                var_name = m_let.group(3)
                ann = m_let.group(4)
                if ann is not None:
                    if _ann_invokes_self_default(
                        ann, impl_target, cur_mod, aliases, mod_exports, target_cands
                    ):
                        return True
                    if not _ann_may_defer_to_inferred_self(ann, impl_target):
                        return False
                if (
                    impl_target
                    and not is_mut
                    and ((not is_raw and var_name == "Self") or var_name == impl_target[-1])
                ):
                    return True
                let_abs = stmt_start + (len(stmt_prefix) - len(stmt_prefix.lstrip()))
                if by_let_pos is not None and let_abs in by_let_pos:
                    return by_let_pos[let_abs] in returned_vars
                if var_name in returned_vars:
                    return True
                return False
            # Also handle destructuring `let <pat>[: <Type>] = Default::default();`
            m_pat_let = re.match(r"^\s*let\s+", stmt_prefix)
            if m_pat_let:
                let_abs = stmt_start + (len(stmt_prefix) - len(stmt_prefix.lstrip()))
                pat_after = stmt_prefix[m_pat_let.end() :]
                ann_pat: str | None = None
                dp = db = dc = da = 0
                pk = 0
                n_pa = len(pat_after)
                while pk < n_pa:
                    if pk + 1 < n_pa and pat_after[pk : pk + 2] in ("->", "=>"):
                        pk += 2
                        continue
                    pch = pat_after[pk]
                    if pch == "'":
                        npk = _skip_char_literal(pat_after, pk)
                        if npk > pk:
                            pk = npk
                            continue
                    if pch == "(":
                        dp += 1
                    elif pch == ")" and dp > 0:
                        dp -= 1
                    elif pch == "[":
                        db += 1
                    elif pch == "]" and db > 0:
                        db -= 1
                    elif pch == "{":
                        dc += 1
                    elif pch == "}" and dc > 0:
                        dc -= 1
                    elif pch == "<" and dp == 0 and db == 0 and dc == 0:
                        da += 1
                    elif pch == ">" and dp == 0 and db == 0 and dc == 0 and da > 0:
                        da -= 1
                    elif (
                        pch == ":"
                        and dp == 0
                        and db == 0
                        and dc == 0
                        and da == 0
                        and pat_after[pk : pk + 2] != "::"
                        and (pk == 0 or pat_after[pk - 1] != ":")
                    ):
                        ann_pat = pat_after[pk + 1 :]
                        break
                    pk += 1
                pat_only = pat_after[:pk] if ann_pat is not None else pat_after
                if ann_pat is not None:
                    if _ann_invokes_self_default(
                        ann_pat, impl_target, cur_mod, aliases, mod_exports, target_cands
                    ):
                        return True
                    if not _ann_may_defer_to_inferred_self(ann_pat, impl_target):
                        return False
                if _pat_invokes_self_ctor(
                    pat_only, impl_target, cur_mod, aliases, mod_exports, target_cands
                ):
                    return True
                if bindings is not None and any(
                    bid in returned_vars
                    for bid, (lp, _as, _se, _vn, _ann) in enumerate(bindings)
                    if lp == let_abs
                ):
                    return True
                return False
            m_assign = re.match(
                rf"^\s*((?:r#)?({_IDENT_START_CLS}{_IDENT_CONT_CLS}*))\s*$",
                stmt_prefix,
            )
            if m_assign:
                var_name = m_assign.group(2)
                assign_abs = stmt_start + m_assign.start(1)
                if bindings is not None:
                    bid = _resolve_binding(bindings, assign_abs, var_name)
                    if bid is not None:
                        if bid in returned_vars:
                            return True
                        ann = bindings[bid][4]
                        if ann is not None:
                            return _ann_invokes_self_default(
                                ann, impl_target, cur_mod, aliases, mod_exports, target_cands
                            )
                        return False
                    if _pat_invokes_self_ctor(
                        stmt_prefix, impl_target, cur_mod, aliases, mod_exports, target_cands
                    ):
                        return True
                    return False
                if var_name in returned_vars:
                    return True
                if impl_target:
                    last_ann: str | None = None
                    for md in re.finditer(
                        rf"(?<!{_IDENT_CONT_CLS})let\s+(?:mut\s+)?(?:r#)?{re.escape(var_name)}(?!{_IDENT_CONT_CLS})\s*(?::(?!:)\s*([^=;{{}}]+))?",
                        fn_body[:q],
                    ):
                        last_ann = md.group(1)
                    if last_ann is not None and _ann_invokes_self_default(
                        last_ann, impl_target, cur_mod, aliases, mod_exports, target_cands
                    ):
                        return True
                return False
            if _pat_invokes_self_ctor(
                stmt_prefix, impl_target, cur_mod, aliases, mod_exports, target_cands
            ):
                return True
        next_span = _climb_enclosing_branch(fn_body, cur_s, cur_e)
        if (
            next_span is None
            or next_span == (cur_s, cur_e)
            or next_span[0] > cur_s
            or next_span[1] < cur_e
        ):
            return False
        cur_s, cur_e = next_span
    return False


def _collect_returned_vars(
    fn_body: str,
    impl_target: tuple[str, ...] | None,
    cur_mod: tuple[str, ...] = (),
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    aliases_at=None,
    target_cands: frozenset[tuple[str, ...]] | None = None,
) -> tuple[
    set[int],
    list[tuple[int, int, int, str, str | None]],
    dict[int, int],
    set[tuple[int, int]],
]:
    bindings, by_let_pos, decl_ident_spans = _collect_let_bindings(fn_body)
    if not bindings:
        return set(), bindings, by_let_pos, decl_ident_spans
    by_name: dict[str, re.Pattern[str]] = {}
    for _lp, _as, _se, vn, _ann in bindings:
        if vn not in by_name:
            by_name[vn] = re.compile(
                rf"(?<!{_IDENT_CONT_CLS})(?<!r#)(?:r#)?{re.escape(vn)}(?!{_IDENT_CONT_CLS}|!)"
            )
    returned: set[int] = set()
    for bid, (_lp, active_start, scope_end, vn, _ann) in enumerate(bindings):
        if active_start >= scope_end:
            continue
        for mv in by_name[vn].finditer(fn_body, active_start, scope_end):
            if _is_non_local_ident_use(fn_body, mv.start(), mv.end(), decl_ident_spans):
                continue
            if _resolve_binding(bindings, mv.start(), vn) != bid:
                continue
            al = aliases_at(mv.start()) if aliases_at is not None else aliases
            if (
                _expr_span_in_return_pos(fn_body, mv.start(), mv.end())
                or _expr_span_is_self_struct_update_base(
                    fn_body,
                    mv.start(),
                    mv.end(),
                    impl_target,
                    cur_mod,
                    al,
                    mod_exports,
                    target_cands,
                )
                or _expr_span_is_self_match_scrutinee(
                    fn_body,
                    mv.start(),
                    mv.end(),
                    impl_target,
                    cur_mod,
                    al,
                    mod_exports,
                    returned,
                    bindings,
                    by_let_pos,
                    target_cands,
                )
            ):
                returned.add(bid)
                break
    changed = True
    while changed:
        changed = False
        for bid, (_lp, active_start, scope_end, vn, _ann) in enumerate(bindings):
            if bid in returned or active_start >= scope_end:
                continue
            for mv in by_name[vn].finditer(fn_body, active_start, scope_end):
                if _is_non_local_ident_use(fn_body, mv.start(), mv.end(), decl_ident_spans):
                    continue
                if _resolve_binding(bindings, mv.start(), vn) != bid:
                    continue
                al = aliases_at(mv.start()) if aliases_at is not None else aliases
                if (
                    _expr_span_is_rhs_for(
                        fn_body,
                        mv.start(),
                        mv.end(),
                        impl_target,
                        returned,
                        bindings,
                        by_let_pos,
                        cur_mod,
                        al,
                        mod_exports,
                        target_cands,
                    )
                    or _expr_span_is_self_struct_update_base(
                        fn_body,
                        mv.start(),
                        mv.end(),
                        impl_target,
                        cur_mod,
                        al,
                        mod_exports,
                        target_cands,
                    )
                    or _expr_span_is_self_match_scrutinee(
                        fn_body,
                        mv.start(),
                        mv.end(),
                        impl_target,
                        cur_mod,
                        al,
                        mod_exports,
                        returned,
                        bindings,
                        by_let_pos,
                        target_cands,
                    )
                ):
                    returned.add(bid)
                    changed = True
                    break
    return returned, bindings, by_let_pos, decl_ident_spans


def _body_calls_self(
    fn_body: str,
    name: str,
    is_method: bool,
    cur_mod: tuple[str, ...] = (),
    impl_info: tuple[
        tuple[str, ...] | None,
        tuple[str, ...] | None,
        frozenset[tuple[str, ...]],
        frozenset[tuple[str, ...]],
    ]
    | None = None,
    aliases: dict[str, tuple[str, ...] | None] | None = None,
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] | None = None,
    inner_alias_spans: list[
        tuple[int, int, dict[str, tuple[str, ...] | None], tuple[tuple[str, ...], ...]]
    ]
    | None = None,
) -> bool:
    pat = re.compile(rf"(?<!{_IDENT_CONT_CLS})(?:r#)?{re.escape(name)}(?!{_IDENT_CONT_CLS}|!)")
    fn_hdr_re = re.compile(r"\bfn\s+$")
    n_body = len(fn_body)
    impl_target, impl_trait, impl_target_cands, impl_trait_cands = (
        impl_info if impl_info is not None else (None, None, frozenset(), frozenset())
    )
    returned_vars_cache: tuple | None = None

    def _aliases_at(pos_in_body: int) -> dict[str, tuple[str, ...] | None] | None:
        if not inner_alias_spans:
            return aliases
        cur_al: dict[str, tuple[str, ...] | None] | None = None
        extra_globs: list[tuple[str, ...]] = []
        for sp_lo, sp_hi, sp_al, sp_globs in inner_alias_spans:
            if sp_lo <= pos_in_body < sp_hi:
                if cur_al is None:
                    cur_al = dict(aliases) if aliases else {}
                cur_al.update(sp_al)
                if sp_globs:
                    extra_globs.extend(sp_globs)
        if cur_al is not None and extra_globs:
            base_g = cur_al.get("*") or ()
            cur_al["*"] = tuple(sorted(set(base_g) | set(extra_globs)))
        return cur_al if cur_al is not None else aliases

    for call_m in pat.finditer(fn_body):
        if fn_hdr_re.search(fn_body[: call_m.start()]):
            continue
        i = _skip_ws_clean(fn_body, call_m.end())
        if fn_body[i : i + 2] == "::":
            i = _skip_ws_clean(fn_body, i + 2)
            if i >= n_body or fn_body[i] != "<":
                continue
            g_end = _scan_balanced(fn_body, i, "<", ">")
            if g_end == -1:
                continue
            i = _skip_ws_clean(fn_body, g_end + 1)
        expr_close_end = i
        close_stack: list[tuple[str, int]] = []
        while i < n_body and fn_body[i] in (")", "}"):
            close_stack.append((fn_body[i], i))
            i = _skip_ws_clean(fn_body, i + 1)
        if not (i < n_body and fn_body[i] == "("):
            continue

        kind, segs, qual_start, ufcs_trait_segs, leading_colons, ufcs_trait_leading = _extract_back_qualifier(
            fn_body, call_m.start()
        )
        if kind == "bad":
            continue
        call_start = qual_start
        if close_stack:
            if kind == "dot":
                continue
            cur_s = qual_start
            cur_e = expr_close_end
            matched_wraps = True
            for dch, dpos in close_stack:
                if fn_body[cur_e:dpos].strip() != "":
                    matched_wraps = False
                    break
                open_ch = "(" if dch == ")" else "{"
                open_pos = _scan_delim_back(fn_body, dpos, open_ch, dch)
                if open_pos == -1 or open_pos >= cur_s:
                    matched_wraps = False
                    break
                inner_pre = fn_body[open_pos + 1 : cur_s]
                if dch == ")":
                    if inner_pre.strip() != "":
                        matched_wraps = False
                        break
                    cur_s = open_pos
                    cur_e = dpos + 1
                else:
                    if _block_tail_expr(inner_pre, has_following_expr=True).strip() != "":
                        matched_wraps = False
                        break
                    cur_s = open_pos
                    cur_e = dpos + 1
                    pk = open_pos - 1
                    while pk >= 0 and fn_body[pk].isspace():
                        pk -= 1
                    if pk >= 0 and _is_ident_cont(fn_body[pk]):
                        ew = pk + 1
                        ki = pk
                        while ki >= 0 and _is_ident_cont(fn_body[ki]):
                            ki -= 1
                        if fn_body[ki + 1 : ew] in ("unsafe", "const", "async") and (ki < 0 or not _is_ident_cont(fn_body[ki])):
                            cur_s = ki + 1
            if not matched_wraps:
                continue
            call_start = cur_s
            q = cur_s - 1
            while q >= 0 and fn_body[q].isspace():
                q -= 1
            if q >= 0:
                ch_p = fn_body[q]
                if ch_p in (")", "]"):
                    continue
                if _is_ident_cont(ch_p):
                    end_w = q + 1
                    while q >= 0 and _is_ident_cont(fn_body[q]):
                        q -= 1
                    prefix_word = fn_body[q + 1 : end_w]
                    if prefix_word not in _EXPR_PREFIX_WORDS:
                        continue

        if kind == "dot":
            if is_method and segs == ["self"]:
                return True
            continue
        if kind == "none":
            if impl_info is None:
                return True
            continue
        # kind == "path"
        aliases_now = _aliases_at(call_m.start())
        if impl_info is not None:
            is_wildcard_ufcs = False
            if ufcs_trait_segs is not None:
                base_ok = _path_matches_target(
                    segs,
                    impl_target,
                    cur_mod,
                    aliases_now,
                    leading_colons,
                    mod_exports,
                    impl_target_cands,
                )
                trait_ok = _trait_matches_target(
                    ufcs_trait_segs,
                    impl_trait,
                    cur_mod,
                    aliases_now,
                    ufcs_trait_leading,
                    mod_exports,
                    impl_trait_cands,
                )
                if base_ok and trait_ok:
                    return True
                if not (trait_ok and segs == ["_"]):
                    continue
                is_wildcard_ufcs = True
            if not is_wildcard_ufcs and _path_matches_target(
                segs,
                impl_target,
                cur_mod,
                aliases_now,
                leading_colons,
                mod_exports,
                impl_target_cands,
            ):
                return True
            if is_wildcard_ufcs or _trait_matches_target(
                segs,
                impl_trait,
                cur_mod,
                aliases_now,
                leading_colons,
                mod_exports,
                impl_trait_cands,
            ):
                call_end = _scan_balanced(fn_body, i, "(", ")")
                if is_method:
                    call_args = fn_body[i + 1 : call_end] if call_end != -1 else ""
                    first_arg = call_args.split(",", 1)[0].strip()
                    if _is_self_expr(first_arg):
                        return True
                elif call_end != -1:
                    if _expr_span_in_return_pos(fn_body, call_start, call_end + 1):
                        return True
                    if _expr_span_is_self_struct_update_base(
                        fn_body,
                        call_start,
                        call_end + 1,
                        impl_target,
                        cur_mod,
                        aliases_now,
                        mod_exports,
                        impl_target_cands,
                    ):
                        return True
                    if returned_vars_cache is None:
                        returned_vars_cache = _collect_returned_vars(
                            fn_body,
                            impl_target,
                            cur_mod,
                            aliases,
                            mod_exports,
                            _aliases_at if inner_alias_spans else None,
                            impl_target_cands,
                        )
                    ret_bids, let_bindings, by_let_pos, _ = returned_vars_cache
                    if _expr_span_is_self_match_scrutinee(
                        fn_body,
                        call_start,
                        call_end + 1,
                        impl_target,
                        cur_mod,
                        aliases_now,
                        mod_exports,
                        ret_bids,
                        let_bindings,
                        by_let_pos,
                        impl_target_cands,
                    ):
                        return True
                    if _expr_span_is_rhs_for(
                        fn_body,
                        call_start,
                        call_end + 1,
                        impl_target,
                        ret_bids,
                        let_bindings,
                        by_let_pos,
                        cur_mod,
                        aliases_now,
                        mod_exports,
                        impl_target_cands,
                    ):
                        return True
            continue
        if segs == ["Self"]:
            return True
        if segs:
            cands = _resolve_canonical_candidates(
                segs, leading_colons, cur_mod, aliases_now, mod_exports, is_trait=False
            )
            if cur_mod in cands:
                return True
            item_cands = _resolve_canonical_candidates(
                segs + [name], leading_colons, cur_mod, aliases_now, mod_exports, is_trait=False
            )
            if (cur_mod + (name,)) in item_cands:
                return True
    return False


def detect_self_recursion(body: str, file_mod_path: tuple[str, ...] = ()) -> list[str]:
    body = unicodedata.normalize("NFC", body)
    hits = []
    # Mask string and valid char literals while preserving index layout (keeps lifetimes like `'a` intact).
    out_chars: list[str] = []
    i = 0
    n_raw = len(body)
    while i < n_raw:
        if body[i] == '"':
            j = i + 1
            while j < n_raw:
                if body[j] == "\\":
                    j += 2
                    continue
                if body[j] == '"':
                    j += 1
                    break
                j += 1
            out_chars.append('""')
            i = j
            continue
        if body[i] == "'":
            ni = _skip_char_literal(body, i)
            if ni > i:
                out_chars.append("''")
                i = ni
                continue
        out_chars.append(body[i])
        i += 1
    clean = "".join(out_chars)
    n = len(clean)

    # Pre-scan lexical `{ ... }` scopes (`root`, `mod`, `impl`, `fn`, `other`), `use` imports, and local `trait`s.
    nested_item_spans: list[tuple[int, int]] = []
    self_recv_pat = re.compile(rf"^\s*(?:&(?:\s*'(?:r#)?{_IDENT_START_CLS}{_IDENT_CONT_CLS}*)?\s*)?(?:mut\s+)?self(?!{_IDENT_CONT_CLS})")

    scopes: list[dict] = [
        {
            "id": 0,
            "kind": "root",
            "parent": -1,
            "mod_path": file_mod_path,
            "open": 0,
            "close": n,
            "raw_uses": [],
            "local_traits": set(),
            "local_types": set(),
            "local_mods": set(),
            "aliases": {},
            "own_aliases": {},
            "opaque_globs": (),
            "own_opaque_globs": (),
            "impl_header": None,
            "impl_info": None,
            "fn_meta": None,
        }
    ]
    scope_stack: list[int] = [0]
    pending_scopes: dict[int, tuple[str, object]] = {}
    defined_mods: set[tuple[str, ...]] = {file_mod_path}

    def _current_mod() -> tuple[str, ...]:
        mods = [
            scopes[sid]["mod_seg"]
            for sid in scope_stack
            if scopes[sid]["kind"] == "mod"
        ]
        return file_mod_path + tuple(mods)

    def _current_impl_sid() -> int | None:
        for sid in reversed(scope_stack):
            k = scopes[sid]["kind"]
            if k == "impl":
                return sid
            if k in ("fn", "mod"):
                return None
        return None

    pos = 0
    while pos < n:
        ch = clean[pos]
        if ch == "{":
            info = pending_scopes.pop(pos, ("other", None))
            kind, payload = info
            parent_sid = scope_stack[-1]
            parent_mod = _current_mod()
            new_sid = len(scopes)
            mod_seg = payload if kind == "mod" else None
            mod_path = parent_mod + (mod_seg,) if kind == "mod" else parent_mod
            if kind == "mod" and mod_seg is not None:
                defined_mods.add(mod_path)
                scopes[parent_sid]["local_mods"].add(mod_seg)
            scopes.append(
                {
                    "id": new_sid,
                    "kind": kind,
                    "parent": parent_sid,
                    "mod_path": mod_path,
                    "mod_seg": mod_seg,
                    "open": pos,
                    "close": n,
                    "raw_uses": [],
                    "local_traits": set(),
                    "local_types": set(),
                    "local_mods": set(),
                    "aliases": {},
                    "own_aliases": {},
                    "opaque_globs": (),
                    "own_opaque_globs": (),
                    "impl_header": payload if kind == "impl" else None,
                    "impl_info": None,
                    "fn_meta": payload if kind == "fn" else None,
                }
            )
            scope_stack.append(new_sid)
            pos += 1
            continue
        if ch == "}":
            if len(scope_stack) > 1:
                pop_sid = scope_stack.pop()
                scopes[pop_sid]["close"] = pos + 1
                if scopes[pop_sid]["kind"] in ("fn", "mod", "impl"):
                    nested_item_spans.append((scopes[pop_sid]["open"], pos))
            pos += 1
            continue
        if clean[pos : pos + 2] == "r#" or _IDENT_WORD_RE.match(clean, pos):
            m_id = _IDENT_RAW_RE.match(clean, pos)
            if m_id is None:
                pos += 1
                continue
            raw_word = m_id.group(0)
            after_w = m_id.end()
            if raw_word == "use":
                bp = pos - 1
                while bp >= 0 and clean[bp].isspace():
                    bp -= 1
                if not (bp >= 0 and (clean[bp] == "." or clean[max(0, bp - 1) : bp + 1] == "::")):
                    u_start = _skip_ws_clean(clean, after_w)
                    if (
                        u_start < n
                        and clean[u_start] != "<"
                        and (
                            u_start > after_w
                            or clean[u_start : u_start + 2] == "::"
                            or clean[u_start] == "{"
                        )
                    ):
                        uk = u_start
                        dp = db = dc = da = 0
                        semi_pos = -1
                        bad_use = False
                        while uk < n:
                            uc = clean[uk]
                            if uc == "(":
                                if dc == 0:
                                    bad_use = True
                                    break
                                dp += 1
                            elif uc == ")":
                                if dp == 0:
                                    bad_use = True
                                    break
                                dp -= 1
                            elif uc == "[":
                                if dc == 0:
                                    bad_use = True
                                    break
                                db += 1
                            elif uc == "]":
                                if db == 0:
                                    bad_use = True
                                    break
                                db -= 1
                            elif uc == "{":
                                dc += 1
                            elif uc == "}":
                                if dc == 0:
                                    bad_use = True
                                    break
                                dc -= 1
                            elif uc == ";" and dp == 0 and db == 0 and dc == 0 and da == 0:
                                semi_pos = uk
                                break
                            elif uc in ("=", ".", "<", ">") and dp == 0 and db == 0:
                                bad_use = True
                                break
                            uk += 1
                        if not bad_use and semi_pos != -1:
                            scopes[scope_stack[-1]]["raw_uses"].append(clean[u_start:semi_pos])
                            pos = semi_pos + 1
                            continue
            elif raw_word == "trait":
                bp = pos - 1
                while bp >= 0 and clean[bp].isspace():
                    bp -= 1
                if not (bp >= 0 and (clean[bp] == "." or clean[max(0, bp - 1) : bp + 1] == "::")):
                    idx = _skip_ws_clean(clean, after_w)
                    if idx > after_w:
                        m_tr = _IDENT_RAW_RE.match(clean, idx)
                        if m_tr:
                            aft_tr = _skip_ws_clean(clean, m_tr.end())
                            if aft_tr < n and (
                                aft_tr > m_tr.end() or clean[aft_tr] in ("<", ":", "{", ";")
                            ):
                                scopes[scope_stack[-1]]["local_traits"].add(m_tr.group(1))
            elif raw_word in ("struct", "enum", "union", "type"):
                bp = pos - 1
                while bp >= 0 and clean[bp].isspace():
                    bp -= 1
                if not (bp >= 0 and (clean[bp] == "." or clean[max(0, bp - 1) : bp + 1] == "::")):
                    cur_sk = scopes[scope_stack[-1]]["kind"]
                    if raw_word != "type" or cur_sk in ("root", "mod", "fn"):
                        idx = _skip_ws_clean(clean, after_w)
                        if idx > after_w:
                            m_ty = _IDENT_RAW_RE.match(clean, idx)
                            if m_ty:
                                aft_ty = _skip_ws_clean(clean, m_ty.end())
                                ok_delim = ("<", "{") if raw_word == "union" else ("<", "(", "{", ";", "=")
                                if aft_ty < n and (
                                    (raw_word != "union" and aft_ty > m_ty.end())
                                    or clean[aft_ty] in ok_delim
                                ):
                                    scopes[scope_stack[-1]]["local_types"].add(m_ty.group(1))
            elif raw_word == "mod":
                idx = _skip_ws_clean(clean, after_w)
                m_mod = _IDENT_RAW_RE.match(clean, idx)
                if m_mod:
                    b_pos = _skip_ws_clean(clean, m_mod.end())
                    if b_pos < n and clean[b_pos] == "{":
                        pending_scopes[b_pos] = ("mod", m_mod.group(1))
            elif raw_word == "impl":
                idx = after_w
                paren_d = bracket_d = brace_d = angle_d = 0
                impl_open = -1
                while idx < n:
                    if clean[idx : idx + 2] in ("->", "=>"):
                        idx += 2
                        continue
                    c2 = clean[idx]
                    if c2 == "(":
                        paren_d += 1
                    elif c2 == ")" and paren_d > 0:
                        paren_d -= 1
                    elif c2 == "[":
                        bracket_d += 1
                    elif c2 == "]" and bracket_d > 0:
                        bracket_d -= 1
                    elif paren_d == 0 and bracket_d == 0:
                        if c2 == "<" and brace_d == 0:
                            angle_d += 1
                        elif c2 == ">" and angle_d > 0 and brace_d == 0:
                            angle_d -= 1
                        elif c2 == "{":
                            if angle_d == 0 and brace_d == 0:
                                impl_open = idx
                                break
                            brace_d += 1
                        elif c2 == "}" and brace_d > 0:
                            brace_d -= 1
                        elif c2 == ";" and angle_d == 0 and brace_d == 0:
                            break
                    idx += 1
                if impl_open != -1:
                    pending_scopes[impl_open] = ("impl", clean[after_w:impl_open])
            elif raw_word == "fn":
                idx = _skip_ws_clean(clean, after_w)
                m_fn = _IDENT_RAW_RE.match(clean, idx)
                if m_fn:
                    fn_name = m_fn.group(1)
                    si = _skip_ws_clean(clean, m_fn.end())
                    valid_fn = True
                    if si < n and clean[si] == "<":
                        g_end = _scan_balanced(clean, si, "<", ">")
                        if g_end == -1:
                            valid_fn = False
                        else:
                            si = _skip_ws_clean(clean, g_end + 1)
                    if valid_fn and si < n and clean[si] == "(":
                        p_end = _scan_balanced(clean, si, "(", ")")
                        if p_end != -1:
                            is_method = bool(self_recv_pat.match(clean[si + 1 : p_end]))
                            bi = p_end + 1
                            paren_d = bracket_d = angle_d = brace_d = 0
                            fn_open = -1
                            while bi < n:
                                if clean[bi : bi + 2] in ("->", "=>"):
                                    bi += 2
                                    continue
                                c2 = clean[bi]
                                if c2 == "(":
                                    paren_d += 1
                                elif c2 == ")" and paren_d > 0:
                                    paren_d -= 1
                                elif c2 == "[":
                                    bracket_d += 1
                                elif c2 == "]" and bracket_d > 0:
                                    bracket_d -= 1
                                elif brace_d > 0:
                                    if c2 == "{":
                                        brace_d += 1
                                    elif c2 == "}":
                                        brace_d -= 1
                                elif paren_d == 0 and bracket_d == 0:
                                    if c2 == "<":
                                        angle_d += 1
                                    elif c2 == ">" and angle_d > 0:
                                        angle_d -= 1
                                    elif angle_d == 0:
                                        if c2 == ";":
                                            break
                                        if c2 == "{":
                                            fn_open = bi
                                            break
                                    elif c2 == "{":
                                        brace_d += 1
                                elif c2 == "{":
                                    brace_d += 1
                                bi += 1
                            if fn_open != -1:
                                pending_scopes[fn_open] = (
                                    "fn",
                                    (fn_name, is_method, _current_mod(), _current_impl_sid()),
                                )
            pos = after_w
            continue
        pos += 1

    # Seed `mod_exports` with all declared items in all modules BEFORE resolving `use` / globs (order-independent).
    mod_exports: dict[tuple[str, ...], dict[str, tuple[str, ...] | None]] = {}
    mod_opaque_globs: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] = {}
    for sc in scopes:
        if sc["kind"] in ("root", "mod"):
            mp = sc["mod_path"]
            exp = mod_exports.setdefault(mp, {})
            for lt in sc["local_traits"]:
                exp[lt] = mp + (lt,)
            for lty in sc["local_types"]:
                exp[lty] = mp + (lty,)
            for lm in sc["local_mods"]:
                exp[lm] = mp + (lm,)

    def _resolve_scope_uses(sc: dict, is_mod_scope: bool) -> None:
        sk = sc["kind"]
        mp = sc["mod_path"]
        parent_sid = sc["parent"]
        if is_mod_scope or parent_sid == -1:
            base_aliases: dict[str, tuple[str, ...] | None] = {}
            base_opaque: tuple[tuple[str, ...], ...] = ()
        else:
            base_aliases = {k: v for k, v in scopes[parent_sid]["aliases"].items() if k != "*"}
            base_opaque = scopes[parent_sid]["opaque_globs"]

        local_trait_or_type = sc["local_traits"] | sc["local_types"]
        own_explicit: dict[str, tuple[str, ...] | None] = {}
        for lt in sc["local_traits"]:
            own_explicit[lt] = None
        for lty in sc["local_types"]:
            own_explicit[lty] = None
        for lm in sc["local_mods"]:
            own_explicit[lm] = mp + (lm,)

        flat_entries: list[tuple[list[str], bool, str]] = []
        for tree_src in sc["raw_uses"]:
            flat_entries.extend(_parse_use_tree_entries(tree_src))

        for _pass_idx in range(2):
            lookup = {**base_aliases, **own_explicit}
            for full_segs, has_lead, local_alias in flat_entries:
                if local_alias == "*":
                    continue
                if local_alias in local_trait_or_type:
                    continue
                if not has_lead and full_segs and full_segs[0] in own_explicit and len(full_segs) > 1:
                    base_c = own_explicit[full_segs[0]]
                    if base_c is not None:
                        if base_c and base_c[0] == "__std__":
                            canon = _normalize_std_canon_path(base_c + tuple(full_segs[1:]))
                        else:
                            comb = base_c + tuple(full_segs[1:])
                            if comb and comb[0] in ("std", "core", "alloc"):
                                canon = _normalize_std_canon_path(comb)
                            else:
                                canon = _follow_mod_exports(comb, mod_exports)
                    else:
                        canon = _resolve_canonical_path(
                            full_segs, has_lead, mp, base_aliases, mod_exports, is_trait=False
                        )
                elif not has_lead and full_segs == [local_alias] and local_alias in base_aliases:
                    canon = _resolve_canonical_path(
                        full_segs, has_lead, mp, base_aliases, mod_exports, is_trait=False
                    )
                else:
                    use_al = (
                        lookup
                        if (not full_segs or len(full_segs) > 1 or full_segs[0] != local_alias)
                        else base_aliases
                    )
                    canon = _resolve_canonical_path(
                        full_segs, has_lead, mp, use_al, mod_exports, is_trait=False
                    )
                if canon is not None:
                    own_explicit[local_alias] = canon
                    if sk in ("root", "mod"):
                        mod_exports.setdefault(mp, {})[local_alias] = canon

        own_glob_aliases: dict[str, tuple[str, ...] | None] = {}
        own_opaque_set: set[tuple[str, ...]] = set()
        lookup_glob = {**base_aliases, **own_explicit}
        for full_segs, has_lead, local_alias in flat_entries:
            if local_alias != "*":
                continue
            prefix_canon = _resolve_canonical_path(
                full_segs, has_lead, mp, lookup_glob, mod_exports, is_trait=False
            )
            if prefix_canon is None:
                continue
            if prefix_canon and prefix_canon[0] == "__std__":
                for k_p, v_p in _STD_PRELUDE_CANON.items():
                    if k_p in own_explicit:
                        continue
                    if v_p[:-1] == prefix_canon or prefix_canon[:2] == ("__std__", "prelude"):
                        own_glob_aliases.setdefault(k_p, v_p)
            elif prefix_canon in defined_mods:
                for k_e, v_e in mod_exports.get(prefix_canon, {}).items():
                    if k_e in own_explicit:
                        continue
                    own_glob_aliases.setdefault(k_e, v_e)
                    if sk in ("root", "mod") and v_e != mp + (k_e,):
                        mod_exports.setdefault(mp, {}).setdefault(k_e, v_e)
                if prefix_canon in mod_opaque_globs:
                    own_opaque_set.update(mod_opaque_globs[prefix_canon])
            else:
                own_opaque_set.add(prefix_canon)

        own_aliases = {**own_glob_aliases, **own_explicit}
        merged = dict(base_aliases)
        merged.update(own_aliases)
        own_opaque_sorted = tuple(sorted(own_opaque_set))
        all_opaque_sorted = tuple(sorted(set(base_opaque) | own_opaque_set))
        if all_opaque_sorted:
            merged["*"] = all_opaque_sorted
        sc["own_aliases"] = own_aliases
        sc["own_opaque_globs"] = own_opaque_sorted
        sc["opaque_globs"] = all_opaque_sorted
        sc["aliases"] = merged
        if is_mod_scope and all_opaque_sorted:
            mod_opaque_globs[mp] = all_opaque_sorted

    # Resolve module scopes (`root`/`mod`) across multiple passes to reach mutual-glob fixpoint.
    for _mod_pass in range(3):
        for sc in scopes:
            if sc["kind"] in ("root", "mod"):
                _resolve_scope_uses(sc, is_mod_scope=True)
    for sc in scopes:
        if sc["kind"] not in ("root", "mod"):
            _resolve_scope_uses(sc, is_mod_scope=False)

    # Resolve all `impl` targets/traits once enclosing module/block `use` declarations are complete.
    for sc in scopes:
        if sc["kind"] == "impl":
            sc["impl_info"] = _parse_impl_target(
                sc["impl_header"], sc["mod_path"], sc["aliases"], mod_exports
            )

    nested_item_spans.sort()
    for sc in scopes:
        if sc["kind"] != "fn":
            continue
        brace_open = sc["open"]
        brace_close = _scan_balanced(clean, brace_open, "{", "}")
        if brace_close == -1:
            continue
        fn_name, is_method, snap_mod, impl_sid = sc["fn_meta"]
        snap_impl = scopes[impl_sid]["impl_info"] if impl_sid is not None else None
        body_start = brace_open + 1
        inner_spans = [
            (max(body_start, sp_a), min(brace_close, sp_b + 1))
            for sp_a, sp_b in nested_item_spans
            if sp_a > brace_open and sp_b < brace_close
        ]
        if inner_spans:
            buf = list(clean[body_start:brace_close])
            for sp_a, sp_b in inner_spans:
                lo = sp_a - body_start
                hi = sp_b - body_start
                buf[lo:hi] = [" "] * (hi - lo)
            fn_body = "".join(buf)
        else:
            fn_body = clean[body_start:brace_close]

        inner_alias_spans: list[
            tuple[int, int, dict[str, tuple[str, ...] | None], tuple[tuple[str, ...], ...]]
        ] = []
        fn_sid = sc["id"]
        for ch_sc in scopes[fn_sid + 1 :]:
            if ch_sc["open"] >= brace_close:
                break
            if ch_sc["kind"] != "other" or (
                not ch_sc["own_aliases"] and not ch_sc["own_opaque_globs"]
            ):
                continue
            p_walk = ch_sc["parent"]
            belongs = True
            while p_walk != -1 and p_walk != fn_sid:
                if scopes[p_walk]["kind"] in ("fn", "mod", "impl"):
                    belongs = False
                    break
                p_walk = scopes[p_walk]["parent"]
            if belongs and p_walk == fn_sid:
                lo_c = max(0, ch_sc["open"] - body_start)
                hi_c = min(len(fn_body), ch_sc["close"] - body_start)
                if lo_c < hi_c:
                    inner_alias_spans.append(
                        (lo_c, hi_c, ch_sc["own_aliases"], ch_sc["own_opaque_globs"])
                    )
        inner_alias_spans.sort(key=lambda t: (t[1] - t[0]), reverse=True)

        if _body_calls_self(
            fn_body,
            fn_name,
            is_method,
            snap_mod,
            snap_impl,
            sc["aliases"],
            mod_exports,
            inner_alias_spans or None,
        ):
            hits.append(fn_name)
    return hits


_FORBIDDEN_SENSORY_TOKENS = [
    "global", "world", "entity_id", "emitter_id",
    "target_id", "species", "position", "coord",
]


def _check_local_sensory_input(proto_body: str) -> list[str]:
    m = re.search(r"pub struct LocalSensoryInput\s*\{(.*?)\}", proto_body, flags=re.S)
    if not m:
        return ["missing:LocalSensoryInput struct not found"]
    fields = m.group(1)
    bad = []
    for fm in re.finditer(r"(?:pub(?:\s*\([^)]*\))?\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*:", fields):
        field_name = fm.group(1)
        for forbidden in _FORBIDDEN_SENSORY_TOKENS:
            if re.search(rf"(?:^|_){forbidden}(?:_|$|[0-9])", field_name, flags=re.I):
                bad.append(f"{field_name} ({forbidden})")
    return bad


def run_audit() -> dict:
    findings: list[dict] = []

    def add(rule: str, path: Path, detail: str) -> None:
        findings.append(
            {
                "rule": rule,
                "path": path.relative_to(ROOT).as_posix(),
                "detail": detail,
            }
        )

    for crate in SIM_CRATES:
        src_dir = ROOT / crate / "src"
        if not src_dir.exists():
            continue
        for rs in sorted(src_dir.rglob("*.rs")):
            raw = rs.read_text(encoding="utf-8")
            body = strip_comments_and_tests(raw)
            for name, pat in _GLOBAL_RULES:
                for m in pat.finditer(body):
                    add(name, rs, m.group(0))
            for pat in (_STD_TRANSCENDENTALS_DOT, _STD_TRANSCENDENTALS_PATH):
                for m in pat.finditer(body):
                    add("banned_std_transcendental", rs, m.group(0))
            if crate == "sim-geo":
                for name, pat in _GEO_ONLY_RULES:
                    for m in pat.finditer(body):
                        add(name, rs, m.group(0))
            f_mod = _rs_file_mod_path(src_dir, rs)
            for fn_name in detect_self_recursion(body, f_mod):
                add("banned_recursion_in_sim", rs, f"fn {fn_name}")

    # Check LocalSensoryInput purity in protocol/src/lib.rs
    proto_lib = ROOT / "protocol" / "src" / "lib.rs"
    proto_body = strip_comments_and_tests(proto_lib.read_text(encoding="utf-8"))
    for bad in _check_local_sensory_input(proto_body):
        if bad.startswith("missing:"):
            add("missing_local_sensory_input", proto_lib, bad.split(":", 1)[1])
        else:
            add("omniscience_in_local_sensory_input", proto_lib, bad)

    # Check DeathCause enum variants subset
    m_dc = re.search(r"pub enum DeathCause\s*\{(.*?)\}", proto_body, flags=re.S)
    allowed_dc = {
        "AtpStarvation", "Thermal", "Hypoxia", "Desiccation", "Mechanical",
        "Predation", "ViralLysis", "Senescence", "Toxin", "Radiation", "Autoimmune",
    }
    if not m_dc:
        add("missing_death_cause", proto_lib, "DeathCause not found")
    else:
        variants = [v.strip().rstrip(",") for v in m_dc.group(1).splitlines() if v.strip()]
        for v in variants:
            if v not in allowed_dc:
                add("banned_death_cause_variant", proto_lib, v)

    # Check brain/controller files do not receive global positions or organism lists
    for rs in sorted((ROOT / "sim-life" / "src").rglob("*.rs")):
        if rs.name in ("brain.rs", "senses.rs"):
            body = strip_comments_and_tests(rs.read_text(encoding="utf-8"))
            if re.search(r"fn\s+(observe|step_brain|plan)\s*\([^)]*(World|Organism|Geo)", body):
                add("controller_omniscience_arg", rs, "brain takes World/Organism/Geo directly")

    # Check scripts do not use ulimit -v
    scripts_dir = ROOT / "scripts"
    if scripts_dir.exists():
        for sc in sorted(scripts_dir.iterdir()):
            if sc.is_file() and sc.name != "static_audit.py":
                txt = sc.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"\bulimit\s+-v\b", txt):
                    add("banned_ulimit_v", sc, "ulimit -v")

    return {
        "ok": len(findings) == 0,
        "finding_count": len(findings),
        "findings": findings,
        "checked_crates": SIM_CRATES,
        "checks": [
            "banned_body_plan_enum",
            "banned_species_strain_shortcut",
            "banned_controller_flags",
            "banned_hashmap_in_sim",
            "banned_thread_count_dep",
            "banned_magic_propulsion",
            "banned_direct_propulsion",
            "banned_std_transcendental",
            "banned_geo_mortality_shortcut",
            "banned_direct_sea_write",
            "banned_recursion_in_sim",
            "local_sensory_input_purity",
            "death_cause_subset",
            "controller_omniscience_arg",
            "banned_ulimit_v",
        ],
    }


def run_self_tests() -> dict:
    def _has_trans(src: str) -> list[str]:
        stripped = strip_comments_and_tests(src)
        return [
            m.group(0)
            for pat in (_STD_TRANSCENDENTALS_DOT, _STD_TRANSCENDENTALS_PATH)
            for m in pat.finditer(stripped)
        ]

    cases: list[tuple[str, bool]] = [
        # Stripper: macro braces in headers, never-type `!`, const/static brace init, mod/impl, macros
        (
            "strip_macro_fn_ret",
            len(_has_trans("#[cfg(test)] fn f() -> ty!{ 1.0_f64.sqrt() } { let _ = x.sin(); }\nfn live() {}")) == 0
            and "live" in strip_comments_and_tests("#[cfg(test)] fn f() -> ty!{ a } { 1 }\nfn live() {}"),
        ),
        (
            "strip_macro_path_fn_ret",
            len(_has_trans("#[cfg(test)] fn f() -> a::b!{ x } { let _ = 1.0_f64.sqrt(); }\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] fn f() -> a::b!{ x } { 1 }\nfn ok() {}"),
        ),
        (
            "strip_macro_impl_target",
            len(_has_trans("#[cfg(test)] impl a::b!{ x } { fn m() { 1.0_f64.sin(); } }\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] impl a::b!{ x } { fn m() {} }\nfn ok() {}"),
        ),
        (
            "strip_macro_raw_ident_impl",
            len(_has_trans("#[cfg(test)] impl r#for!{ x } { fn m() { 1.0_f64.cos(); } }\nfn ok() {}")) == 0,
        ),
        (
            "strip_struct_where_macro",
            len(_has_trans("#[cfg(test)] struct S<T> where T: m!{ A } { x: T }\nfn ok() { let _ = 1.0_f64.sqrt(); }")) == 1
            and "x_field" not in strip_comments_and_tests("#[cfg(test)] struct S<T> where T: m!{ A } { x_field: T }\nfn ok() {}")
            and "ok" in strip_comments_and_tests("#[cfg(test)] struct S<T> where T: m!{ A } { x_field: T }\nfn ok() {}"),
        ),
        (
            "strip_never_fn_ret",
            len(_has_trans("#[cfg(test)] fn div() -> ! { let _ = 1.0_f64.sqrt(); loop {} }\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] fn div() -> ! { loop {} }\nfn ok() {}"),
        ),
        (
            "strip_never_impl_for_bang",
            len(_has_trans("#[cfg(test)] impl Trait for ! { fn m() { 1.0_f64.sqrt(); } }\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] impl Trait for ! { fn m() {} }\nfn ok() {}"),
        ),
        (
            "strip_never_impl_for_bang_inner_cfg",
            len(_has_trans("impl Trait for ! { #[cfg(test)] fn t() { 1.0_f64.sqrt(); } fn ok() {} }")) == 0
            and "ok" in strip_comments_and_tests("impl Trait for ! { #[cfg(test)] fn t() {} fn ok() {} }"),
        ),
        (
            "strip_never_impl_bare",
            len(_has_trans("#[cfg(test)] impl ! { fn m() { 1.0_f64.sqrt(); } }\nfn ok() {}")) == 0,
        ),
        (
            "strip_const_and_static_brace",
            len(_has_trans("#[cfg(test)] const C: usize = { 1 };\n#[cfg(test)] static S: usize = { let _ = 2.0_f64.sqrt(); 2 };\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] const C: usize = { 1 }; #[cfg(test)] static S: usize = { 2 }; fn ok() {}"),
        ),
        (
            "strip_mod_cfg_test",
            len(_has_trans("#[cfg(test)] mod tests { fn t() { let _ = 1.0_f64.sin(); } }\nfn ok() {}")) == 0
            and "ok" in strip_comments_and_tests("#[cfg(test)] mod tests { fn t() {} }\nfn ok() {}"),
        ),
        (
            "keep_cfg_test_inside_macro_body",
            "keep_me" in strip_comments_and_tests("my_macro! { #[cfg(test)] fn keep_me() {} }"),
        ),
        # Transcendental detectors
        ("ban_dot_sqrt", len(_has_trans("fn g(x: f64) -> f64 { x.sqrt() }")) == 1),
        ("ban_f64_path_sqrt", len(_has_trans("fn g(x: f64) -> f64 { f64::sqrt(x) }")) == 1),
        ("ban_angle_f32_sin", len(_has_trans("fn g(x: f32) -> f32 { <f32>::sin(x) }")) == 1),
        ("ban_std_f64_powf", len(_has_trans("fn g(x: f64) -> f64 { std::f64::powf(x, 2.0) }")) == 1),
        ("ban_core_f32_cos", len(_has_trans("fn g(x: f32) -> f32 { core::f32::cos(x) }")) == 1),
        ("allow_libm_sqrt", len(_has_trans("fn g(x: f64) -> f64 { libm::sqrt(x) }")) == 0),
        # Self-recursion detectors
        ("guard_myself_other_method", detect_self_recursion("fn step(myself: &Obj) { myself.step(); }") == []),
        ("guard_myself_self_dot", detect_self_recursion("fn step(myself: &Obj) { self.step(); }") == []),
        ("guard_self_id_other_call", detect_self_recursion("fn step(self_id: u64) { other.step(self_id); }") == []),
        ("catch_assoc_self_colons", detect_self_recursion("fn build(x: i32) { Self::build(x); }") == ["build"]),
        ("catch_assoc_with_self_id", detect_self_recursion("fn build(self_cfg: usize) { Self::build(self_cfg); }") == ["build"]),
        ("catch_free_fn_rec", detect_self_recursion("fn rec(n: u32) -> u32 { rec(n - 1) }") == ["rec"]),
        ("catch_ref_self_rec", detect_self_recursion("fn step(&self) { self.step(); }") == ["step"]),
        ("catch_lifetime_mut_self_rec", detect_self_recursion("fn step(&'a mut self) { self.step(); }") == ["step"]),
        ("catch_boxed_self_rec", detect_self_recursion("fn step(self: Box<Self>) { self.step(); }") == ["step"]),
        ("skip_trait_semi_decl", detect_self_recursion("trait T { fn bar(&self); } fn after(x: &S) { x.bar(); }") == []),
        ("allow_nonrec_other_dot", detect_self_recursion("fn walk(x: &S) { other.walk(x); }") == []),
        # Wave 21 hardened cases (Sol + Astra false-negative & regression checks)
        ("catch_rec_array_ret_semi", detect_self_recursion("fn cycle() -> [u8; 1] { cycle() }") == ["cycle"]),
        ("catch_rec_turbofish_free", detect_self_recursion("fn f<T>() { f::<T>(); }") == ["f"]),
        ("catch_rec_turbofish_method", detect_self_recursion("fn f<T>(&self) { self.f::<T>(); }") == ["f"]),
        ("catch_rec_nested_turbofish_free", detect_self_recursion("fn f<T>() { f::<Vec<u8>>(); }") == ["f"]),
        ("catch_rec_checkpoint_cycle_option", detect_self_recursion("fn checkpoint_cycle<T>() { checkpoint_cycle::<Option<u8>>(); }") == ["checkpoint_cycle"]),
        ("catch_rec_turbofish_fn_arrow", detect_self_recursion("fn f<T>() { f::<Box<dyn Fn() -> Option<u8>>>(); }") == ["f"]),
        ("catch_rec_nested_turbofish_method", detect_self_recursion("fn f<T>(&self) { self.f::<Option<Vec<u8>>>(); }") == ["f"]),
        ("catch_rec_crate_qualified", detect_self_recursion("fn f() { crate::f(); }") == ["f"]),
        ("catch_rec_self_mod_qualified", detect_self_recursion("fn f() { self::f(); }") == ["f"]),
        ("catch_rec_super_mod_qualified", detect_self_recursion("mod sub { fn f() { super::sub::f(); } }") == ["f"]),
        ("catch_rec_crate_sub_turbofish", detect_self_recursion("fn f<T>() { crate::sub::f::<Vec<u8>>(); }", ("sub",)) == ["f"]),
        ("catch_rec_qual_method_brain_w23", detect_self_recursion("struct W23; impl W23 { fn checked(self) { crate::brain::W23::checked(self); } }", ("brain",)) == ["checked"]),
        ("catch_rec_qual_method_root_probe", detect_self_recursion("struct Probe; impl Probe { fn f(self) { crate::Probe::f(self); } }", ()) == ["f"]),
        ("catch_rec_qual_method_self_mod", detect_self_recursion("struct W23; impl W23 { fn checked(self) { self::W23::checked(self); } }", ("brain",)) == ["checked"]),
        ("catch_rec_ufcs_self_trait", detect_self_recursion("struct W23; impl Tr for W23 { fn checked(self) { <Self as Tr>::checked(self); } }", ("brain",)) == ["checked"]),
        ("catch_rec_ufcs_crate_path_trait", detect_self_recursion("struct W23; impl Tr for W23 { fn checked(self) { <crate::brain::W23 as Tr>::checked(self); } }", ("brain",)) == ["checked"]),
        ("catch_rec_const_generic_cmp_self", detect_self_recursion("fn flag<const B: usize>() { self::flag::<{ (2 > 1) as usize }>(); }") == ["flag"]),
        ("catch_rec_const_generic_cmp_bare", detect_self_recursion("fn f<const B: usize>() { f::<{ (1 > 0) as usize }>(); }") == ["f"]),
        ("catch_rec_const_generic_method", detect_self_recursion("struct S; impl S { fn f<const B: usize>(&self) { self.f::<{ (2 > 1) as usize }>(); } }") == ["f"]),
        ("catch_rec_ret_const_array_cmp", detect_self_recursion("fn f() -> [u8; { 2 > 1 } as usize] { f() }") == ["f"]),
        ("allow_nonrec_crate_other_fn", detect_self_recursion("fn f() { crate::other::f(); }") == []),
        ("allow_nonrec_cross_mod_distinct_crate", detect_self_recursion("mod w23a { fn distinct() { crate::w23b::distinct(); } }") == []),
        ("allow_nonrec_cross_mod_distinct_super", detect_self_recursion("mod w23a { fn distinct() { super::w23b::distinct(); } }") == []),
        ("allow_nonrec_cross_mod_distinct_rel", detect_self_recursion("mod w23a { fn distinct() { w23b::distinct(); } }") == []),
        ("allow_nonrec_sub_calling_super", detect_self_recursion("mod sub { fn f() { super::f(); } }") == []),
        ("allow_nonrec_other_mod_same_type_method", detect_self_recursion("mod m { struct W23; impl W23 { fn checked(self) { crate::other::W23::checked(self); } } }") == []),
        ("catch_rec_with_char_literal_brace", detect_self_recursion("fn f() { let _ = '{'; f(); }") == ["f"]),
        ("allow_nonrec_libm_qualified", detect_self_recursion("fn f(x: f64) -> f64 { libm::f(x) }") == []),
        ("allow_nonrec_other_nested_turbofish", detect_self_recursion("fn f<T>(&self) { other.f::<Vec<u8>>(); }") == []),
        ("skip_trait_array_ret_semi", detect_self_recursion("trait T { fn decl() -> [u8; 1]; }") == []),
        ("ban_spaced_f64_sqrt", len(_has_trans("fn g(x: f64) -> f64 { f64 :: sqrt(x) }")) == 1),
        ("ban_dot_sin_cos", len(_has_trans("fn g(x: f64) -> (f64, f64) { x.sin_cos() }")) == 1),
        ("allow_libm_sincos", len(_has_trans("fn g(x: f64) -> (f64, f64) { libm::sincos(x) }")) == 0),
        ("catch_sensory_global_x", any("global_x" in x for x in _check_local_sensory_input("pub struct LocalSensoryInput { pub global_x: f32, }"))),
        ("allow_sensory_clean_fields", _check_local_sensory_input("pub struct LocalSensoryInput { pub photons: [f64; 5], pub temperature_k: f64, }") == []),
        ("ban_direct_pos_propulsion", any(pat.search(strip_comments_and_tests("fn m(pos: &mut f64, forward: f64, speed: f64) { *pos += forward * speed; }")) for name, pat in _GLOBAL_RULES if name == "banned_direct_propulsion")),
        # Wave 25 hardened cases (Astra #4 + Sol #3: r# raw idents, parens, trait impls, nested fn exclusion, Unicode)
        ("catch_rec_raw_ident_mod_path", detect_self_recursion("mod r#m { fn f() { crate::r#m::f(); } }") == ["f"]),
        ("catch_rec_raw_ident_crate_mod", detect_self_recursion("mod m { fn f() { crate::r#m::f(); } }") == ["f"]),
        ("catch_rec_raw_ident_fn", detect_self_recursion("fn r#match() { r#match(); }") == ["match"]),
        ("catch_rec_paren_assoc_self", detect_self_recursion("fn f() { (Self::f)(); }") == ["f"]),
        ("catch_rec_double_paren_assoc_tick", detect_self_recursion("struct S; impl S { fn tick(self) { ((Self::tick))(self); } }") == ["tick"]),
        ("allow_nonrec_passed_self_fn_val", detect_self_recursion("fn f() { foo(Self::f)(); }") == []),
        ("catch_rec_trait_qualified_tick", detect_self_recursion("struct S; trait T { fn tick(self); } impl T for S { fn tick(self) { T::tick(self); } }") == ["tick"]),
        ("catch_rec_sub_trait_qualified_tick", detect_self_recursion("struct S; impl sub::T for S { fn tick(self) { sub::T::tick(self); } }") == ["tick"]),
        ("allow_nonrec_default_field_in_impl_default", detect_self_recursion("struct S { x: Vec<u8> } impl Default for S { fn default() -> Self { Self { x: Default::default() } } }") == []),
        ("catch_rec_ufcs_self_default", detect_self_recursion("struct S { x: Vec<u8> } impl Default for S { fn default() -> Self { <Self as Default>::default() } }") == ["default"]),
        ("allow_nonrec_nested_helper_calls_outer", detect_self_recursion("fn tick() { fn helper() { tick(); } }") == []),
        ("catch_rec_nested_helper_calls_self", detect_self_recursion("fn tick() { fn helper() { helper(); } }") == ["helper"]),
        ("catch_rec_unicode_greek", detect_self_recursion("fn φ() { φ(); }") == ["φ"]),
        ("catch_rec_unicode_cafe", detect_self_recursion("fn café() { café(); }") == ["café"]),
        # Wave 26 hardened cases (Astra #7 + Carbon Note #1)
        ("catch_rec_paren_self_method", detect_self_recursion("struct S; impl S { fn tick(&self) { (self).tick(); } }") == ["tick"]),
        ("catch_rec_paren_deref_mut_self_method", detect_self_recursion("struct S; impl S { fn tick(&mut self) { ((&mut *self)).tick(); } }") == ["tick"]),
        ("allow_nonrec_call_result_dot_tick", detect_self_recursion("struct S; impl S { fn tick(&self) { foo(self).tick(); } }") == []),
        ("catch_rec_trait_paren_self", detect_self_recursion("struct S; trait T { fn tick(self); } impl T for S { fn tick(self) { T::tick((self)); } }") == ["tick"]),
        ("catch_rec_trait_mut_deref_self", detect_self_recursion("struct S; trait T { fn tick(&mut self); } impl T for S { fn tick(&mut self) { T::tick(&mut *self); } }") == ["tick"]),
        ("catch_rec_trait_default_tail", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { Default::default() } }") == ["default"]),
        ("catch_rec_trait_default_paren_tail", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { (Default::default()) } }") == ["default"]),
        ("catch_rec_trait_default_early_return", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { if c { return Default::default(); } Self } }") == ["default"]),
        ("catch_rec_trait_default_let_self", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let x: Self = Default::default(); x } }") == ["default"]),
        ("catch_rec_unicode_nfd_vs_nfc", detect_self_recursion("fn cafe\u0301() { café(); }") == ["café"]),
        ("catch_rec_unicode_non_precomposed_combining", detect_self_recursion("fn x\u0301() { x\u0301(); }") == ["x\u0301"]),
        # Wave 29 hardened cases (Astra #13 + Sol #6 + Carbon #5: XID_Continue, block callees/receivers, Default::default() locals & branches)
        ("catch_rec_unicode_xid_middle_dot", detect_self_recursion("fn a\u00b7b() { a\u00b7b(); }") == ["a\u00b7b"]),
        ("catch_rec_block_wrapped_callee", detect_self_recursion("fn tick() { ({ tick })(); }") == ["tick"]),
        ("catch_rec_stmt_unsafe_block_callee", detect_self_recursion("fn tick() { ({ let _ = 1; unsafe { tick } })(); }") == ["tick"]),
        ("allow_nonrec_block_arg_call_callee", detect_self_recursion("fn tick() { { foo(tick) }(); }") == []),
        ("catch_rec_block_self_method", detect_self_recursion("struct S; impl S { fn tick(&self) { { self }.tick(); } }") == ["tick"]),
        ("catch_rec_unsafe_stmt_block_self_method", detect_self_recursion("struct S; impl S { fn tick(&self) { unsafe { let _ = 1; self }.tick(); } }") == ["tick"]),
        ("allow_nonrec_block_other_method", detect_self_recursion("struct S; impl S { fn tick(&self) { { let _ = self; other }.tick(); } }") == []),
        ("catch_rec_default_let_unannotated", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let value = Default::default(); value } }") == ["default"]),
        ("catch_rec_default_let_mut", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let mut x = Default::default(); x } }") == ["default"]),
        ("catch_rec_default_let_chain", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let x = Default::default(); let y = x; y } }") == ["default"]),
        ("catch_rec_default_if_branch", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { if c { Default::default() } else { S(0) } } }") == ["default"]),
        ("catch_rec_default_else_branch", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { if c { S(0) } else { Default::default() } } }") == ["default"]),
        ("catch_rec_default_match_arm", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { match k { 0 => Default::default(), _ => S(0) } } }") == ["default"]),
        ("allow_nonrec_default_let_u32_in_S", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x: u32 = Default::default(); S(x) } }") == []),
        ("allow_nonrec_default_let_inferred_in_S", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = Default::default(); S(x) } }") == []),
        # Wave 31 hardened cases (Astra #10 + Carbon Minor: semicolon-less block stmts, arbitrary nesting depth, plain reassignments)
        ("catch_rec_semicolonless_if_prefix_callee", detect_self_recursion("fn tick() { ({ if true {} tick })() }") == ["tick"]),
        ("catch_rec_semicolonless_if_else_match_loop_callee", detect_self_recursion("fn tick() { ({ if a { 1 } else if b { 2 } else { 3 } match k { _ => () } 'lbl: loop { break; } { let _ = 1; } tick })() }") == ["tick"]),
        ("allow_nonrec_if_else_callee_without_trailing_self", detect_self_recursion("fn tick() { ({ if true { other } else { other2 } })() }") == []),
        ("catch_rec_deep_24_parens_return_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { " + "(" * 24 + "Default::default()" + ")" * 24 + " } }") == ["default"]),
        ("catch_rec_deep_24_parens_let_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let x = " + "(" * 24 + "Default::default()" + ")" * 24 + "; x } }") == ["default"]),
        ("catch_rec_deep_20_elseif_chain", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = " + " ".join(["if c { S(0) } else"] * 20) + " { Default::default() }; x } }") == ["default"]),
        ("catch_rec_reassigned_local_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let mut x; x = Default::default(); x } }") == ["default"]),
        ("catch_rec_reassigned_typed_self_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let mut x: Self; x = Default::default(); loop {} } }") == ["default"]),
        ("allow_nonrec_reassigned_u32_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x: u32; x = Default::default(); S(x) } }") == []),
        ("self_expr_allows_semicolonless_if_prefix", _is_self_expr("{ if true {} self }") is True),
        ("self_expr_rejects_tail_if_else_branch", _is_self_expr("{ if true { other } else { self } }") is False),
        # Wave 32 hardened cases (Astra #10 + Carbon Minor: no-space block punctuation, lexical scoping/shadowing, raw idents)
        ("catch_rec_nospace_if_paren_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { if(flag){side();} Default::default() } }") == ["default"]),
        ("catch_rec_nospace_while_paren_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { while(flag){} Default::default() } }") == ["default"]),
        ("catch_rec_nospace_match_paren_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { match(x){_=>{}} Default::default() } }") == ["default"]),
        ("catch_rec_nospace_for_paren_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { for(a,b) in it{} Default::default() } }") == ["default"]),
        ("allow_nonrec_nospace_if_paren_u32_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { if(flag){let _ = u32::default();} S(0) } }") == []),
        ("block_tail_expr_strips_nospace_if_paren", _block_tail_expr(" if(flag){bar()} baz ", False).strip() == "baz"),
        ("block_tail_expr_has_following_expr_only_nospace_if", _block_tail_expr(" if(flag){bar()} ", True) == ""),
        ("allow_nonrec_inner_shadowed_u32_same_name", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); { let mut x = 0u32; x = u32::default(); let _ = x; } x } }") == []),
        ("allow_nonrec_same_block_shadowed_before_outer", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = 0u32; x = u32::default(); let x = S(0); x } }") == []),
        ("catch_rec_inner_init_mutates_outer_returned_var", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = S(0); { let _y = { x = Default::default(); 0u32 }; } x } }") == ["default"]),
        ("catch_rec_inner_init_mutates_outer_before_shadow", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = S(0); { let x: u32 = { x = Default::default(); 0 }; let _ = x; } x } }") == ["default"]),
        ("catch_rec_raw_ident_binding_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let mut r#match = Default::default(); r#match } }") == ["default"]),
        ("catch_rec_nospace_if_before_reassignment", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = S(0); if(flag){} x = Default::default(); x } }") == ["default"]),
        ("catch_rec_array_type_semicolon_let_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let x: [Self; 1] = Default::default(); loop {} } }") == ["default"]),
        # Wave 33 hardened cases (Astra #4: if let / while let / for pattern scopes & non-invoking Self generics)
        ("allow_nonrec_if_let_shadow_outer_returned_var", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); if let Some(mut x) = Some(1u32) { x = Default::default(); let _ = x; } x } }") == []),
        ("allow_nonrec_for_pat_shadow_outer_returned_var", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); for mut x in [1u32] { x = Default::default(); let _ = x; } x } }") == []),
        ("allow_nonrec_while_let_shadow_outer_returned_var", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); while let Some(mut x) = None::<u32> { x = Default::default(); let _ = x; } x } }") == []),
        ("allow_nonrec_destructuring_let_shadow_outer", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); let (mut x, _) = (0u32, 1u32); x = Default::default(); S(x) } }") == []),
        ("catch_rec_if_let_scrutinee_mutates_outer_returned_var", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = S(0); if let Some(x) = { x = Default::default(); Some(1u32) } { let _ = x; } x } }") == ["default"]),
        ("catch_rec_if_let_pattern_var_returned", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { if let Some(mut x) = opt { x = Default::default(); return x; } S(0) } }") == ["default"]),
        ("allow_nonrec_option_self_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let _x: Option<Self> = Default::default(); S(0) } }") == []),
        ("allow_nonrec_core_option_self_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x: core::option::Option<Self>; x = Default::default(); let _ = x; S(0) } }") == []),
        ("allow_nonrec_vec_and_zero_array_self_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let _v: Vec<Self> = Default::default(); let _a: [Self; 0] = Default::default(); S(0) } }") == []),
        ("allow_nonrec_btreemap_phantom_self_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let _m: BTreeMap<u32, Self> = Default::default(); let _p: PhantomData<Self> = Default::default(); S(0) } }") == []),
        ("catch_rec_box_self_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let _b: Box<Self> = Default::default(); loop {} } }") == ["default"]),
        ("catch_rec_tuple_self_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let _t: (u32, Self) = Default::default(); loop {} } }") == ["default"]),
        ("catch_rec_destructuring_let_returned_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let (x, _) = Default::default(); x } }") == ["default"]),
        ("allow_nonrec_destructuring_path_pat_default", detect_self_recursion("struct S(u32); struct P(u32); impl Default for S { fn default() -> Self { let crate::P(v) = Default::default(); S(v) } }") == []),
        # Wave 34 hardened cases (Astra F4: qualified :: in pattern, tuple/array field projection, block-structured scrutinees)
        ("catch_rec_qualified_tuple_struct_pat_reassigned_returned", detect_self_recursion("struct S; struct P(S); impl Default for S { fn default() -> Self { let crate::P(mut x) = crate::P(S); x = Default::default(); x } }") == ["default"]),
        ("allow_nonrec_tuple_destructure_u32_slot_reassigned", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let (mut a, b): (u32, Self) = (0, S(0)); a = Default::default(); let _ = a; b } }") == []),
        ("catch_rec_tuple_destructure_self_slot_reassigned", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let (a, mut b): (u32, Self) = (0, S(0)); b = Default::default(); let _ = b; S(a) } }") == ["default"]),
        ("allow_nonrec_array_destructure_u32_slot_reassigned", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let [mut a, _]: [u32; 2] = [0, 1]; a = Default::default(); S(a) } }") == []),
        ("catch_rec_array_destructure_self_slot_reassigned", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let [mut a, _]: [Self; 2] = [S(0), S(1)]; a = Default::default(); let _ = a; S(0) } }") == ["default"]),
        ("allow_nonrec_if_let_if_else_scrutinee_shadow", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); if let Some(mut x) = if flag { Some(1u32) } else { None } { x = Default::default(); let _ = x; } x } }") == []),
        ("allow_nonrec_for_if_else_scrutinee_shadow", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x = S(0); for mut x in if flag { [1u32] } else { [2u32] } { x = Default::default(); let _ = x; } x } }") == []),
        ("catch_rec_if_let_if_else_scrutinee_mutates_outer", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let mut x = S(0); if let Some(x) = if flag { x = Default::default(); Some(1u32) } else { None } { let _ = x; } x } }") == ["default"]),
        # Wave 35 hardened cases (Astra63: annotated and unannotated qualified path constructor patterns)
        ("catch_rec_annotated_qualified_pat_self_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let crate::S(v): Self = Default::default(); S(v) } }") == ["default"]),
        ("catch_rec_unannotated_qualified_self_ctor_pat_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let crate::S(v) = Default::default(); S(v) } }") == ["default"]),
        # Wave 36 hardened cases (Astra63: struct patterns and closing-brace prefix boundary)
        ("catch_rec_annotated_qualified_struct_pat_self_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let crate::S { v }: Self = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_unannotated_qualified_struct_pat_self_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let crate::S { v } = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_after_block_struct_pat_self_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { if flag { side(); } let crate::S { v }: Self = Default::default(); S { v } } }") == ["default"]),
        ("allow_nonrec_annotated_qualified_struct_pat_other_default", detect_self_recursion("struct S { v: u32 } struct P { v: u32 } impl Default for S { fn default() -> Self { let crate::P { v }: P = Default::default(); S { v } } }") == []),
        # Wave 37 hardened cases (Astra63: inferred `_` annotations with struct/tuple patterns and returned locals)
        ("catch_rec_wildcard_ann_struct_pat_self_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let crate::S { v }: _ = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_wildcard_ann_simple_let_returned_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let x: _ = Default::default(); x } }") == ["default"]),
        ("catch_rec_tuple_wildcard_ann_self_ctor_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let (crate::S { v }, _): (_, u32) = Default::default(); S { v } } }") == ["default"]),
        ("allow_nonrec_wildcard_ann_other_struct_pat_default", detect_self_recursion("struct S { v: u32 } struct P { v: u32 } impl Default for S { fn default() -> Self { let crate::P { v }: _ = Default::default(); S { v } } }") == []),
        ("allow_nonrec_option_wildcard_ann_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let _x: Option<_> = Default::default(); S(0) } }") == []),
        # Wave 38 hardened cases (Astra63: legal whitespace around `::`, nested turbofish, `@`, unit-struct, destructuring assign)
        ("catch_rec_wildcard_ann_spaced_struct_pat_self_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let crate :: S { v }: _ = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_leading_colons_spaced_struct_pat", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let :: crate :: S { v }: _ = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_turbofish_nested_struct_pat", detect_self_recursion("struct S<T> { v: T } impl<T: Default> Default for S<T> { fn default() -> Self { let crate :: S :: <Option<u32>> { v }: _ = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_at_binding_tuple_spaced_struct_pat", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { let a @ (crate :: S { v }, _): _ = Default::default(); S { v } } }") == ["default"]),
        ("catch_rec_unit_struct_qualified_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let crate :: S: _ = Default::default(); S } }") == ["default"]),
        ("catch_rec_self_unit_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let Self = Default::default(); Self } }") == ["default"]),
        ("catch_rec_spaced_ctor_destructuring_assign", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { crate :: S { v } = Default::default(); loop {} } }") == ["default"]),
        ("allow_nonrec_spaced_other_struct_pat", detect_self_recursion("struct S { v: u32 } struct P { v: u32 } impl Default for S { fn default() -> Self { let crate :: P { v }: _ = Default::default(); S { v } } }") == []),
        # Wave 39 hardened cases (Astra63: bare unit-struct pattern & assign, std/core/:: qualified Default)
        ("catch_rec_bare_unit_struct_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let S = Default::default(); Self } }") == ["default"]),
        ("catch_rec_bare_unit_struct_wildcard_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let S: _ = Default::default(); Self } }") == ["default"]),
        ("catch_rec_bare_unit_struct_destructuring_assign", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { S = Default::default(); Self } }") == ["default"]),
        ("catch_rec_std_qualified_default_unit_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let crate :: S: _ = std::default::Default::default(); S } }") == ["default"]),
        ("catch_rec_leading_colons_core_default_unit_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let S = ::core::default::Default::default(); Self } }") == ["default"]),
        ("allow_nonrec_std_default_struct_field", detect_self_recursion("struct S { x: Vec<u8> } impl Default for S { fn default() -> Self { Self { x: std::default::Default::default() } } }") == []),
        # Wave 40 hardened cases (Astra63: raw-ident unit-struct, paren-wrapped callee, <_ as Trait>, other::Default)
        ("catch_rec_raw_ident_unit_struct_pat", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let r#S = Default::default(); Self } }") == ["default"]),
        ("catch_rec_paren_wrapped_core_default_callee", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let S = (::core::default::Default::default)(); Self } }") == ["default"]),
        ("catch_rec_ufcs_wildcard_core_default_return", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { <_ as ::core::default::Default>::default() } }") == ["default"]),
        ("catch_rec_ufcs_wildcard_core_default_let", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let S = (<_ as ::core::default::Default>::default)(); Self } }") == ["default"]),
        ("allow_nonrec_ufcs_wildcard_u32_let", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { let x: u32 = <_ as ::core::default::Default>::default(); S(x) } }") == []),
        ("allow_nonrec_distinct_other_default_trait", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } struct S; impl Default for S { fn default() -> Self { other::Default::default() } }") == []),
        # Wave 41 hardened cases (Astra63: use-alias trait resolution, struct ..base update, if/while let / match scrutinees, raw-ident transcendentals)
        ("catch_rec_use_other_default_ufcs", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::Default; struct S; impl Default for S { fn default() -> Self { <Self as other::Default>::default() } }") == ["default"]),
        ("allow_nonrec_use_other_default_calls_core_default", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::Default; struct S; impl Default for S { fn default() -> Self { ::core::default::Default::default() } }") == []),
        ("allow_nonrec_impl_other_default_calls_prelude_default", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } struct S; impl other::Default for S { fn default() -> Self { Default::default() } }") == []),
        ("catch_rec_use_other_default_impl_other_calls_unqual", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::Default; struct S; impl other::Default for S { fn default() -> Self { Default::default() } }") == ["default"]),
        ("catch_rec_use_other_default_alias_ufcs", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::Default as MyDef; struct S; impl MyDef for S { fn default() -> Self { <Self as other::Default>::default() } }") == ["default"]),
        ("catch_rec_mod_isolation_outer_use_other_default", detect_self_recursion("use other::Default; mod sub { struct S; impl Default for S { fn default() -> Self { ::core::default::Default::default() } } }") == ["default"]),
        ("allow_nonrec_local_trait_default_calls_core_default", detect_self_recursion("trait Default { fn default() -> Self; } struct S; impl Default for S { fn default() -> Self { ::core::default::Default::default() } }") == []),
        ("allow_nonrec_fn_local_use_other_default", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } struct S; impl Default for S { fn default() -> Self { use other::Default; Default::default() } }") == []),
        ("catch_rec_struct_update_self_default", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { Self { x: 1, ..Default::default() } } }") == ["default"]),
        ("catch_rec_struct_update_discarded_self_default", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { let _ = Self { x: 1, ..Default::default() }; S { x: 0 } } }") == ["default"]),
        ("catch_rec_struct_update_local_var_default", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { let b = Default::default(); Self { x: 1, ..b } } }") == ["default"]),
        ("catch_rec_struct_update_block_wrapped_default", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { Self { x: 1, ..{ Default::default() } } } }") == ["default"]),
        ("allow_nonrec_struct_update_other_struct_default", detect_self_recursion("struct Other { x: u32 } struct S { o: Other } impl Default for S { fn default() -> Self { Self { o: Other { x: 1, ..Default::default() } } } }") == []),
        ("allow_nonrec_struct_field_rangeto_default", detect_self_recursion("struct S { r: std::ops::RangeTo<u32> } impl Default for S { fn default() -> Self { Self { r: ..Default::default() } } }") == []),
        ("catch_rec_if_let_raw_unit_struct_wildcard_ufcs", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { if let r#S = (<_ as ::core::default::Default>::default)() {} Self } }") == ["default"]),
        ("catch_rec_while_let_struct_pat_default", detect_self_recursion("struct S { v: u32 } impl Default for S { fn default() -> Self { while let crate::S { v } = Default::default() {} S { v: 0 } } }") == ["default"]),
        ("catch_rec_if_let_chain_raw_unit_struct_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { if flag && let r#S = Default::default() {} Self } }") == ["default"]),
        ("catch_rec_let_else_raw_unit_struct_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let r#S = Default::default() else { loop {} }; Self } }") == ["default"]),
        ("catch_rec_match_scrutinee_raw_unit_struct_default", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { match (<_ as ::core::default::Default>::default)() { r#S => Self } } }") == ["default"]),
        ("allow_nonrec_if_let_some_option_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { if let Some(x) = Default::default() { return x; } S(0) } }") == []),
        ("allow_nonrec_match_some_option_default", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { match Default::default() { Some(x) => x, None => S(0) } } }") == []),
        ("ban_raw_ident_dot_sqrt", len(_has_trans("fn g(x: f64) -> f64 { x.r#sqrt() }")) == 1),
        ("ban_raw_ident_f64_path_sqrt", len(_has_trans("fn g(x: f64) -> f64 { f64::r#sqrt(x) }")) == 1),
        ("ban_raw_ident_angle_f64_sqrt", len(_has_trans("fn g(x: f64) -> f64 { <f64>::r#sqrt(x) }")) == 1),
        ("ban_raw_ident_core_f64_sqrt", len(_has_trans("fn g(x: f64) -> f64 { ::core::f64::r#sqrt(x) }")) == 1),
        ("ban_raw_ident_r_f64_sqrt", len(_has_trans("fn g(x: f64) -> f64 { r#f64::r#sqrt(x) }")) == 1),
        ("ban_raw_ident_r_core_f64_sqrt", len(_has_trans("fn g(x: f64) -> f64 { ::r#core::r#f64::r#sqrt(x) }")) == 1),
        ("allow_raw_ident_custom_sqrt_helper", len(_has_trans("fn g(x: f64) -> f64 { x.r#sqrt_helper() }")) == 0),
        # Wave 42 hardened cases (Astra63: crate/self empty aliases, globs, return Self {..}, match pass-through, field:f64::r#sqrt)
        ("catch_rec_use_crate_as_root_free_fn", detect_self_recursion("use crate as root; fn f() { root::f(); }") == ["f"]),
        ("catch_rec_use_crate_as_root_mod_fn", detect_self_recursion("use crate as root; mod a { use super::root; pub fn f() { root::a::f(); } }") == ["f"]),
        ("catch_rec_use_self_as_alias_mod_fn", detect_self_recursion("mod a { use self as me; fn f() { me::f(); } }") == ["f"]),
        ("catch_rec_glob_defined_mod_ufcs", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::*; struct S; impl Default for S { fn default() -> Self { <Self as other::Default>::default() } }") == ["default"]),
        ("allow_nonrec_glob_defined_mod_calls_core_default", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::*; struct S; impl Default for S { fn default() -> Self { ::core::default::Default::default() } }") == []),
        ("catch_rec_glob_defined_mod_impl_other_calls_unqual", detect_self_recursion("mod other { pub trait Default { fn default() -> super::S; } } use other::*; struct S; impl other::Default for S { fn default() -> Self { Default::default() } }") == ["default"]),
        ("catch_rec_glob_reverse_order_mod_after_use", detect_self_recursion("use other::*; mod other { pub trait Default { fn default() -> super::S; } } struct S; impl Default for S { fn default() -> Self { <Self as other::Default>::default() } }") == ["default"]),
        ("catch_rec_glob_opaque_ufcs", detect_self_recursion("use other::*; struct S; impl Default for S { fn default() -> Self { <Self as other::Default>::default() } }") == ["default"]),
        ("catch_rec_glob_opaque_impl_other_calls_unqual", detect_self_recursion("use other::*; struct S; impl other::Default for S { fn default() -> Self { Default::default() } }") == ["default"]),
        ("allow_nonrec_glob_opaque_local_trait_shadows", detect_self_recursion("use other::*; trait Default { fn default() -> Self; } struct S; impl Default for S { fn default() -> Self { other::Default::default() } }") == []),
        ("allow_nonrec_glob_opaque_explicit_use_shadows", detect_self_recursion("use other::*; use mine::Default; struct S; impl Default for S { fn default() -> Self { other::Default::default() } }") == []),
        ("catch_rec_return_self_struct_update", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { return Self { x: 1, ..Default::default() }; } }") == ["default"]),
        ("catch_rec_return_leading_colons_crate_struct_update", detect_self_recursion("struct S { x: u32 } impl Default for S { fn default() -> Self { return ::crate::S { x: 1, ..Default::default() }; } }") == ["default"]),
        ("catch_rec_let_match_scrutinee_self_ctor", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let s = Default::default(); match s { S => S } } }") == ["default"]),
        ("catch_rec_match_default_bare_binding_return", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { match Default::default() { x => x } } }") == ["default"]),
        ("catch_rec_let_match_default_bare_binding_chain", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let s = Default::default(); let m = match s { mut x => { let y = x; y } }; m } }") == ["default"]),
        ("allow_nonrec_match_default_literal_ignores_scrutinee", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { match Default::default() { 0 => S, _ => S } } }") == []),
        ("allow_nonrec_match_default_shadowed_arm_binding", detect_self_recursion("struct S(u32); impl Default for S { fn default() -> Self { match Default::default() { x => { let x = S(0); x } } } }") == []),
        ("ban_struct_field_colon_no_ws_f64_raw_sqrt", len(_has_trans("struct R { v: f64 } fn g(x: f64) -> R { R { v:f64::r#sqrt(x) } }")) == 1),
        ("allow_mod_colon_custom_f64_sqrt", len(_has_trans("mod foo { pub mod f64 { pub fn sqrt(x: f64) -> f64 { x } } } fn g(x: f64) -> f64 { foo::f64::sqrt(x) }")) == 0),
        ("catch_rec_value_fn_default_does_not_shadow_trait", detect_self_recursion("fn Default() {} struct S; impl Default for S { fn default() -> Self { ::core::default::Default::default() } }") == ["default"]),
        ("catch_rec_glob_opaque_struct_update_target", detect_self_recursion("use other::*; impl Default for S { fn default() -> Self { other::S { x: 1, ..Default::default() } } }") == ["default"]),
        ("catch_rec_nonreturn_match_explicit_return_arm_binding", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { match Default::default() { x => { return x; } } S } }") == ["default"]),
        ("allow_nonrec_nonreturn_match_u32_tail_arm_binding", detect_self_recursion("struct S; impl Default for S { fn default() -> Self { let _: u32 = match Default::default() { x => x }; S } }") == []),
    ]
    failed = [name for name, ok in cases if not ok]
    return {
        "ok": len(failed) == 0,
        "passed": len(cases) - len(failed),
        "total": len(cases),
        "failed_cases": failed,
    }


def main() -> int:
    with_self_test = False
    pos_args: list[str] = []
    for arg in sys.argv[1:]:
        if arg == "--with-self-test":
            with_self_test = True
        elif arg.startswith("-"):
            raise SystemExit(f"unknown argument: {arg}")
        else:
            pos_args.append(arg)
    out_path = Path(pos_args[0]) if pos_args else ROOT / "artifacts" / "static_audit.json"
    result = run_audit()
    st_summary = None
    ok = result["ok"]
    if with_self_test:
        st = run_self_tests()
        result["self_test"] = st
        st_summary = {"ok": st["ok"], "passed": st["passed"], "total": st["total"]}
        ok = ok and st["ok"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = {"ok": result["ok"], "finding_count": result["finding_count"]}
    if st_summary is not None:
        summary["self_test"] = st_summary
    print(json.dumps(summary))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
