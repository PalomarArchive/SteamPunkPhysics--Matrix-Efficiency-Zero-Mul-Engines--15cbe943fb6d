"""Automated verification and kernel axiom-audit script for `paper2_arxiv_matrix_breakthrough/lean` (`PaperProofs`).

Checks performed:
  1. Source-level scan across all `.lean` files confirming zero `sorry`, `admit`,
     `native_decide`, or custom `axiom` declarations.
  2. Exact commit-pin audit confirming `lakefile.toml` pins a full 40-hex `mathlib`
     commit revision matching `lake-manifest.json` (`rev` and `inputRev`).
  4. Full `lake build` compilation of `PaperProofs` and all four verification modules.
  5. Kernel-level `#print axioms` audit via `lake env lean --stdin` on every public
     `theorem` across all modules, enforcing `axioms <= {propext, Classical.choice, Quot.sound}`
     (zero `sorryAx`, zero `Lean.ofReduceBool`, zero custom axioms).
  6. Writes `lean_verification_receipt.json` recording exact `lean --version`, `lake --version`,
     `verify_lean.py` SHA-256, file SHA-256 digests,
     line numbers, theorem signatures, and exact kernel axiom dependencies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


LEAN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LEAN_DIR.parent if (LEAN_DIR.parent / "lakefile.toml").exists() else LEAN_DIR
VERIFY_SCRIPT_PATH = Path(__file__).resolve()
RECEIPT_PATH = LEAN_DIR / "lean_verification_receipt.json"

MODULES = [
    ("PaperProofs.CartesianGridBoundary", LEAN_DIR / "PaperProofs" / "CartesianGridBoundary.lean"),
    ("PaperProofs.HyperplaneIncidence", LEAN_DIR / "PaperProofs" / "HyperplaneIncidence.lean"),
    ("PaperProofs.Sub225Complexity", LEAN_DIR / "PaperProofs" / "Sub225Complexity.lean"),
    ("PaperProofs.SharedTernaryHorner", LEAN_DIR / "PaperProofs" / "SharedTernaryHorner.lean"),
]

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_lake_executable() -> str:
    which_lake = shutil.which("lake")
    if which_lake:
        return which_lake
    fallback = Path.home() / ".elan" / "bin" / ("lake.exe" if os.name == "nt" else "lake")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("Could not locate `lake` executable in PATH or ~/.elan/bin")


def query_tool_versions(lake_exe: str) -> tuple[str, str]:
    lake_proc = subprocess.run(
        [lake_exe, "--version"],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    lean_proc = subprocess.run(
        [lake_exe, "env", "lean", "--version"],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    lake_ver = lake_proc.stdout.strip().splitlines()[0].strip()
    lean_ver = lean_proc.stdout.strip().splitlines()[0].strip()
    return lean_ver, lake_ver


def parse_lakefile_mathlib_pin(lakefile_path: Path) -> tuple[str, str]:
    raw = lakefile_path.read_text(encoding="utf-8")
    if tomllib is not None:
        parsed = tomllib.loads(raw)
        for req in parsed.get("require", []):
            if req.get("name") == "mathlib":
                return str(req.get("git", "")), str(req.get("rev", ""))
    m_git = re.search(r'name\s*=\s*"mathlib".*?git\s*=\s*"([^"]+)"', raw, flags=re.DOTALL)
    m_rev = re.search(r'name\s*=\s*"mathlib".*?rev\s*=\s*"([^"]+)"', raw, flags=re.DOTALL)
    if not (m_git and m_rev):
        raise RuntimeError("Could not locate `mathlib` [[require]] block in lakefile.toml")
    return m_git.group(1), m_rev.group(1)


def verify_upstream_ns1_spans(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_rel = manifest["local_target"]
    target_path = LEAN_DIR / target_rel
    if not target_path.exists():
        raise FileNotFoundError(f"Missing NS1 excerpt target file: {target_path}")

    normalized_text = "".join(target_path.read_text(encoding="utf-8").split())
    declarations = manifest.get("declarations", [])
    if len(declarations) != 10:
        raise RuntimeError(f"Expected 10 upstream NS1 spans, found {len(declarations)}")

    verified_decls: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for span in declarations:
        prefix = span["prefix"]
        length = int(span["length"])
        expected_sha = span["sha256_ignoring_whitespace"]
        start = normalized_text.find(prefix)
        if start < 0:
            mismatches.append({
                "name": span["name"],
                "error": "prefix_not_found",
                "prefix": prefix,
            })
            continue
        excerpt = normalized_text[start : start + length]
        observed_sha = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
        matched = observed_sha == expected_sha
        verified_decls.append({
            "name": span["name"],
            "length": length,
            "expected_sha256": expected_sha,
            "observed_sha256": observed_sha,
            "matched": matched,
        })
        if not matched:
            mismatches.append({
                "name": span["name"],
                "error": "sha256_mismatch",
                "expected": expected_sha,
                "observed": observed_sha,
            })

    return {
        "passed": len(mismatches) == 0 and len(verified_decls) == 10,
        "manifest_file": manifest_path.relative_to(LEAN_DIR).as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "upstream_repo": manifest.get("upstream_repo"),
        "upstream_release": manifest.get("release"),
        "upstream_file": manifest.get("file"),
        "local_target": target_rel,
        "matched_spans": sum(1 for d in verified_decls if d["matched"]),
        "total_spans": len(declarations),
        "summary": f"{sum(1 for d in verified_decls if d['matched'])}/{len(declarations)}",
        "declarations": verified_decls,
        "mismatches": mismatches,
    }


def scan_source_integrity(files: list[Path]) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".lean":
            no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            no_comments = re.sub(r"--[^\n]*", "", no_block)
            for bad_kw in ("sorry", "admit", "native_decide"):
                for m in re.finditer(rf"\b{bad_kw}\b", no_comments):
                    violations.append({
                        "file": path.relative_to(PROJECT_ROOT).as_posix(),
                        "line": text[: m.start()].count("\n") + 1,
                        "kind": f"prohibited_keyword_{bad_kw}",
                        "match": bad_kw,
                    })
            for m in re.finditer(r"^\s*axiom\s+", no_comments, flags=re.MULTILINE):
                violations.append({
                    "file": path.relative_to(PROJECT_ROOT).as_posix(),
                    "line": text[: m.start()].count("\n") + 1,
                    "kind": "custom_axiom_declaration",
                    "match": "axiom",
                })

    return {
        "passed": len(violations) == 0,
        "files_scanned": [f.relative_to(PROJECT_ROOT).as_posix() for f in files],
        "violations": violations,
    }


def extract_public_theorems(lean_path: Path) -> list[dict[str, Any]]:
    """Extract every non-private `theorem` with its qualified name, line number, and signature."""
    lines = lean_path.read_text(encoding="utf-8").splitlines()
    scope_stack: list[tuple[str, str]] = []
    theorems: list[dict[str, Any]] = []

    in_block_comment = False
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        line = raw_line

        if in_block_comment:
            if "-/" in line:
                line = line.split("-/", 1)[1]
                in_block_comment = False
            else:
                i += 1
                continue
        while "/-" in line:
            before, after = line.split("/-", 1)
            if "-/" in after:
                line = before + after.split("-/", 1)[1]
            else:
                line = before
                in_block_comment = True
                break

        code_line = line.split("--", 1)[0].strip()
        if not code_line:
            i += 1
            continue

        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.']+)\s*$", code_line)
        if m_ns:
            scope_stack.append(("namespace", m_ns.group(1)))
            i += 1
            continue

        m_sec = re.match(r"^section(?:\s+([A-Za-z0-9_.']+))?\s*$", code_line)
        if m_sec:
            scope_stack.append(("section", m_sec.group(1) or ""))
            i += 1
            continue

        m_end = re.match(r"^end(?:\s+([A-Za-z0-9_.']+))?\s*$", code_line)
        if m_end:
            if scope_stack:
                scope_stack.pop()
            i += 1
            continue

        if re.match(r"^private\s+theorem\b", code_line):
            i += 1
            continue

        m_thm = re.match(r"^(?:@\[[^\]]+\]\s*)*theorem\s+([A-Za-z0-9_.']+)\b(.*)$", code_line)
        if m_thm:
            short_name = m_thm.group(1)
            lineno = i + 1
            sig_lines = [code_line]
            j = i

            def scan_signature_state(text_chunk: str) -> tuple[int, int, int]:
                """Return (proof_assign_idx, bracket_depth, pending_lets).

                Tracks `let ... :=` bindings at bracket depth 0 so `let` value assignments
                inside a theorem's statement type do not prematurely terminate signature
                extraction before the theorem's conclusion and proof `:=`.
                """
                depth = 0
                pending_lets = 0
                n_chars = len(text_chunk)
                idx = 0
                while idx < n_chars:
                    ch = text_chunk[idx]
                    if ch in "([{⟨":
                        depth += 1
                        idx += 1
                        continue
                    if ch in ")]}⟩":
                        depth = max(0, depth - 1)
                        idx += 1
                        continue
                    if depth == 0:
                        if (
                            text_chunk[idx : idx + 3] == "let"
                            and (idx == 0 or not (text_chunk[idx - 1].isalnum() or text_chunk[idx - 1] in "_'"))
                            and (idx + 3 == n_chars or not (text_chunk[idx + 3].isalnum() or text_chunk[idx + 3] in "_'"))
                        ):
                            pending_lets += 1
                            idx += 3
                            continue
                        if idx + 1 < n_chars and text_chunk[idx : idx + 2] == ":=":
                            if pending_lets > 0:
                                pending_lets -= 1
                                idx += 2
                                continue
                            return idx, depth, pending_lets
                    idx += 1
                return -1, depth, pending_lets

            while True:
                assign_pos, cur_depth, cur_lets = scan_signature_state(" ".join(sig_lines))
                if assign_pos >= 0 or j + 1 >= len(lines):
                    break
                raw_nxt = lines[j + 1]
                if in_block_comment:
                    if "-/" in raw_nxt:
                        raw_nxt = raw_nxt.split("-/", 1)[1]
                        in_block_comment = False
                    else:
                        j += 1
                        continue
                while "/-" in raw_nxt:
                    b_pre, b_post = raw_nxt.split("/-", 1)
                    if "-/" in b_post:
                        raw_nxt = b_pre + b_post.split("-/", 1)[1]
                    else:
                        raw_nxt = b_pre
                        in_block_comment = True
                        break
                nxt = raw_nxt.split("--", 1)[0].strip()
                if not nxt:
                    j += 1
                    continue
                # Equation-compiler theorem without top-level `:=`: stop before first `| pat =>` arm
                if cur_depth == 0 and cur_lets == 0 and nxt.startswith("|"):
                    break
                j += 1
                sig_lines.append(nxt)

            full_sig = " ".join(sig_lines)
            assign_pos, _, _ = scan_signature_state(full_sig)
            if assign_pos >= 0:
                full_sig = full_sig[:assign_pos].strip()

            ns_parts = [name for kind, name in scope_stack if kind == "namespace" and name]
            qualified_name = ".".join(ns_parts + [short_name]) if ns_parts else short_name
            theorems.append({
                "name": short_name,
                "qualified_name": qualified_name,
                "file": lean_path.relative_to(LEAN_DIR).as_posix(),
                "line": lineno,
                "signature": full_sig,
            })
            i = j + 1
            continue

        i += 1

    return theorems


def run_axiom_audit(lake_exe: str, theorems: list[dict[str, Any]]) -> dict[str, list[str]]:
    driver_lines = ["module", "", "public import PaperProofs", ""]
    for thm in theorems:
        driver_lines.append(f"#print axioms {thm['qualified_name']}")
    driver_src = "\n".join(driver_lines) + "\n"

    proc = subprocess.run(
        [lake_exe, "env", "lean", "--stdin"],
        cwd=str(PROJECT_ROOT),
        input=driver_src,
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`lake env lean --stdin` axiom audit failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    axioms_by_thm: dict[str, list[str]] = {}
    for m_none in re.finditer(r"'([^']+)'\s+does not depend on any axioms", proc.stdout):
        axioms_by_thm[m_none.group(1)] = []
    for m_dep in re.finditer(
        r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        flags=re.DOTALL,
    ):
        ax_list = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
        axioms_by_thm[m_dep.group(1)] = ax_list

    return axioms_by_thm


def main() -> int:
    lake_exe = find_lake_executable()
    lean_version, lake_version = query_tool_versions(lake_exe)

    tracked_files = [
        VERIFY_SCRIPT_PATH,
        PROJECT_ROOT / "lean-toolchain",
        PROJECT_ROOT / "lakefile.toml",
        PROJECT_ROOT / "lake-manifest.json",
        LEAN_DIR / "PaperProofs.lean",
        *[path for _, path in MODULES],
    ]
    for f in tracked_files:
        if not f.exists():
            raise FileNotFoundError(f"Missing expected file: {f}")

    # 1. Source sorry/native_decide/axiom scan
    source_scan = scan_source_integrity(tracked_files)
    if not source_scan["passed"]:
        print("SOURCE INTEGRITY SCAN FAILED:", json.dumps(source_scan, indent=2), file=sys.stderr)
        return 1

    # 2. Check exact commit pin alignment between lakefile.toml and lake-manifest.json
    lakefile_url, lakefile_rev = parse_lakefile_mathlib_pin(PROJECT_ROOT / "lakefile.toml")
    manifest = json.loads((PROJECT_ROOT / "lake-manifest.json").read_text(encoding="utf-8"))
    mathlib_entry = next((p for p in manifest.get("packages", []) if p.get("name") == "mathlib"), {})
    manifest_url = str(mathlib_entry.get("url", ""))
    manifest_rev = str(mathlib_entry.get("rev", ""))
    manifest_input_rev = str(mathlib_entry.get("inputRev", ""))

    is_full_hex_sha = bool(re.fullmatch(r"[0-9a-f]{40}", lakefile_rev))
    lakefile_rev_matches_manifest = (
        is_full_hex_sha
        and lakefile_rev == manifest_rev
        and lakefile_rev == manifest_input_rev
        and lakefile_url == manifest_url
    )
    if not lakefile_rev_matches_manifest:
        print(
            "LAKEFILE / MANIFEST PIN MISMATCH: "
            f"lakefile=({lakefile_url}, {lakefile_rev}) vs "
            f"manifest=({manifest_url}, rev={manifest_rev}, inputRev={manifest_input_rev})",
            file=sys.stderr,
        )
        return 1

    # 4. Full `lake build`
    build_proc = subprocess.run(
        [lake_exe, "build", "PaperProofs"],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if build_proc.returncode != 0:
        print(f"`lake build` FAILED:\n{build_proc.stdout}\n{build_proc.stderr}", file=sys.stderr)
        return 1
    combined_build_out = (build_proc.stdout + "\n" + build_proc.stderr).lower()
    if "declaration uses 'sorry'" in combined_build_out or "declaration uses `sorry`" in combined_build_out:
        print(f"`lake build` reported `sorry` warning:\n{build_proc.stdout}\n{build_proc.stderr}", file=sys.stderr)
        return 1

    # 5. Extract theorems & run `#print axioms` audit
    all_theorems: list[dict[str, Any]] = []
    file_hashes = {
        (f.relative_to(LEAN_DIR).as_posix() if f.is_relative_to(LEAN_DIR) else f.relative_to(PROJECT_ROOT).as_posix()): sha256_file(f)
        for f in tracked_files
    }
    for _, mod_path in MODULES:
        all_theorems.extend(extract_public_theorems(mod_path))

    axioms_map = run_axiom_audit(lake_exe, all_theorems)

    disallowed_found: list[dict[str, Any]] = []
    for thm in all_theorems:
        qname = thm["qualified_name"]
        if qname not in axioms_map:
            raise RuntimeError(f"Theorem `{qname}` missing from `#print axioms` output!")
        axs = axioms_map[qname]
        thm["axioms"] = axs
        thm["file_sha256"] = file_hashes[thm["file"]]
        bad = [a for a in axs if a not in ALLOWED_AXIOMS]
        if bad:
            disallowed_found.append({"theorem": qname, "disallowed_axioms": bad})

    if disallowed_found:
        print("DISALLOWED AXIOMS FOUND:", json.dumps(disallowed_found, indent=2), file=sys.stderr)
        return 1

    # 6. Write receipt JSON
    toolchain = (PROJECT_ROOT / "lean-toolchain").read_text(encoding="utf-8").strip()
    verify_script_sha256 = sha256_file(VERIFY_SCRIPT_PATH)

    receipt = {
        "format": "paper_release.lean_verification_receipt.v2",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "all_checks_passed": True,
        "toolchain": toolchain,
        "lean_version": lean_version,
        "lake_version": lake_version,
        "verify_lean_py_sha256": verify_script_sha256,
        "lakefile_rev_matches_manifest": lakefile_rev_matches_manifest,
        "mathlib": {
            "upstream_url": manifest_url,
            "pinned_rev": lakefile_rev,
            "manifest_rev": manifest_rev,
            "manifest_input_rev": manifest_input_rev,
            "lakefile_rev_matches_manifest": lakefile_rev_matches_manifest,
        },
        "allowed_core_axioms": sorted(ALLOWED_AXIOMS),
        "zero_sorry": True,
        "zero_native_decide": True,
        "zero_custom_axioms": True,
        "source_integrity_scan": source_scan,
        "lake_build_exit_code": build_proc.returncode,
        "files_sha256": file_hashes,
        "module_count": len(MODULES),
        "theorem_count": len(all_theorems),
        "verified_theorems": all_theorems,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"VERIFIED {len(all_theorems)} theorems across {len(MODULES)} modules "
        f"(0 sorry, 0 native_decide, 0 custom axioms; "
        f"mathlib pinned_rev={lakefile_rev[:10]})."
    )
    print(f"Receipt written to: {RECEIPT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
