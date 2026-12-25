"""Binary hygiene, full reg-31 disassembly audit, fail-closed manifest & zero-leak tests for mef-silicon."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "mef_arm64"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
BENCH_JSON_PATH = ROOT / "data" / "benchmark_results.json"
README_PATH = ROOT / "README.md"
MAX_BINARY_BYTES = 65_536

PRIVATE_PATH_RE = re.compile(
    r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|dotfiles/bin|\bdulalm[45]\b|\bmacmini\b|\bmm4\b|\bms5\b"
)
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:gmail\.com|utk\.edu|yahoo\.com|outlook\.com|icloud\.com)"
)
SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)
TEXT_EXTS = {".py", ".c", ".h", ".sh", ".md", ".json", ".csv", ".toml", ".txt", ".yml", ".yaml"}
SKIP_DIRS = {".git", "dist", "build", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
REQUIRED_NEON_OPCODES = ("fmla.2d", "fmls.2d", "fadd.2d", "fsub.2d", "fmul.2d", "fdiv.2d", "faddp.2d", "dup.2d", "movi.2d", "ucvtf.2d")

# Exhaustive allowlist of legal ARM64 instruction patterns referencing SP (register 31)
ALLOWED_SP_INSN_RE = re.compile(
    r"^(?:add|sub)\tsp,\s*sp,\s*#0x[0-9a-f]+$"
    r"|^add\tx\d+,\s*sp,\s*#0x[0-9a-f]+$"
    r"|^(?:stp|ldp|ldr|str|ldur|stur)\t[^\n]*\[sp(?:,\s*(?:#-?0x[0-9a-f]+|x\d+,\s*lsl\s*#3))?\](?:!|,\s*#0x[0-9a-f]+)?$"
)


def test_binary_exists_and_under_64kib() -> None:
    assert BIN_PATH.is_file(), f"Missing binary: {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 < size <= MAX_BINARY_BYTES, f"Binary size {size} B outside (4096, {MAX_BINARY_BYTES}]"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    assert proc.returncode == 0, f"nm -u failed: {proc.stderr}"
    assert proc.stdout.strip() == "", f"Undefined libc/libm symbols found:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], check=False, capture_output=True, text=True, timeout=5)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"codesign -vvv failed:\n{combined}"
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


def test_full_disassembly_neon_x18_and_exhaustive_reg31_audit() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_PATH)], text=True, timeout=10)
    for op in REQUIRED_NEON_OPCODES:
        assert op in dis, f"Required 128-bit NEON opcode missing: {op}"

    neon_count = sum(1 for ln in dis.splitlines() if re.search(r"\.(2d|16b)\b", ln))
    assert neon_count >= 100, f"Expected >= 100 NEON .2d/.16b opcodes, got {neon_count}"

    svc_count = sum(1 for ln in dis.splitlines() if re.search(r"\bsvc\s+#0x80\b", ln))
    assert svc_count >= 6, f"Expected >= 6 direct XNU svc #0x80 syscalls, got {svc_count}"
    assert "CNTVCT_EL0" in dis and "CNTFRQ_EL0" in dis, "Missing ARM64 architectural counter reads"

    # ZERO x18 platform register usage (reserved on Darwin arm64 ABI)
    bad_x18 = re.findall(r"^[0-9a-f]+\t[0-9a-f]+\t.*\b[wx]18\b.*$", dis, flags=re.MULTILINE)
    assert not bad_x18, f"Forbidden Darwin x18 register usage:\n{bad_x18[:5]}"

    # Exhaustive instruction-by-instruction reg-31 audit (SP, XZR, WZR) + undecoded word check
    bad_reg31: list[str] = []
    undecoded: list[str] = []
    for ln in dis.splitlines():
        m = re.match(r"^[0-9a-f]+\t[0-9a-f]+\t(.*)$", ln)
        if not m:
            continue
        insn = m.group(1).strip()
        if insn.startswith(".long") or "udf" in insn:
            undecoded.append(ln)
            continue
        if re.search(r"\b[wx]zr\b", insn):
            bad_reg31.append(f"unexpected xzr/wzr: {ln}")
        elif re.search(r"\bsp\b", insn) and not ALLOWED_SP_INSN_RE.match(insn):
            bad_reg31.append(f"non-stack sp usage: {ln}")

    assert not undecoded, f"Undecoded instruction words found:\n{undecoded[:5]}"
    assert not bad_reg31, "Exhaustive reg-31 (SP/XZR/WZR) audit failed:\n" + "\n".join(bad_reg31[:10])

    nan_unsafe = re.findall(r"\bf(max|min)nm\b", dis)
    assert not nan_unsafe, f"Forbidden NaN-suppressing fmaxnm/fminnm opcodes: {nan_unsafe}"

    bin_strings = subprocess.check_output(["strings", str(BIN_PATH)], text=True)
    assert not PRIVATE_PATH_RE.search(bin_strings), "Private path/host leaked in dist/mef_arm64 strings"
    assert not PERSONAL_EMAIL_RE.search(bin_strings), "Personal email leaked in dist/mef_arm64 strings"
    assert not SECRET_RE.search(bin_strings), "Secret pattern leaked in dist/mef_arm64 strings"


def test_pinned_manifest_sha256_and_fail_closed_negative_cases() -> None:
    proc = subprocess.run(
        ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"fetch_data.py --verify failed:\n{proc.stdout}\n{proc.stderr}"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert set(manifest["outputs"].keys()) == {"campd_hourly_csv", "eia930_hourly_csv", "campd_binary", "eia930_binary"}
    for key, info in manifest["outputs"].items():
        p = ROOT / info["path"]
        assert p.is_file(), f"Missing output {key}: {p}"
        raw = p.read_bytes()
        assert len(raw) == info["bytes"], f"Byte size mismatch for {key}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA-256 mismatch for {key}"
        if p.suffix == ".csv":
            assert b"\r" not in raw, f"CRLF detected in {info['path']}"

    # Fail-closed negative tests: incomplete outputs or stubbed primary_sources MUST fail with rc != 0
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)

        # Case 1: drop 3 outputs, keep only 1
        m_partial = json.loads(json.dumps(manifest))
        m_partial["outputs"] = {"campd_binary": m_partial["outputs"]["campd_binary"]}
        p1 = tdp / "partial.json"
        p1.write_text(json.dumps(m_partial), encoding="utf-8")
        r1 = subprocess.run(
            ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--manifest", str(p1)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r1.returncode != 0, "Manifest verification failed open on incomplete outputs!"

        # Case 2: replace primary_sources blocks with stub scalar `1`
        m_stub = json.loads(json.dumps(manifest))
        m_stub["primary_sources"]["epa_campd_2025"] = 1
        m_stub["primary_sources"]["eia930_2025"] = 1
        p2 = tdp / "stub.json"
        p2.write_text(json.dumps(m_stub), encoding="utf-8")
        r2 = subprocess.run(
            ["python3", str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--manifest", str(p2)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert r2.returncode != 0, "Manifest verification failed open on stubbed primary_sources!"


def test_readme_matches_benchmark_json_and_manifest() -> None:
    """Verify key published README metrics match benchmark_results.json and manifest.json."""
    bench = json.loads(BENCH_JSON_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")

    # Binary size & NEON opcode count
    assert f"{bench['binary']['total_bytes']:,}" in readme, "README missing exact binary byte size"
    assert f"**{bench['binary']['neon_simd_opcodes']}**" in readme, "README missing exact NEON opcode count"

    # Key empirical pooled CO2 MEFs (1 decimal) and benchmark medians (2 decimals)
    campd = bench["empirical_campd_2025"]["data"]
    for st in ("NY", "CA", "TX", "WV"):
        val = campd[st]["CO2"]["beta_fd_pool"]
        assert f"{val:,.1f}" in readme, f"README missing CAMPD {st} CO2 FD MEF {val:,.1f}"

    eia = bench["empirical_eia930_2025"]["data"]
    for ba in ("NYIS", "CISO", "ERCO"):
        val = eia[ba]["CO2"]["beta_fd_pool"]
        assert f"{val:,.1f}" in readme, f"README missing EIA-930 {ba} CO2 FD MEF {val:,.1f}"

    for wk in ("campd_2025_b0", "campd_2025_b1000", "eia930_2025_b0", "eia930_2025_b1000", "campd_2025_b2000"):
        med = bench["benchmarks"][wk]["timings"]["arm64"]["median_ms"]
        assert f"{med:.2f} ms" in readme, f"README missing ARM64 median {med:.2f} ms for {wk}"


def test_zero_workflows_lf_consistency_and_zero_leaks() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    if wf_dir.exists():
        assert not [p for p in wf_dir.iterdir() if p.is_file()], "Billable .github/workflows forbidden"

    gitattr = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.csv text eol=lf" in gitattr and "*.py text eol=lf" in gitattr and "*.sh text eol=lf" in gitattr

    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTS:
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        if b"\r\n" in raw:
            offenders.append(f"CRLF in {rel}")
        txt = raw.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if rel.as_posix() == "tests/test_binary_hygiene.py" and (
                "PRIVATE_PATH_RE" in line or "PERSONAL_EMAIL_RE" in line or "SECRET_RE" in line or "/Users/" in line
            ):
                continue
            if PRIVATE_PATH_RE.search(line) or PERSONAL_EMAIL_RE.search(line) or SECRET_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()[:80]}")
    assert not offenders, "Hygiene/privacy violations:\n" + "\n".join(offenders)
