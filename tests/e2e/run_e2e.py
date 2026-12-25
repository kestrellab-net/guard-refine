#!/usr/bin/env python3
"""
Live Clang-18 wasm32 + WABT wasm-interp + Native ELF64 differential E2E verifier.
Compiles each freestanding C guard variant in tests/e2e/guards.c into an independent
WebAssembly module via Clang 18 + lld, runs guard-refine across all mandatory scenarios,
validates every JSON report against schemas/evidence-v1.schema.json, replays EVERY emitted
counterexample witness through BOTH WABT `wasm-interp` and native x86_64 ELF64 binaries
(GCC 14 + Clang 18), and independently cross-checks all proved patches on a deterministic
boundary corpus across WABT, Clang-native, and GCC-native.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import jsonschema


VARIANT_ARITY = {
    "quota_baseline": 3,
    "quota_spec": 3,
    "quota_fixed": 3,
    "quota_over_strict": 3,
    "quota_reject_all": 3,
    "pkt_baseline": 4,
    "pkt_spec": 4,
    "pkt_fixed": 4,
    "pkt_over_strict": 4,
    "cap_mask_baseline": 2,
    "cap_mask_spec": 2,
    "cap_mask_fixed": 2,
    "unsupported_mul": 3,
}


def compile_wasm_variant(
    clang: str, src_c: pathlib.Path, fn_name: str, out_wasm: pathlib.Path, tmp: pathlib.Path
) -> None:
    arity = VARIANT_ARITY[fn_name]
    params = ", ".join(f"uint32_t a{i}" for i in range(arity))
    call_args = ", ".join(f"a{i}" for i in range(arity))
    # Mark all definitions in guards.c as `static inline __attribute__((always_inline))`
    # and expose the exact C symbol `allow` with export_name("allow") so `-Wl,--export=allow`
    # binds cleanly and Clang eliminates all unused helpers without emitting `call`.
    wrapper = tmp / f"wrap_{fn_name}.c"
    wrapper.write_text(
        "#define GR_FN_ATTR static inline __attribute__((always_inline))\n"
        + src_c.read_text(encoding="utf-8")
        + f"\n__attribute__((export_name(\"allow\"))) uint32_t allow({params}) {{\n"
        + f"  return {fn_name}({call_args});\n"
        + "}\n",
        encoding="utf-8",
    )

    cmd = [
        clang,
        "--target=wasm32",
        "-O2",
        "-nostdlib",
        "-fuse-ld=lld",
        "-Wl,--no-entry",
        "-Wl,--export=allow",
        "-Wl,--strip-all",
        str(wrapper),
        "-o",
        str(out_wasm),
    ]
    subprocess.run(cmd, check=True)


def run_wabt_interp(wasm_interp: str, wasm_path: pathlib.Path, args_u32) -> int:
    cmd = [wasm_interp, str(wasm_path), "-r", "allow"]
    for a in args_u32:
        cmd.extend(["-a", f"i32:{a}"])
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    m = re.search(r"=>\s*i32:(\d+)", proc.stdout)
    assert m is not None, f"Unexpected wasm-interp output: {proc.stdout!r} {proc.stderr!r}"
    return int(m.group(1))


def build_native_oracle(cc: str, src_c: pathlib.Path, out_bin: pathlib.Path, tmp: pathlib.Path) -> None:
    driver = tmp / f"native_oracle_{pathlib.Path(cc).name}.c"
    driver.write_text(
        src_c.read_text(encoding="utf-8")
        + """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  if (argc < 4) return 2;
  const char *fn = argv[1];
  uint32_t a = (uint32_t)strtoul(argv[2], NULL, 10);
  uint32_t b = (uint32_t)strtoul(argv[3], NULL, 10);
  uint32_t c = (argc >= 5) ? (uint32_t)strtoul(argv[4], NULL, 10) : 0u;
  uint32_t d = (argc >= 6) ? (uint32_t)strtoul(argv[5], NULL, 10) : 0u;
  uint32_t r = 0u;
  if (strcmp(fn, "quota_baseline") == 0) r = quota_baseline(a, b, c);
  else if (strcmp(fn, "quota_spec") == 0) r = quota_spec(a, b, c);
  else if (strcmp(fn, "quota_fixed") == 0) r = quota_fixed(a, b, c);
  else if (strcmp(fn, "quota_over_strict") == 0) r = quota_over_strict(a, b, c);
  else if (strcmp(fn, "quota_reject_all") == 0) r = quota_reject_all(a, b, c);
  else if (strcmp(fn, "pkt_baseline") == 0) r = pkt_baseline(a, b, c, d);
  else if (strcmp(fn, "pkt_spec") == 0) r = pkt_spec(a, b, c, d);
  else if (strcmp(fn, "pkt_fixed") == 0) r = pkt_fixed(a, b, c, d);
  else if (strcmp(fn, "pkt_over_strict") == 0) r = pkt_over_strict(a, b, c, d);
  else if (strcmp(fn, "cap_mask_baseline") == 0) r = cap_mask_baseline(a, b);
  else if (strcmp(fn, "cap_mask_spec") == 0) r = cap_mask_spec(a, b);
  else if (strcmp(fn, "cap_mask_fixed") == 0) r = cap_mask_fixed(a, b);
  else return 3;
  printf("%u\\n", r);
  return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run([cc, "-std=c11", "-O2", str(driver), "-o", str(out_bin)], check=True)


def run_native_oracle(oracle_bin: pathlib.Path, fn_name: str, args_u32) -> int:
    cmd = [str(oracle_bin), fn_name] + [str(a) for a in args_u32]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return int(proc.stdout.strip())


def assert_concrete_disagreement(obligation: str, outcomes_by_role: dict) -> None:
    if obligation == "candidate_incorrect_acceptance":
        assert outcomes_by_role["after"] == 1 and outcomes_by_role["spec"] == 0
    elif obligation == "candidate_incorrect_rejection":
        assert outcomes_by_role["after"] == 0 and outcomes_by_role["spec"] == 1
    elif obligation == "lost_valid_acceptance":
        assert (
            outcomes_by_role["before"] == 1
            and outcomes_by_role["after"] == 0
            and outcomes_by_role["spec"] == 1
        )
    elif obligation == "only_after_accepts":
        assert outcomes_by_role["before"] == 0 and outcomes_by_role["after"] == 1
    elif obligation == "only_before_accepts":
        assert outcomes_by_role["before"] == 1 and outcomes_by_role["after"] == 0
    else:
        raise AssertionError(f"Unhandled obligation in E2E oracle: {obligation}")


def validate_evidence_semantics(doc: dict) -> None:
    """Cross-field semantic validation complementing the Draft-04 JSON Schema."""
    if not doc["evidence_complete"]:
        return
    dom = int(doc["domain_size"])
    assert dom == (1 << doc["domain_bits"])
    arity = doc["domain_bits"] // 32

    for w in doc["witnesses"]:
        u32s = w["args_u32"]
        i32s = w["args_i32"]
        hexs = w["args_hex"]
        assert len(u32s) == len(i32s) == len(hexs) == arity
        for u, s, h in zip(u32s, i32s, hexs):
            expected_s = u - (1 << 32) if u >= (1 << 31) else u
            assert s == expected_s, f"i32 mismatch for {u}: {s} != {expected_s}"
            assert h == f"0x{u:08x}", f"hex mismatch for {u}: {h}"
        roles = [o["role"] for o in w["outcomes"]]
        assert len(roles) == len(set(roles)), f"Duplicate witness outcome roles: {roles}"

    if doc["mode"] == "inspect" and "inspect" in doc:
        ins = doc["inspect"]
        acc, rej = int(ins["accept_count"]), int(ins["reject_count"])
        trp, nb = int(ins["trap_count"]), int(ins["non_boolean_count"])
        if doc["return_mode"] == "strict-bool":
            assert acc + rej + trp + nb == dom
        else:
            assert acc + rej + trp == dom
    elif doc["mode"] == "diff" and "diff" in doc:
        p = doc["diff"]["partition"]
        total = sum(int(p[k]) for k in ("both_reject", "only_after_accepts", "only_before_accepts", "both_accept"))
        assert total == dom, f"4-cell partition sum {total} != {dom}"
    elif doc["mode"] == "compare" and "compare" in doc:
        p = doc["compare"]["partition"]
        total = sum(int(v) for v in p.values())
        assert total == dom, f"8-cell partition sum {total} != {dom}"
        ob = doc["compare"]["obligations"]
        assert int(ob["candidate_incorrect_acceptances"]) == int(p["b0_p1_s0"]) + int(p["b1_p1_s0"])
        assert int(ob["candidate_incorrect_rejections"]) == int(p["b0_p0_s1"]) + int(p["b1_p0_s1"])
        assert int(ob["lost_valid_acceptances"]) == int(p["b1_p0_s1"])
        assert int(ob["corrected_rejections"]) == int(p["b1_p0_s0"])


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_e2e.py <guard-refine-bin> <clang-18> [gcc-14]", file=sys.stderr)
        return 2

    gr_bin = pathlib.Path(sys.argv[1]).resolve()
    clang_bin = sys.argv[2]
    gcc_bin = sys.argv[3] if len(sys.argv) > 3 else shutil.which("gcc-14") or shutil.which("gcc")
    wasm_interp = shutil.which("wasm-interp")
    assert wasm_interp is not None, "WABT `wasm-interp` must be installed in PATH"

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    src_c = repo_root / "tests" / "e2e" / "guards.c"
    schema = json.loads((repo_root / "schemas" / "evidence-v1.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft4Validator(schema)

    with tempfile.TemporaryDirectory(prefix="guard_refine_e2e_") as td:
        tmp = pathlib.Path(td)

        wasms = {}
        for v in VARIANT_ARITY:
            out_w = tmp / f"{v}.wasm"
            compile_wasm_variant(clang_bin, src_c, v, out_w, tmp)
            wasms[v] = out_w

        oracles = []
        clang_oracle = tmp / "oracle_clang"
        build_native_oracle(clang_bin, src_c, clang_oracle, tmp)
        oracles.append(("clang", clang_oracle))
        if gcc_bin:
            gcc_oracle = tmp / "oracle_gcc"
            build_native_oracle(gcc_bin, src_c, gcc_oracle, tmp)
            oracles.append(("gcc", gcc_oracle))

        def run_gr(args, expected_rc):
            proc = subprocess.run([str(gr_bin)] + args + ["--format", "json"], text=True, capture_output=True)
            assert proc.returncode == expected_rc, (
                f"Expected rc={expected_rc}, got {proc.returncode} for {args}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
            doc = json.loads(proc.stdout)
            validator.validate(doc)
            validate_evidence_semantics(doc)
            return doc

        def verify_witnesses(doc, role_to_fn, expected_obligations):
            witnesses = doc["witnesses"]
            assert len(witnesses) > 0, "Expected at least one concrete witness"
            seen_obligations = {w["obligation"] for w in witnesses}
            assert seen_obligations == set(expected_obligations), (
                f"Obligation set mismatch: got {seen_obligations}, expected {set(expected_obligations)}"
            )
            expected_roles = set(role_to_fn.keys())
            for w in witnesses:
                uargs = w["args_u32"]
                assert len(w["outcomes"]) == len(expected_roles), "Incomplete witness outcomes"
                seen_roles = set()
                by_role = {}
                for o in w["outcomes"]:
                    role = o["role"]
                    seen_roles.add(role)
                    fn = role_to_fn[role]
                    assert o["status"] == "returned"
                    expected_raw = o["raw_return_u32"]
                    wabt_val = run_wabt_interp(wasm_interp, wasms[fn], uargs)
                    assert wabt_val == expected_raw, (
                        f"WABT mismatch on {fn}({uargs}): {wabt_val} != {expected_raw}"
                    )
                    for cname, obin in oracles:
                        nat_val = run_native_oracle(obin, fn, uargs)
                        assert nat_val == expected_raw, (
                            f"Native {cname} mismatch on {fn}({uargs}): {nat_val} != {expected_raw}"
                        )
                    by_role[role] = expected_raw
                assert seen_roles == expected_roles, (
                    f"Outcome role mismatch: got {seen_roles}, expected {expected_roles}"
                )
                assert_concrete_disagreement(w["obligation"], by_role)

        def verify_proved_pair_on_corpus(fixed_fn: str, spec_fn: str, corpus):
            for args_u32 in corpus:
                wf = run_wabt_interp(wasm_interp, wasms[fixed_fn], args_u32)
                ws = run_wabt_interp(wasm_interp, wasms[spec_fn], args_u32)
                assert wf == ws, f"WABT proved-pair mismatch on {fixed_fn} vs {spec_fn} ({args_u32}): {wf} != {ws}"
                for cname, obin in oracles:
                    nf = run_native_oracle(obin, fixed_fn, args_u32)
                    ns = run_native_oracle(obin, spec_fn, args_u32)
                    assert nf == wf and ns == ws, (
                        f"Native {cname} mismatch on {args_u32}: ({nf},{ns}) vs WABT ({wf},{ws})"
                    )

        # Scenario 1: Correct 32-bit quota_fixed vs 64-bit widened quota_spec -> PROVED (exit 0)
        d1 = run_gr([
            "compare", "--before", str(wasms["quota_baseline"]),
            "--after", str(wasms["quota_fixed"]), "--spec", str(wasms["quota_spec"]),
            "--export", "allow",
        ], 0)
        assert d1["verdict"] == "proved"
        assert d1["domain_size"] == "79228162514264337593543950336"
        assert d1["compare"]["obligations"]["candidate_incorrect_acceptances"] == "0"
        assert d1["compare"]["obligations"]["candidate_incorrect_rejections"] == "0"
        assert d1["compare"]["obligations"]["corrected_rejections"] == "26409387504754779196416327680"
        assert d1["compare"]["observed_patch_relation"] == "strict_tightening"
        verify_proved_pair_on_corpus(
            "quota_fixed",
            "quota_spec",
            [
                [0, 0, 0],
                [0, 1, 0],
                [1, 1, 2],
                [1, 2, 2],
                [0xFFFFFFFF, 0, 0xFFFFFFFF],
                [0xFFFFFFFF, 1, 0xFFFFFFFF],
                [0xFFFFFFFF, 1, 0],
                [0x80000000, 0x80000000, 0],
                [0x80000000, 0x7FFFFFFF, 0xFFFFFFFF],
                [0x7FFFFFFF, 0x80000000, 0xFFFFFFFF],
                [0xFFFFFFFE, 2, 1],
                [100, 200, 300],
            ],
        )

        # Scenario 2: Unchanged buggy quota_baseline -> DISPROVED (exit 1) + WABT & Native replay
        d2 = run_gr([
            "compare", "--before", str(wasms["quota_baseline"]),
            "--after", str(wasms["quota_baseline"]), "--spec", str(wasms["quota_spec"]),
            "--export", "allow",
        ], 1)
        assert d2["verdict"] == "disproved"
        assert d2["compare"]["obligations"]["candidate_incorrect_acceptances"] == "26409387504754779196416327680"
        verify_witnesses(
            d2,
            {"before": "quota_baseline", "after": "quota_baseline", "spec": "quota_spec"},
            ["candidate_incorrect_acceptance"],
        )

        # Scenario 3: Over-restrictive quota_over_strict -> DISPROVED (exact 9223372039002259456 lost acceptances!)
        d3 = run_gr([
            "compare", "--before", str(wasms["quota_baseline"]),
            "--after", str(wasms["quota_over_strict"]), "--spec", str(wasms["quota_spec"]),
            "--export", "allow",
        ], 1)
        assert d3["verdict"] == "disproved"
        assert d3["compare"]["obligations"]["candidate_incorrect_rejections"] == "9223372039002259456"
        verify_witnesses(
            d3,
            {"before": "quota_baseline", "after": "quota_over_strict", "spec": "quota_spec"},
            ["candidate_incorrect_rejection", "lost_valid_acceptance"],
        )

        # Scenario 4: Reject-all quota_reject_all -> DISPROVED
        d4 = run_gr([
            "compare", "--before", str(wasms["quota_baseline"]),
            "--after", str(wasms["quota_reject_all"]), "--spec", str(wasms["quota_spec"]),
            "--export", "allow",
        ], 1)
        assert d4["verdict"] == "disproved"
        verify_witnesses(
            d4,
            {"before": "quota_baseline", "after": "quota_reject_all", "spec": "quota_spec"},
            ["candidate_incorrect_rejection", "lost_valid_acceptance"],
        )

        # Scenario 5: 4-argument 2^128 packet/capability guard (`pkt_fixed` vs `pkt_spec`) -> PROVED!
        d5 = run_gr([
            "compare", "--before", str(wasms["pkt_baseline"]),
            "--after", str(wasms["pkt_fixed"]), "--spec", str(wasms["pkt_spec"]),
            "--export", "allow",
        ], 0)
        assert d5["verdict"] == "proved"
        assert d5["domain_bits"] == 128
        assert d5["domain_size"] == "340282366920938463463374607431768211456"
        verify_proved_pair_on_corpus(
            "pkt_fixed",
            "pkt_spec",
            [
                [0, 0, 0, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0x80000001],
                [10, 0, 10, 1],
                [0xFFFFFFFF, 1, 0, 1],
                [0x80000000, 0x80000000, 0xFFFFFFFF, 1],
                [0x80000000, 0x7FFFFFFF, 0xFFFFFFFF, 1],
                [0x80000000, 0x7FFFFFFF, 0xFFFFFFFF, 0x80000001],
                [100, 50, 150, 0x7FFFFFFF],
                [100, 51, 150, 0x7FFFFFFF],
            ],
        )

        # Scenario 6: 4-argument over-restrictive (`pkt_over_strict`) -> exact 9903520316588885208406687744 lost!
        d6 = run_gr([
            "compare", "--before", str(wasms["pkt_baseline"]),
            "--after", str(wasms["pkt_over_strict"]), "--spec", str(wasms["pkt_spec"]),
            "--export", "allow",
        ], 1)
        assert d6["verdict"] == "disproved"
        assert d6["compare"]["obligations"]["candidate_incorrect_rejections"] == "9903520316588885208406687744"
        verify_witnesses(
            d6,
            {"before": "pkt_baseline", "after": "pkt_over_strict", "spec": "pkt_spec"},
            ["candidate_incorrect_rejection", "lost_valid_acceptance"],
        )

        # Scenario 7: Dynamic barrel-shift capability mask (`cap_mask_fixed` vs `cap_mask_spec`) -> PROVED!
        d_cap_ok = run_gr([
            "compare", "--before", str(wasms["cap_mask_baseline"]),
            "--after", str(wasms["cap_mask_fixed"]), "--spec", str(wasms["cap_mask_spec"]),
            "--export", "allow",
        ], 0)
        assert d_cap_ok["verdict"] == "proved"
        assert d_cap_ok["domain_bits"] == 64
        assert d_cap_ok["compare"]["observed_patch_relation"] == "strict_tightening"
        verify_proved_pair_on_corpus(
            "cap_mask_fixed",
            "cap_mask_spec",
            [
                [0, 0],
                [1, 0],
                [1, 32],
                [0x80000000, 31],
                [0x80000000, 63],
                [0xFFFFFFFF, 31],
                [0xFFFFFFFF, 32],
                [0xFFFFFFFF, 0xFFFFFFFF],
                [0xAAAAAAAA, 1],
                [0xAAAAAAAA, 2],
            ],
        )

        # Scenario 8: 2-artifact diff mode (`diff --expect tighten`) -> PROVED (exit 0)
        d7 = run_gr([
            "diff", "--before", str(wasms["pkt_baseline"]), "--after", str(wasms["pkt_fixed"]),
            "--export", "allow", "--expect", "tighten",
        ], 0)
        assert d7["verdict"] == "proved"
        assert d7["diff"]["observed_relation"] == "strict_tightening"

        # Scenario 9: Unsupported instruction (`i32.mul`) -> UNKNOWN (exit 2)
        d8 = run_gr(["inspect", "--module", str(wasms["unsupported_mul"]), "--export", "allow"], 2)
        assert d8["verdict"] == "unknown"

        # Scenario 10: Exhausted node budget -> UNKNOWN (exit 2)
        d9 = run_gr([
            "inspect", "--module", str(wasms["quota_baseline"]), "--export", "allow",
            "--max-nodes", "128",
        ], 2)
        assert d9["verdict"] == "unknown"

        # Scenario 11: Signature arity mismatch (3-arg vs 4-arg) -> INVALID (exit 3)
        d10 = run_gr([
            "diff", "--before", str(wasms["quota_fixed"]), "--after", str(wasms["pkt_fixed"]),
            "--export", "allow", "--expect", "equivalent",
        ], 3)
        assert d10["verdict"] == "invalid"

        # Scenario 12: Byte-identical repeatability on identical Wasm artifacts
        out_a = tmp / "rep_a.json"
        out_b = tmp / "rep_b.json"
        for outp in (out_a, out_b):
            p = subprocess.run([
                str(gr_bin), "compare",
                "--before", str(wasms["quota_baseline"]),
                "--after", str(wasms["quota_over_strict"]),
                "--spec", str(wasms["quota_spec"]),
                "--export", "allow",
                "--out", str(outp),
            ], text=True, capture_output=True)
            assert p.returncode == 1
        assert out_a.read_bytes() == out_b.read_bytes(), "Reports must be byte-identical across runs"

    print("ALL 12 CLANG-18 WASM32 + WABT + NATIVE ELF64 DIFFERENTIAL E2E SCENARIOS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
