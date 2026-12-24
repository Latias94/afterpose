#!/usr/bin/env python3
"""Check core glam features and scan production Rust tokens for unsafe code,
random-hash containers, restricted rotation constructors, mul_add, recip and approximate reciprocal square roots.

This lexical check does not infer operand types or inspect overloaded operators.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORE_CRATES = [ROOT / "crates" / name for name in ("afterpose", "afterpose-motion-matching")]
BANNED_FEATURES = {"scalar-math", "core-simd", "libm"}
with (ROOT / "clippy.toml").open("rb") as config:
    CORE_METHODS = tomllib.load(config)["third-party"]["afterpose"]["core-disallowed-methods"]
FORBIDDEN_SRC = [
    (re.compile(r"\b(?:HashMap|HashSet)\b"), "Random-hash containers forbidden in core crates"),
    (re.compile(r"\bunsafe\b"), "Core crates forbid unsafe code"),
    (re.compile(r"(?:\.|::)\s*(?:r#)?mul_add\b"), "FMA mul_add diverges across ISAs"),
    (re.compile(r"(?:\.|::)\s*(?:r#)?recip\b"), "Use explicit division for cross-ISA consistency"),
    (re.compile(r"\b(?:RSqrt|rsqrt)\w*"), "Approximate rsqrt diverges across ISAs"),
    *[(re.compile(r"::\s*(?:r#)?" + re.escape(method.split("::")[-1]) + r"\b"),
       f"Use math::quat_from_axis_angle in place of {method}") for method in CORE_METHODS],
]


def forbidden_features(manifest: dict, workspace_deps: dict | None = None) -> set[str]:
    if workspace_deps is None:
        workspace_deps = manifest.get("workspace", {}).get("dependencies", {})
    aliases = {"glam"}
    found = set()
    for section in [manifest, manifest.get("workspace", {}), *manifest.get("target", {}).values()]:
        for key in ("dependencies", "dev-dependencies", "build-dependencies"):
            for name, spec in section.get(key, {}).items():
                if not isinstance(spec, dict):
                    continue
                source = workspace_deps.get(name, {}) if spec.get("workspace") else spec
                package = source.get("package", name) if isinstance(source, dict) else name
                if package == "glam":
                    aliases.add(name)
                    found.update(spec.get("features", []))
    for values in manifest.get("features", {}).values():
        for value in values:
            name, _, feature = value.partition("/")
            if name.removesuffix("?") in aliases:
                found.add(feature)
    return found & BANNED_FEATURES


# Mask comments and literals before counting delimiters. Keep line numbers intact.
TOKEN = re.compile(r'''//[^\n]*|/\*|\b[bc]?r(?P<hash>\#*)".*?"(?P=hash)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])' ''', re.S | re.X)
COMMENT = re.compile(r"/\*|\*/")
TEST = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
DELIMITER = re.compile(r"[()\[\]{};]")


def production_code(text: str) -> str:
    def blank(start: int, end: int) -> None:
        chars[start:end] = re.sub(r"[^\n]", " ", text[start:end])

    chars = list(text)
    pos = 0
    while token := TOKEN.search(text, pos):
        pos = token.end()
        if token[0] == "/*":
            depth = 1
            for mark in COMMENT.finditer(text, pos):
                depth += 1 if mark[0] == "/*" else -1
                pos = mark.end()
                if not depth:
                    break
        blank(token.start(), pos)

    code = "".join(chars)
    pos = 0
    while attr := TEST.search(code, pos):
        depth = 0
        pos = attr.end()
        for mark in DELIMITER.finditer(code, pos):
            ch = mark[0]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            if depth == 0 and ch in "};":
                pos = mark.end()
                blank(attr.start(), pos)
                break
    return "".join(chars)


def self_test() -> None:
    workspace_deps = {"vectors": {"package": "glam", "version": "0.34"}}
    for feature in BANNED_FEATURES:
        for source in (
            f'[dependencies]\nglam = {{ features = ["{feature}"] }}',
            f'[target.abc.dependencies.glam]\nfeatures = ["{feature}"]',
            f'[features]\nfoo = ["glam/{feature}"]',
            f'[dependencies]\ng = {{ package = "glam", features = ["{feature}"] }}',
        ):
            assert forbidden_features(tomllib.loads(source)) == {feature}
        for source in (
            f'[dependencies.vectors]\nworkspace = true\nfeatures = ["{feature}"]',
            f'[target.abc.dependencies]\nvectors.workspace = true\n[features]\nfoo = ["vectors?/{feature}"]',
        ):
            assert forbidden_features(tomllib.loads(source), workspace_deps) == {feature}
    assert not forbidden_features(tomllib.loads('[dependencies.vectors]\nfeatures = ["libm"]'), workspace_deps)
    assert not forbidden_features(tomllib.loads('[features]\nlibm = ["glam/nostd-libm", "other/libm"]'))
    prefix = '''// unsafe { }
    /* HashSet /* nested */ */
    #[cfg(test)] use std::{collections::HashSet};
    #[cfg(test)] mod tests { fn t() { unsafe { f32::recip(x); } let text = "}"; } }
    #[cfg(test)] fn test() { let blob = r#"{"#; }
    fn ok() { let msg = "HashMap"; }
    let _ = br#"HashSet " // unsafe"#;
    let _ = cr##"HashMap "# // f32::mul_add"##;
    x.r#mul_add_extra(); Quat::r#from_rotation_xyz(); f32::mul_add2();
    '''
    assert not any(p.search(production_code(prefix)) for p, _ in FORBIDDEN_SRC)
    for examples, (pattern, _) in zip([
        ["HashMap", "HashSet"], ["unsafe {", "unsafe fn", "unsafe impl", "unsafe trait"],
        ["a.mul_add(", "f32::mul_add(", "(f32::mul_add)", "let f = f32::mul_add;",
         "x.r#mul_add(y, z)", "f32::r#mul_add", 'br#"a " // b"#; x.mul_add(y, z);',
         'cr##"a "# // b"##; let f = f32::mul_add;'],
        ["x.recip(", "f32::recip(", "::recip(", "x.\nrecip (", "(f32::recip)",
         "let f = f32::recip;", "f64::r#recip", "x.r#recip()"],
        ["rsqrt(", "RSqrt("],
        *[[f"Quat::from_rotation_{axis}(", f"Quat::r#from_rotation_{axis}"] for axis in "xyz"],
    ], FORBIDDEN_SRC, strict=True):
        for example in examples:
            assert pattern.search(production_code(prefix + example)), example
    print("Determinism hygiene self-tests passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
        return 0
    errors = []
    workspace_deps = {}
    for directory in [ROOT, *CORE_CRATES]:
        path = directory / "Cargo.toml"
        with path.open("rb") as handle:
            manifest = tomllib.load(handle)
        if directory == ROOT:
            workspace_deps = manifest["workspace"].get("dependencies", {})
        for feature in sorted(forbidden_features(manifest, workspace_deps)):
            errors.append(f"{path.relative_to(ROOT)}: Must never force glam/{feature}")
    for directory in CORE_CRATES:
        for rs in sorted((directory / "src").rglob("*.rs")):
            text = rs.read_text(encoding="utf-8")
            code = production_code(text)
            for pattern, message in FORBIDDEN_SRC:
                for match in pattern.finditer(code):
                    line = code.count("\n", 0, match.start()) + 1
                    errors.append(f"{rs.relative_to(ROOT)}:{line}: {message}: {text.splitlines()[line-1].strip()}")
    if errors:
        print("DETERMINISM HYGIENE GATE FAILED:", *errors, sep="\n  - ", file=sys.stderr)
        return 1
    print("Determinism hygiene gate passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
