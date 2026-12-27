#!/usr/bin/env python3
"""Validate the release manifests and print the workspace version on success."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLISH = ("afterpose", "afterpose-motion-matching", "afterpose-rapier3d", "afterpose-baryx")
STANDALONE_PUBLISH = ("afterpose-baozi",)
ALL_PUBLISH = PUBLISH + STANDALONE_PUBLISH
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def workspace_versions(text: str) -> tuple[str, str]:
    if sys.version_info >= (3, 11):
        import tomllib

        workspace = tomllib.loads(text)["workspace"]
        return workspace["package"]["version"], workspace["dependencies"]["afterpose"]["version"]

    # Cargo validates the TOML. On Python 3.9 and 3.10 read just the two
    # literal assignments in the repository's inline-table layout.
    def assignment(section: str, key: str) -> str:
        header = re.search(rf"(?m)^\s*\[{re.escape(section)}\]\s*(?:#.*)?$", text)
        if header:
            body = re.split(r"(?m)^\s*\[", text[header.end():], maxsplit=1)[0]
            match = re.search(rf"(?m)^\s*{key}\s*=\s*(.+)$", body)
            if match:
                return match[1].split("#", 1)[0].strip()
        raise ValueError(f"Missing [{section}] {key}")

    version = assignment("workspace.package", "version")
    spec = assignment("workspace.dependencies", "afterpose")
    pin = re.search(r'''(?:\{|,)\s*version\s*=\s*["']([^"']+)["']''', spec)
    if not pin:
        raise ValueError("Expected an inline afterpose version in [workspace.dependencies]")
    return version.strip("\"'"), pin[1]


def validate(text: str, packages: list[dict], tag: str | None) -> str:
    version, pin = workspace_versions(text)
    if not VERSION.fullmatch(version):
        raise ValueError(f"Expected workspace version X.Y.Z, got {version!r}")
    if pin != version:
        raise ValueError(f"Workspace afterpose pin {pin!r} must match {version}")
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Expected tag v{version}, got {tag!r}")

    public = {p["name"]: p for p in packages if p["publish"] != []}
    expected_publish = ALL_PUBLISH if any(name in public for name in STANDALONE_PUBLISH) else PUBLISH
    if set(public) != set(expected_publish):
        raise ValueError(f"Publishable crates {sorted(public)} differ from release plan {expected_publish}")
    for index, name in enumerate(expected_publish):
        package = public[name]
        if package["publish"] is not None and "crates-io" not in package["publish"]:
            raise ValueError(f"{name} must allow publication to crates-io")
        if package["version"] != version:
            raise ValueError(f"{name} version must match {version}")
        for key in ("repository", "homepage", "documentation", "license"):
            if not (package.get(key) or "").strip():
                raise ValueError(f"{name} is missing package.{key}")
        if not (package["metadata"] or {}).get("docs", {}).get("rs"):
            raise ValueError(f"{name} is missing [package.metadata.docs.rs]")
        for dep in package["dependencies"]:
            if dep["name"] not in public:
                continue
            if dep.get("kind") in (None, "normal", "build") and dep["name"] not in expected_publish[:index]:
                raise ValueError(f"Publish order requires {dep['name']} before {name}: {expected_publish}")
            # Cargo normalizes a bare version to a caret requirement.
            if dep["req"] not in (f"^{version}", f"={version}"):
                raise ValueError(f"{name} must depend on {dep['name']} {version}, got {dep['req']}")
    return version


def validate_licenses(root: Path, packages: list[dict]) -> None:
    expected = {name: (root / name).read_bytes() for name in LICENSES}
    by_name = {p["name"]: p for p in packages}
    for name in by_name:
        if name not in ALL_PUBLISH:
            continue
        crate_dir = Path(by_name[name]["manifest_path"]).parent
        for license_name, content in expected.items():
            target = crate_dir / license_name
            if not target.is_file():
                raise ValueError(f"{name} is missing {license_name} at {target}")
            if target.read_bytes() != content:
                raise ValueError(f"{name}/{license_name} differs from repository root {license_name}")


def self_test() -> None:
    text = '''[workspace.package]
version = "1.2.3"
[workspace.dependencies]
afterpose = { path = "crates/afterpose", version = "1.2.3" }
'''
    packages = [dict(name=name, version="1.2.3", publish=None, license="MIT",
                     repository="https://example.org", homepage="https://example.org",
                     documentation=f"https://docs.rs/{name}", metadata={"docs": {"rs": {"all-features": True}}},
                     dependencies=[]) for name in PUBLISH]
    packages.append({"name": "private", "publish": []})
    packages[0]["publish"] = ["crates-io"]
    packages[1]["dependencies"] = [{"name": "afterpose", "req": "^1.2.3"}]
    validate(text, packages, "v1.2.3")
    validate(text, packages, None)

    def reject(manifest=text, tag="v1.2.3", **changes):
        try:
            validate(manifest, [packages[0], {**packages[1], **changes}, *packages[2:]], tag)
        except ValueError:
            return
        raise AssertionError(f"Unexpectedly accepted {manifest!r}, {tag!r}, {changes!r}")

    reject(tag="1.2.3")
    reject(tag="v1.2.4")
    reject(manifest=text.replace("1.2.3", "1.2.4", 1), tag="v1.2.4")
    reject(version="1.2.4")
    reject(dependencies=[{"name": "afterpose", "req": "*"}])
    reverse = {"name": PUBLISH[2], "req": "^1.2.3"}
    reject(dependencies=[reverse])
    reject(dependencies=[dict(reverse, kind="build")])
    reject(dependencies=[dict(reverse, name=PUBLISH[1])])  # Self-cycle.
    packages[2]["dependencies"] = [dict(reverse, name=PUBLISH[1], kind="build")]
    reject(dependencies=[reverse])  # Two-crate cycle.
    packages[1]["dependencies"].append(dict(reverse, kind="dev"))
    validate(text, packages, None)
    reject(publish=[])
    reject(publish=["internal"])
    for key in ("repository", "homepage", "documentation", "license", "metadata"):
        reject(**{key: None})
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for lic in LICENSES:
            (tmp_root / lic).write_bytes(f"{lic}\n".encode())
        mock_pkgs = []
        for name in PUBLISH:
            crate_dir = tmp_root / "crates" / name
            crate_dir.mkdir(parents=True)
            for lic in LICENSES:
                (crate_dir / lic).write_bytes(f"{lic}\n".encode())
            mock_pkgs.append({"name": name, "manifest_path": str(crate_dir / "Cargo.toml")})
        validate_licenses(tmp_root, mock_pkgs)
        (tmp_root / "crates" / PUBLISH[0] / LICENSES[0]).write_bytes(b"drift\n")
        try:
            validate_licenses(tmp_root, mock_pkgs)
            raise AssertionError("Expected license drift failure")
        except ValueError:
            pass
        (tmp_root / "crates" / PUBLISH[0] / LICENSES[0]).unlink()
        try:
            validate_licenses(tmp_root, mock_pkgs)
            raise AssertionError("Expected missing license failure")
        except ValueError:
            pass
    print("Release version self-tests passed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check"], nargs="?", default="check")
    parser.add_argument("--tag", help="Expected release tag (vX.Y.Z)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        # Use Cargo to resolve inherited package fields, aliases and target-specific dependencies.
        metadata = subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=ROOT
        )
        manifest = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
        packages = json.loads(metadata)["packages"]
        for standalone in STANDALONE_PUBLISH:
            sub_meta = subprocess.check_output(
                [
                    "cargo",
                    "metadata",
                    "--locked",
                    "--no-deps",
                    "--format-version",
                    "1",
                    "--manifest-path",
                    str(ROOT / "crates" / standalone / "Cargo.toml"),
                ],
                cwd=ROOT,
            )
            packages.extend(json.loads(sub_meta)["packages"])
        version = validate(manifest, packages, args.tag)
        validate_licenses(ROOT, packages)
        print(version)
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Release check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
