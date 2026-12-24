#!/usr/bin/env python3
"""Build the browser sandbox with Cargo, wasm-bindgen and optional Binaryen."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TARGET = "wasm32-unknown-unknown"


def cargo_target(env: dict[str, str]) -> Path:
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT, env=env,
    )
    return Path(json.loads(metadata)["target_directory"])


def self_test() -> None:
    # Metadata resolves these paths without building or creating the directories.
    env = dict(os.environ, CARGO_BUILD_TARGET_DIR="configured")
    env.pop("CARGO_TARGET_DIR", None)
    assert cargo_target(env) == ROOT / "configured"
    env["CARGO_TARGET_DIR"] = "override"
    assert cargo_target(env) == ROOT / "override"
    print("Cargo target directory self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("dist", "release"), default="dist")
    parser.add_argument("--out", type=Path, default=ROOT / "website/public/sandbox/pkg")
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--skip-opt", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    out = args.out.resolve()
    # wasm-bindgen needs the target_features section before Binaryen strips metadata.
    env = dict(os.environ, CARGO_PROFILE_DIST_STRIP="none")
    if args.target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(args.target_dir.resolve())
    target = cargo_target(env)
    subprocess.run(
        ["cargo", "build", "--locked", "--profile", args.profile, "--target", TARGET,
         "-p", "afterpose-sandbox", "--lib"],
        cwd=ROOT, env=env,
        check=True,
    )
    wasm = target / TARGET / args.profile / "afterpose_sandbox.wasm"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["wasm-bindgen", "--target", "web", "--no-typescript", "--out-dir", out, wasm],
        check=True,
    )
    module = out / "afterpose_sandbox_bg.wasm"
    if not args.skip_opt:
        optimizer = shutil.which("wasm-opt")
        if optimizer:
            subprocess.run(
                [optimizer, "-Os" if args.profile == "dist" else "-O3", "--strip-debug",
                 "--enable-bulk-memory", "--enable-nontrapping-float-to-int", "--enable-sign-ext",
                 "--enable-reference-types", "--enable-multivalue", "-o", module, module], check=True,
            )
        else:
            print("wasm-opt unavailable, skipping optimization.")
    data = module.read_bytes()
    print(f"{module.name}  {len(data):,} bytes raw  {len(gzip.compress(data)):,} bytes gzip")


if __name__ == "__main__":
    main()
