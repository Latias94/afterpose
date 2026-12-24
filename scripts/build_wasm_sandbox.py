#!/usr/bin/env python3
"""Build the browser sandbox with Cargo, wasm-bindgen and optional Binaryen."""

import argparse
import gzip
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TARGET = "wasm32-unknown-unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("dist", "release"), default="dist")
    parser.add_argument("--out", type=Path, default=ROOT / "website/public/sandbox/pkg")
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--skip-opt", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    target = args.target_dir or Path(os.environ.get("CARGO_TARGET_DIR") or (ROOT / "target"))
    target = target.resolve()
    subprocess.run(
        ["cargo", "build", "--locked", "--profile", args.profile, "--target", TARGET,
         "-p", "afterpose-sandbox", "--lib"],
        # wasm-bindgen needs the target_features section before Binaryen strips metadata.
        cwd=ROOT, env=dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_PROFILE_DIST_STRIP="none"),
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
