# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file android_bundle.py
# @brief Command line for the phone (Android) bundle of a generated model.
# @author prachi-t17 <prachi.t@samsung.com>

"""
The phone (Android arm64-v8a) bundle of a generated model, for the phone's
CPU or a Snapdragon NPU (knowledge/android_host.py):

  python -m agents.android_bundle setup
                   # the Android build in Docker (NDK r26d; first time only)
  python -m agents.android_bundle <review.json> [bundle]
                   # the runners, their libraries, the configs, the scripts and
                   # README.md with the adb commands, in
                   # generated/<slug>/deploy/android-arm64-v8a/
  python -m agents.android_bundle <review.json> import <folder>
                   # a training run pulled from the phone (out/<time>/) into
                   # generated/<slug>/train/runs/<time>-phone/, for Run with an
                   # adapter

Run from tools/agentic-ai-workbench/extension/engine. Plain text by default;
--json prints the pipeline's JSON events (the extension's form).
"""
import argparse
import json
import sys
from pathlib import Path

from knowledge import android_host as ah
from knowledge import codegen as cg
from knowledge import run_model as rm
from knowledge import train_model as tm
from knowledge import verify

from .events import bus

ERRORS = (ah.AndroidError, cg.CodegenError, rm.RunError, tm.TrainError, verify.VerifyError,
          OSError, ValueError)


def main(argv=None) -> int:
    """Parse the command line and run the action; 0 when it worked."""
    parser = argparse.ArgumentParser(prog="python -m agents.android_bundle",
                                     description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("review", help="generated/<slug>/review.json, or 'setup'")
    parser.add_argument("action", nargs="?", default="bundle", choices=("bundle", "import"))
    parser.add_argument("folder", nargs="?", default="", help="import: the folder pulled from"
                        " the phone")
    parser.add_argument("--nntrainer-root", default="", help="the nntrainer checkout (default:"
                        " the one the workbench is in)")
    parser.add_argument("--json", action="store_true", help="JSON events instead of text")
    args = parser.parse_args(argv)
    log = bus.log if args.json else (lambda line: print(line, flush=True))
    root = Path(args.nntrainer_root) if args.nntrainer_root else None
    try:
        if args.review == "setup":
            result = ah.setup(verify.resolve_root(root), log)
        elif args.action == "import":
            if not args.folder:
                parser.error("import needs the folder pulled from the phone")
            result = ah.import_phone_run(Path(args.review), Path(args.folder), log)
        else:
            result = ah.bundle(Path(args.review), root, log)
    except ERRORS as exc:
        if args.json:
            bus.error("android_bundle", str(exc))
        else:
            print("error: " + str(exc), file=sys.stderr)
        return 1
    if args.json:
        bus.emit({"event": "android_bundle", **result})
    elif not result.get("ok"):
        print("error: " + str(result.get("log") or result.get("missing") or result.get("status")),
              file=sys.stderr)
    elif args.review != "setup" and args.action == "bundle":
        print(f"\nNext: follow {result['readme']}")
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "log"}, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
