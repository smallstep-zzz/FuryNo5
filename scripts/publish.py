#!/usr/bin/env python3
"""Publish this verified source bundle into the user's EMPTY TPLMachine repo.

Uses existing local Git credentials. Never asks for tokens, changes visibility,
overwrites remote history, pushes to another repository, or force-pushes.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REMOTES = (
    "https://github.com/smallstep-zzz/TPLMachine.git",
    "git@github.com:smallstep-zzz/TPLMachine.git",
)


def run(command, cwd=None):
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()[:1000]}")
    return result.stdout.strip()


def files_to_publish():
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.is_file():
        raise RuntimeError("MANIFEST.sha256 missing; use the original source bundle")
    files = []
    for line in manifest.read_text().splitlines():
        checksum, filename = line.split("  ", 1)
        original = ROOT / filename
        path = original.resolve()
        if not path.is_relative_to(ROOT) or original.is_symlink() or not path.is_file():
            raise RuntimeError(f"unsafe/missing source path: {filename}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"source changed: {filename}; review and publish edited code manually")
        files.append(filename)
    return files + ["MANIFEST.sha256"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", action="store_true", help="use existing GitHub SSH authentication")
    parser.add_argument("--dry-run", action="store_true", help="verify files only; no network or Git writes")
    args = parser.parse_args(argv)
    try:
        files = files_to_publish()
        remote = REMOTES[1 if args.ssh else 0]
        if args.dry_run:
            print(f"Verified {len(files)} files. Destination: {remote}. No upload performed.")
            return 0
        if not shutil.which("git"):
            raise RuntimeError("git is required")
        if run(["git", "ls-remote", "--heads", "--tags", remote]):
            raise RuntimeError("Remote is no longer empty. Refusing to overwrite it; use a review branch/PR instead.")
        try:
            author_name = run(["git", "config", "user.name"])
            author_email = run(["git", "config", "user.email"])
        except RuntimeError as exc:
            raise RuntimeError("Configure your local Git user.name and user.email before publishing.") from exc
        with tempfile.TemporaryDirectory(prefix="tplmachine-publish-") as directory:
            destination = Path(directory)
            for filename in files:
                target = destination / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / filename, target)
            run(["git", "init", "-b", "main"], cwd=destination)
            run(["git", "config", "user.name", author_name], cwd=destination)
            run(["git", "config", "user.email", author_email], cwd=destination)
            run(["git", "add", "--all"], cwd=destination)
            run(["git", "commit", "-m", "Initial TPLMachine: placement validation, offline simulation, calibration and integration contracts"], cwd=destination)
            run(["git", "remote", "add", "origin", remote], cwd=destination)
            # Ordinary push fails safely if a concurrent writer created main.
            run(["git", "push", "-u", "origin", "main"], cwd=destination)
            local = run(["git", "rev-parse", "HEAD"], cwd=destination)
            actual = run(["git", "ls-remote", "origin", "refs/heads/main"], cwd=destination).split()[0]
            if local != actual:
                raise RuntimeError("Push finished, but remote main no longer matches this commit. Inspect GitHub.")
            print(f"Published and verified main: {actual}")
            print("https://github.com/smallstep-zzz/TPLMachine")
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Publish stopped safely: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
