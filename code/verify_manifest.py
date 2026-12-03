"""Check all files in a committed snapshot against its integrity manifest."""
import hashlib
import subprocess
import sys

ref = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
def git(*args):
    return subprocess.check_output(["git", *args])
raw = git("show", f"{ref}:SHA256SUMS.txt").decode("utf-8")
expected = {}
for line in raw.splitlines():
    digest, name = line.split("  ", 1)
    if name in expected:
        raise SystemExit(f"Duplicate manifest path: {name}")
    expected[name] = digest
actual = {}
for item in git("ls-tree", "-r", "-z", ref).split(b"\0"):
    if not item:
        continue
    meta, rawname = item.split(b"\t", 1)
    mode, kind, oid = meta.decode("ascii").split()
    name = rawname.decode("utf-8")
    if name == "SHA256SUMS.txt":
        continue
    if kind != "blob":
        raise SystemExit(f"Unexpected object type: {name}: {kind}")
    actual[name] = oid
missing = set(expected) - set(actual)
extra = set(actual) - set(expected)
bad = [name for name in expected.keys() & actual.keys()
       if hashlib.sha256(git("cat-file", "blob", actual[name])).hexdigest() != expected[name]]
for label, values in [("MISSING", sorted(missing)), ("EXTRA", sorted(extra)), ("HASH MISMATCH", sorted(bad))]:
    for name in values:
        print(label, name)
if missing or extra or bad:
    raise SystemExit(1)
print(f"OK: {len(expected)} file hashes verified; {ref} = {git('rev-parse', ref).decode().strip()}")
