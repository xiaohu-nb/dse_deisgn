#!/usr/bin/env bash
# Build a separate native mapper from the DOSA source revision plus the recorded patch.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE_ROOT="${1:-/data6/user21312216/dosa/accelergy-timeloop-infrastructure/src/timeloop}"
SEEDED_ROOT="${2:-${SOURCE_ROOT}-seeded}"
DEPS_ROOT="${RSI_TIMELOOP_DEPS_ROOT:-$HOME/.local/timeloop-deps/usr}"
SCONS_BIN="${SCONS_BIN:-$HOME/.local/bin/scons}"

if [[ ! -d "$SEEDED_ROOT" ]]; then
  git -C "$SOURCE_ROOT" worktree add --detach "$SEEDED_ROOT" HEAD
fi
if git -C "$SEEDED_ROOT" apply --check "$PROJECT_ROOT/patches/timeloop-seeded.patch"; then
  git -C "$SEEDED_ROOT" apply "$PROJECT_ROOT/patches/timeloop-seeded.patch"
else
  git -C "$SEEDED_ROOT" apply --reverse --check "$PROJECT_ROOT/patches/timeloop-seeded.patch"
fi
if [[ ! -e "$SEEDED_ROOT/src/pat" ]]; then
  ln -s ../pat-public/src/pat "$SEEDED_ROOT/src/pat"
fi
export LIBCONFIGPATH="$DEPS_ROOT" YAMLCPPPATH="$DEPS_ROOT"
export LD_LIBRARY_PATH="$DEPS_ROOT/lib/x86_64-linux-gnu:$SEEDED_ROOT/lib:${LD_LIBRARY_PATH:-}"
cd "$SEEDED_ROOT"
"$SCONS_BIN" --accelergy -j2 bin/timeloop-mapper lib/libtimeloop-model.so
python - "$SOURCE_ROOT" "$SEEDED_ROOT" "$PROJECT_ROOT/patches/timeloop-seeded.patch" <<'PY'
import hashlib, json, pathlib, subprocess, sys
source, root, patch = map(pathlib.Path, sys.argv[1:])
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = {"base_revision": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
          "patch_sha256": digest(patch), "mapper_sha256": digest(root / "bin/timeloop-mapper"),
          "model_library_sha256": digest(root / "lib/libtimeloop-model.so"),
          "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
          "seed_contract": "random-seed uint32; per-dimension uint32 offsets; single thread"}
(root / "bin/seed-build.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
PY
