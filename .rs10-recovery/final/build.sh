#!/usr/bin/env bash
set -euo pipefail
flavor=$1
tree=$2
root=$(cd "$(dirname "$0")" && pwd)
out=$root/$flavor
mkdir -p "$out"
cd "$tree"
git rev-parse HEAD > "$out/BASE_REVISION"
git status --porcelain=v1 > "$out/WORKTREE_STATUS"
git diff --binary HEAD > "$out/source.patch"
while IFS= read -r -d '' path; do
    git diff --no-index --binary /dev/null "$path" >> "$out/source.patch" || [[ $? == 1 ]]
done < <(git ls-files --others --exclude-standard -z)
sha256sum "$out/source.patch" > "$out/source-before.sha256"
rustc -Vv > "$out/TOOLCHAIN"
cp "$root/$flavor-runner.sh" "$out/pascal-test.sh"
chmod +x "$out/pascal-test.sh"
bash -n "$out/pascal-test.sh"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/rust/target/RustingStrata}"
git diff --check HEAD > "$out/diff-check.log" 2>&1
printf "Locked check: %s\n" "$flavor"
nice -n 15 cargo check --locked -j 2 --tests > "$out/locked-check.log" 2>&1
export RUSTFLAGS="-C target-cpu=x86-64-v3"
printf "Portable binaries: %s\n" "$flavor"
nice -n 15 cargo test --release --locked -j 2 --lib --no-run --message-format=json > "$out/lib-build.jsonl" 2> "$out/lib-build.log"
python3 -c 'import json,sys; print(next(x["executable"] for x in map(json.loads,sys.stdin) if x.get("executable") and x["profile"]["test"]))' < "$out/lib-build.jsonl" > "$out/lib-path"
cp "$(cat "$out/lib-path")" "$out/lib-tests"
if [[ -n "${RS10_METADATA_FIXTURE:-}" ]]; then
    RS10_MOE_GGUF="$RS10_METADATA_FIXTURE" "$out/lib-tests" gpu_model::pascal::huihui_pascal_metadata_admission --ignored --exact --nocapture > "$out/metadata-admission.log" 2>&1
    grep -q '^test result: ok. 1 passed;' "$out/metadata-admission.log"
else
    printf '%s\n' 'UNAVAILABLE: Huihui metadata fixture absent on Acer; use the full GGUF on Lenovo.' > "$out/metadata-admission.log"
fi
nice -n 15 cargo build --release --locked -j 2 --bin rustingstrata > "$out/cli-build.log" 2>&1
cp "$CARGO_TARGET_DIR/release/rustingstrata" "$out/rustingstrata"
nice -n 15 cargo test --release --locked -j 2 --bin rustingstrata --no-run --message-format=json > "$out/cli-test-build.jsonl" 2> "$out/cli-test-build.log"
python3 -c 'import json,sys; print(next(x["executable"] for x in map(json.loads,sys.stdin) if x.get("executable") and x["profile"]["test"]))' < "$out/cli-test-build.jsonl" > "$out/cli-test-path"
cp "$(cat "$out/cli-test-path")" "$out/cli-tests"
RS10_SOURCE_ROOT="$tree" "$out/pascal-test.sh" L1 --lib-bin "$out/lib-tests" --cli-bin "$out/cli-tests" --out "$out/L1"
readelf --version-info "$out/lib-tests" "$out/cli-tests" "$out/rustingstrata" > "$out/ELF-VERSIONS"
{
  git diff --binary HEAD
  while IFS= read -r -d '' path; do git diff --no-index --binary /dev/null "$path" || [[ $? == 1 ]]; done < <(git ls-files --others --exclude-standard -z)
} | cmp "$out/source.patch"
test "$(git rev-parse HEAD)" = "$(cat "$out/BASE_REVISION")"
