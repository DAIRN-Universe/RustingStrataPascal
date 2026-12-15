#!/usr/bin/env bash
set -euo pipefail
kind=$1
repo=$2
root=$(cd "$(dirname "$0")" && pwd)
out=$root/$kind
test -x "$out/lib-tests"
test -x "$out/rustingstrata"
test -x "$out/cli-tests"
test -s "$out/L1/results.tsv"
"$root/identify-source.sh" "$repo" "$out"
cp "$root/LENOVO.md" "$out/LENOVO.md"
git -C "$repo" branch --show-current > "$out/BRANCH"
cd "$out"
awk -F '\t' 'NR > 1 && $2 != "PASS" { failed=1 } END { exit (failed || NR < 2) }' L1/results.tsv
items=(lib-tests rustingstrata cli-tests pascal-test.sh BASE_REVISION SOURCE_TREE BRANCH source.patch
       WORKTREE_STATUS TOOLCHAIN ELF-VERSIONS LENOVO.md locked-check.log metadata-admission.log L1/results.tsv)
sha256sum "${items[@]}" > SHA256SUMS
sha256sum -c SHA256SUMS
tar -czf "$root/rs10-$kind-resident-moe.tar.gz" "${items[@]}" SHA256SUMS
tar -tzf "$root/rs10-$kind-resident-moe.tar.gz" > "$root/$kind-archive-entries.txt"
(cd "$root" && sha256sum "rs10-$kind-resident-moe.tar.gz" > "rs10-$kind-resident-moe.tar.gz.sha256")
