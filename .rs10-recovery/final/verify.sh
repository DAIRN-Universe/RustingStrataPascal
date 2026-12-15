#!/usr/bin/env bash
set -euo pipefail
flavor=$1
worktree=$2
root=$(cd "$(dirname "$0")" && pwd)
archive="rs10-$flavor-resident-moe.tar.gz"
out="$root/$flavor"
extracted=$(mktemp -d)
trap 'rm -r -- "$extracted"' EXIT

(cd "$root" && sha256sum -c "$archive.sha256")
tar -xzf "$root/$archive" -C "$extracted"
cd "$extracted"
sha256sum -c SHA256SUMS
diff -u <(sort "$root/$flavor-archive-entries.txt") <(find . -type f -printf '%P\n' | sort)
diff -u <(sed 's/^[[:xdigit:]]\{64\}  //' SHA256SUMS | sort) <(find . -type f ! -name SHA256SUMS -printf '%P\n' | sort)
for item in lib-tests cli-tests rustingstrata BASE_REVISION SOURCE_TREE source.patch; do
    cmp "$item" "$out/$item"
done

expected_base=$(cat BASE_REVISION)
expected_tree=$(cat SOURCE_TREE)
test "$expected_base" = "$(git -C "$worktree" rev-parse HEAD)"
"$root/identify-source.sh" "$worktree" "$extracted"
test "$expected_tree" = "$(cat SOURCE_TREE)"
{
    cd "$worktree"
    git diff --binary HEAD
    while IFS= read -r -d '' path; do
        git diff --no-index --binary /dev/null "$path" || [[ $? == 1 ]]
    done < <(git ls-files --others --exclude-standard -z)
} | cmp "$extracted/source.patch"

archive_l1_count=$(awk 'END { print NR - 1 }' L1/results.tsv)
requested_l1_count=$(./pascal-test.sh L1 --list | awk 'END { print NR - 1 }')
test "$archive_l1_count" -eq "$requested_l1_count"
awk -F '\t' 'NR > 1 && ($2 != "PASS" || $3 != 0) { bad=1 } END { exit(bad || NR < 2) }' L1/results.tsv

./rustingstrata --version
./lib-tests --ignored --list > "$out/lenovo-ignored-tests.txt"
for stage in L2 L3 L4; do
    ./pascal-test.sh "$stage" --list > "$out/$stage-plan.tsv"
    while IFS= read -r test_name; do
        grep -Fxq "$test_name: test" "$out/lenovo-ignored-tests.txt" || {
            printf 'Missing ignored %s entry: %s\n' "$stage" "$test_name" >&2
            exit 1
        }
    done < <(awk -F '\t' 'NR > 1 { print $4 }' "$out/$stage-plan.tsv" | sort -u)
done
printf 'PASS: fresh extraction, checksums, exact source tree, %s L1 passes, and all L2–L4 hardware test entry points\n' "$archive_l1_count"
