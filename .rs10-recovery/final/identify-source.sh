#!/usr/bin/env bash
set -euo pipefail
repo=$1
bundle=$2
temp=$(mktemp -d /tmp/rs10-source-objects.XXXXXX)
export GIT_INDEX_FILE="$temp/index" GIT_OBJECT_DIRECTORY="$temp/objects"
mkdir -p "$GIT_OBJECT_DIRECTORY"
git_dir=$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$git_dir/objects"
git -C "$repo" read-tree "$(cat "$bundle/BASE_REVISION")"
git -C "$repo" apply --cached --check "$bundle/source.patch"
git -C "$repo" apply --cached "$bundle/source.patch"
git -C "$repo" write-tree > "$bundle/SOURCE_TREE"
printf 'Exact source tree %s\n' "$(cat "$bundle/SOURCE_TREE")"
