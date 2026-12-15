# RS10 recovery checkpoint

The restart removed the /tmp worktrees and build scripts. Both active source patches and the earlier MoE patch were recovered from /home/svininykh-av/DAIRN/reports/RS10-recovery. The primary checkout's tracked patch and untracked archive are in this directory. Both active worktrees were restored against their existing Git metadata. The earlier MoE worktree was restored without further edits. The frozen /tmp archive was restored byte-for-byte with SHA-256 a9cf3207b79724005b6c83dfe85915520d1a11273443618fe73457e45f44473b.

The persistent build and packaging scripts and generated Lenovo runners are in final/. Build order is upstream (/tmp/RustingStrata-RS10-A), then fork (/tmp/RustingStrata-RS10-Fork). Their build directories contain the captured source patches and per-step logs. Run package.sh only after that candidate's build.sh succeeds, and verify the archive from a separate extraction. Keep hardware validation, promotion, upstream submission, and cleanup pending.

The embedding review passed on both candidates. The admitted layout has a tied, full-width embedding and no Hadamard transform. A valid token selects a row of the same GPU allocation used by the output head. The existing quantization-aware dequantizer writes that row into the GPU activation buffer. The dense path is unchanged by this embedding change. No implementation edits were needed after recovery.

Build session output is in final/build-session.log. The upstream locked check passed. After packaging each candidate, run final/verify.sh with the same flavor and worktree used by build.sh. It checks a fresh extraction, both checksum levels, tree reconstruction, live source equality, exact L1 totals, and the presence of the L2–L4 ignored fixture names.

The upstream portable test library built successfully. The upstream release CLI and CLI-test builds, L1 execution, and packaging are next. The fork locked check and portable builds follow upstream packaging. Neither archive has completed fresh-extraction validation at this checkpoint.

The recovered patch identities were derived independently with temporary Git indexes before archive creation:
- Upstream base f06702168a892cf93b38845e776b11f17d899de7, tree e6753350075766f252327a4e555af15d44986ea0, patch SHA-256 987c4a52a97c4464397bcf37da90246e3079d7c53c162025e01dc702708c359b.
- Fork base 13c9035f88255f1f844c83069632b40001d467e3, tree ce76f59cd1412124400546a219422877bbf61c4d, patch SHA-256 cb6e0157a5b7c85be8a07e876a40244ffb2d91e8d99c47af2bcaeec5c7a696b3.

The worktree inventory also found unrelated uncommitted RS07-PTQ work. Its baseline, status, binary patch and untracked files are backed up here and included in the checksum manifest. The RS07-PTQ worktree was read only.

If a restart clears the worktree paths again, use the recorded HEAD and original worktree metadata from worktrees.txt. Recreate the missing directory with git archive of that HEAD, restore its .git pointer to the existing repository worktrees entry, and apply the corresponding binary patch. For the fork recovery inputs, apply RS10-Fork.patch and restore input/pascal_moe_test.rs separately. The final/fork/source.patch captures both changes together once the fork build starts. Leave existing directories intact.

The upstream candidate completed all release builds, passed locked check and all 18 exact L1 cases, and was packaged. Fresh extraction verified every file and reconstructed the expected tree. SHA-256 dbdd81c7e1938c62565117ed234031c9e6b43fcbdd76d15f90829fec9bb49918 identifies final/rs10-upstream-resident-moe.tar.gz. The fork locked check passed in 10.13 seconds. Its portable release builds, L1, packaging and fresh-extraction verification remain. See final/build-session.log for live status.

The fork portable test library built successfully in 4m 34s. The fork release CLI and CLI-test builds, L1, archive creation and fresh-extraction verification remain. The complete and verified upstream archive can be recovered independently of the fork build.

## Final Acer result

Both builds, both locked checks, all 18 upstream and 15 fork exact L1 tests, and both fresh-extraction verifications passed. Upstream and fork logs, source patches, binary manifests and portable archives live in final/. Validate the two outer hashes with sha256sum -c ARCHIVE-SHA256SUMS from that directory. The fork archive SHA-256 is e33c22c72639c62e26ef0ee52ad4a02a06e71f61bdcba2c4603be0842a3f728d. The frozen decode-only archive and commit retained their original identities. No source changes were needed after recovery, and no branch was committed, published, promoted, or removed during this run.

Remaining work is the local Lenovo run in final/LENOVO.md, followed by review of native module loading, numerical parity, sanitizers, VRAM residency, explicit refusals and dense-model regression. Hardware acceptance, main promotion, upstream submission and cleanup are pending.
