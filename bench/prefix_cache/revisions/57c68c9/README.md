# MLX-LM prefix cache measurements for 57c68c9

**[Two-Mac serving follow-up](serving/)** · Repeating a short prompt after a longer transcript can change the first greedy token on this revision. The follow-up includes a [four-request reproduction](serving/REPRODUCE.md#check-repeated-requests-after-a-longer-transcript), an M1 Max replication of these 186 pairs and 6,720 timed requests. The original ZIP and measurements below are unchanged.

[Benchmark archive](mlx-lm-2154-benchmarks-57c68c9.zip) · [Summary CSV](summary.csv) · [MLX-LM #2154](https://github.com/ml-explore/mlx-lm/pull/2154)

This archive compares [upstream c99e51b](https://github.com/ml-explore/mlx-lm/commit/c99e51b51c2914022b053df4c9dab71de7cfe123) and [PR commit 57c68c9](https://github.com/mahimn01/mlx-lm/commit/57c68c9f30915a8a8839884040a422aa58538c42). The CSV uses `main` and `revised` for those commits. These 186 pairs are separate from the [earlier four-version study](../../README.md).

## Verify the download

The SHA-256 digest of the ZIP is `cd61ebce8533af0ddb72f9e4629ff583bae6771ea479dc836878d5eccf3fadcd`. To audit the records offline, use Python 3.13 from the download directory.

```sh
shasum -a 256 mlx-lm-2154-benchmarks-57c68c9.zip
unzip mlx-lm-2154-benchmarks-57c68c9.zip
cd mlx-lm-2154-benchmarks-57c68c9
shasum -a 256 -c SHA256SUMS
python3 -B verify.py
```

The archive includes the raw trials, concurrent replay, cache probes, source hashes and the five-file patch. Follow `REPRODUCE.md` inside the archive to rebuild the source trees or run new measurements on Apple silicon. The offline audit needs no model weights.

Codex assisted with the implementation, experiments, verification and documentation. The archive includes the licenses for the harness and MLX-LM source changes.
