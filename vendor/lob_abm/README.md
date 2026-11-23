# Fixed reference simulator source

This directory vendors the generator and supporting source from
[HaoboYang0327/lob_abm](https://github.com/HaoboYang0327/lob_abm) at commit
`b547f508834860259e7ee29aced481da05e2a904`. The exact original README is preserved
in [README.upstream.md](README.upstream.md), and the original MIT license is
preserved without modification in [LICENSE](LICENSE).

The selected ABM dataset is the archived `results/` payload from that same commit.
It is supplied separately in the final project's dataset directory; none of the
other `results*` experiment datasets are included here.

The main reference generation entry point is
[experiments/generate_shifted_dataset.jl](experiments/generate_shifted_dataset.jl).
This package includes `Project.toml`, Julia modules, utilities, examples, and tests.
Python utilities, if used, must be executed through the project's `uv` workflow.

This is a fixed reference generator. The historical generator execution commit,
Julia version, and resolved dependency versions used for the original dataset
have not been independently recovered; upstream has no `Manifest.toml` at this
commit. No Julia generation or Julia tests were run while assembling this copy.
Re-running this generator is not asserted to reproduce the archived dataset byte
for byte. The archived dataset, its recorded checksums, and the pinned commit are
the authoritative input for the seed_1337 rerun.

`source_manifest.json` records each delivered file's relative path, size, SHA256,
and source commit. Upstream source files are copied byte for byte; this README
and the manifest are packaging provenance. `SHA256SUMS` verifies the files listed
in the manifest.
