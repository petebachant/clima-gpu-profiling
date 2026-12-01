# CliMA GPU profiling

Finding and removing GPU bottlenecks in a CliMA AMIP simulation, with every number traceable to the run that produced it.

## Current state

<!-- calkit values path=results/docs/readme.json -->

The hottest kernel is <!-- calkit value key=bottleneck.display -->`set_environment_1m_tendency` at line 1116<!-- /calkit value -->, at <!-- calkit value key=bottleneck.pct_of_device format="{:.2f}" -->13.65<!-- /calkit value -->% of device time in the treated arm and <!-- calkit value key=bottleneck.ratio_to_runner_up format="{:.2f}" -->1.30<!-- /calkit value -->x the runner-up, compiled at <!-- calkit value key=bottleneck.registers -->105<!-- /calkit value --> registers per thread.

This page carries no end-to-end SYPD figure *of its own*. The only locally measured one comes through `summarize`, which is downstream of the frozen `step-breakdown` pair, so putting it here would freeze the front page; the official number is the pipeline's, reported per pass.
What it does carry is upstream's, which costs nothing to read.

**What main's own number is doing.** CliMA's `climaatmos-end-to-end-performance` pipeline runs the flagship AMIP on every push to `main`, so main's speed is measured several times a day whether or not this project spends a GPU hour.
`upstream-baseline` harvests it: <!-- calkit value key=upstream.moved_headline -->Main is **9.13% slower** than when this project's baseline pair was recorded: build 714 at 0.2834 SYPD on 2026-11-27, against build 622 at 0.3119 SYPD on 2026-11-24.<!-- /calkit value -->
That is a staleness sentinel and not half of a comparison: the lane runs at dt = <!-- calkit value key=upstream.dt -->30.0<!-- /calkit value --> s against this project's 120 s, so pairing the two figures would measure the timestep rather than any treatment.
The timestep is derived rather than assumed — the lane publishes SYPD and walltime per step, and `dt = sypd * 365.25 * walltime_per_step` recovers it — so a configuration change upstream surfaces as that number moving instead of as a silent re-baseline.

The lane's history is read from build metadata, which outlives the artifacts it came from: Buildkite keeps artifacts 30 days and the build record for months, so the series stays readable after the bytes expire.
It is also not clean, and this is the reason a fetched number needs more than a commit to identify it.
<!-- calkit value key=upstream.excursion_headline -->13 of the 74 passed builds in the series read between 0.0062 and 0.0103 SYPD, roughly 29x below the median, spanning 2026-11-07 to 2026-11-14. Every one of them is marked `passed` and every one carries the current toolchain tag, so neither the build state nor the toolchain distinguishes them.<!-- /calkit value -->
A build's identity is therefore recorded as its commit plus `UPSTREAM_PACKAGES`, `COUPLER_COMMIT`, the config paths and the Julia module its agents loaded, and an order-of-magnitude outlier is named in the record rather than averaged into it.

**Drift against upstream.** <!-- calkit value key=drift.n_strictly_behind -->3<!-- /calkit value --> of <!-- calkit value key=drift.n_arms -->8<!-- /calkit value --> submodule arms are strictly behind their upstream `main` under the paths this pipeline declares as inputs — their pinned commit is an ancestor of it, so every differing line is code they do not have — <!-- calkit value key=drift.behind_lines_changed format="{:,}" -->7,847<!-- /calkit value --> lines in total.
The furthest behind is <!-- calkit value key=drift.most_behind -->`ClimaAtmos.jl`<!-- /calkit value -->, at <!-- calkit value key=drift.most_behind_files -->36<!-- /calkit value --> files and <!-- calkit value key=drift.most_behind_lines format="{:,}" -->5,567<!-- /calkit value --> lines.
Drift is reported as a content diff rather than a commit count, because CliMA squash merges: a branch whose content is already in `main` is not an ancestor of it, so ancestry and commit counts both understate the relationship.
`results/upstream-drift.json` has the per-arm detail and the commit subjects; `calkit xenv -n py -- python scripts/upstream-drift.py` prints the table.

<!-- calkit value key=drift.headline -->**The `ClimaAtmos.jl` arm is strictly behind**: its pinned commit is an ancestor of upstream `main`, so all 5,567 differing lines across 36 files are code it does not have. Missing: Solve the implicit stage as one Newton problem (#4983); Add a convective vertical velocity for the environment Kessler1M autoconversion (#5014); Use Stokes and Chen2022 as default 1M cloud-condensate terminal velocities (#5015).<!-- /calkit value -->

<!-- /calkit values -->

## Getting started

Clone it and run it. Calkit prompts for whatever the project requires.

```sh
curl -LsSf install.calkit.org | sh
calkit clone --ssh petebachant/clima-gpu-profiling
cd clima-gpu-profiling
calkit run
```

`calkit status` shows which results are stale, i.e. whose code has changed since they were last generated. `calkit run <stage>` runs one stage and its stale dependencies — read the stale list first, because a CPU stage can pull a GPU one in behind it. Nsight reports are stored on calkit.io rather than in Git: `calkit save -am "<description>"` pushes them, and `calkit pull` in a clone with a display fetches them for Nsight.

## Two ways of working

**Iterating on the hottest kernel.** Reaching it costs about 19 minutes of coupled-model setup, nearly all compilation, so paying that per idea is what makes this kernel expensive to work on. `scripts/kernel-repl.sh` holds a GPU and a resident REPL with the model built once; Revise picks up an edit to `microphysics_cache.jl` and only the kernel recompiles.

```sh
tmux new -s kernel          # a dropped connection must not kill the setup
bash scripts/kernel-repl.sh
julia> measure()            # edit, up-arrow, measure() again
```

`measure()` reports the kernel's time against the session's reference, a control broadcast timed in the same round so device drift is visible rather than attributed to the edit, and whether the output still matches bit for bit. Microphysics accuracy is not a lever here, so `bitwise_identical = false` is a stop, not a trade.

That REPL lives inside the reservation, so it dies with it. `KERNEL_REPL_LEASE=1` starts one outside instead, and `scripts/gpu-lease.jl` takes a GPU only when there is work for it: a parked `srun --gpus=1` job holds the gres so nobody else is handed the device, and `release_gpu!()` gives it back. What carries across leases is the session's compiled code, which is most of what the 19 minutes buys; device memory does not, so the model is rebuilt per lease.

```sh
KERNEL_REPL_LEASE=1 bash scripts/kernel-repl.sh
julia> lease_gpu!(minutes = 120)   # ... work ... then release_gpu!()
```

**Getting the official number.** The pipeline measures end-to-end SYPD against a paired baseline arm, which is the only figure that answers "is the model faster". It is far coarser than the device profile — the null floor is around 1.9% — so an idea should clear the REPL loop before it costs a pipeline pass.

## Seeing what changed across packages

The treatment usually spans several packages at once, which is what the submodule layout is for. `make-diffs` collects every change across all of them into `diffs/`, so one directory shows the whole treatment and it is archived with the results. `bash scripts/show-submodule-status.sh` prints each arm's branch and commit, and `results/treatment.json` records what actually reached a run — submodule SHAs and refs, which packages each arm `dev`s, whether any tree was dirty — which is the difference between "which commit" and "what ran", since a submodule can be checked out and have no effect if it is not `dev`'d.

## Use this project as a template

To create a new project using this one as a template, run:

```sh
calkit new project --cloud --public \
    --title "CliMA GPU profiling" \
    --template petebachant/clima-gpu-profiling \
    your-project-folder-location
```

This will create a new project both on GitHub and calkit.io and link them
together.

## Running a Jupyter notebook with a GPU reserved on `clima`

Use the [Calkit VS Code extension](https://marketplace.visualstudio.com/items?itemName=Calkit.calkit-vscode) to define a `slurm` and `julia` environment
and attach it to a notebook.

## Experiment results

The complete, machine-generated record lives in
[`experiments.md`](experiments.md) (and `experiments.csv`, which is the evidence
table shown on calkit.io). It is built from `exp/*` git tags:

```sh
python3 scripts/build-experiment-index.py
```

Every row is read out of git at the tagged commit, so the index is derived
rather than maintained and cannot drift from what was actually recorded.

### Recording an experiment

1. Run the pipeline (`calkit run`). The `record-treatment` stage writes
   `results/treatment.json`, capturing what actually reached the run: submodule
   SHAs and refs, which packages each arm `dev`s, whether any tree was dirty,
   the `CLIMA_*` variables the stages export, and a digest of `diffs/`. This is
   the difference between "which commit" and "what ran" -- a submodule can be
   checked out and have no effect at all if it is not `dev`'d.
2. `calkit save -am "<description, including the hashes under test>"`.
3. Tag it, in the super-repo **and in each submodule whose commit the experiment
   uses**:

   ```sh
   git tag -a exp/<slug> -m "<description>" && git push origin exp/<slug>
   # non-mod submodules
   git -C ClimaCore.jl tag -a exp/<slug> -m "..." && git -C ClimaCore.jl push origin exp/<slug>
   # -mod submodules need their own tag name: a submodule and its `-mod`
   # sibling are two clones of the SAME remote, so one tag name cannot point at
   # two different commits. Pushing the second one is rejected.
   git -C ClimaCore.jl-mod tag -a exp/<slug>-mod -m "..." && git -C ClimaCore.jl-mod push origin exp/<slug>-mod
   ```

   Tagging the submodules is not bookkeeping. The super-repo pins submodule
   commits that live on `pb/*` branches; if such a branch is force-pushed or
   deleted, the pinned commit becomes unreachable and the experiment stops being
   reproducible even though git still "records" it. A tag keeps it alive.
4. Regenerate the index and commit it.

### Reproducing an experiment

```sh
git checkout <commit>
git submodule update --init --recursive
calkit run
```

### Interpreting a result

`speedup_pct` is `(mod - baseline) / mod` in SYPD. The floor for calling a
result real is set by the *null tests* in the index -- runs where both arms were
byte-identical. Those have come in between -0.43% and +0.21%, so differences of
a few tenths of a percent are measurable and anything above ~1% is unambiguous.
Note that the baseline itself drifts substantially with upstream (SYPD has
ranged 0.26 to 0.32 over this project), so `speedup_pct` is only meaningful
against its own run's baseline, never across rows.

### Earlier qualitative notes

Hand-maintained, predating the generated index; kept because the change
summaries are not recoverable from the pipeline outputs.

| Commit (super-repo) | Change summary | Result |
|---------------------|----------------|--------|
| `130baab` |  | Occupancy for `run_field_matrix_solver` increased and reduced registers per thread but slowed down overall. |
| `e5845b7` | | Similar as above, but not quite as slow. |
| `ff26f4b` | Use PCR for tri-diagonal matrix solve. | Seems to be 3% faster, but higher error. May not have isolated changed properly though. |
| `e6099c2` | Try capping all threads to 256 | 1% slower on flagship. |
| `23c9104` | Attempt to coalesce memory access in solvers. | 5% slowdown. |
| `7614ca6` | [Thread block restructuring and LocalGeometry caching](https://github.com/CliMA/ClimaCore.jl/pull/2425). | No significant change. |
| `f9eb67a` | [Tr/mem access patterns](https://github.com/CliMA/ClimaCore.jl/pull/2396) | 9% speedup. |

## How this page stays current

The figures above are injected from `results/docs/readme.json` on every `calkit run`, so the page cannot drift from the results. `upstream-drift` and `upstream-baseline` always run, since one reports git state and the other a remote service, neither of which DVC can hash. `upstream-baseline` needs `BUILDKITE_API_TOKEN` to refresh, the same variable Buildkite's `bk` CLI reads; without it the cached record is left alone and the stage passes, so the figures stay readable in a clone with no token. To re-render without touching the GPU stages: `calkit run -s readme/values`.

```python calkit stage name=values environment=py outputs=[{path: results/docs/readme.json, storage: git}] inputs=[results/upstream-drift.json, results/top-kernels.csv, results/upstream-baseline.json]
import csv
import json
import re

drift = json.load(open("results/upstream-drift.json"))
upstream = json.load(open("results/upstream-baseline.json"))

# The hottest kernel in the treated arm, falling back to the baseline column
# for a kernel the treatment removed or renamed.
def share(row):
    for key in ("pct_of_gpu_time_mod", "pct_of_gpu_time_baseline"):
        if row.get(key):
            return float(row[key])
    return 0.0

rows = sorted(csv.DictReader(open("results/top-kernels.csv")), key=share, reverse=True)
top, second = rows[0], rows[1]

# ClimaCore names a kernel after its source line. The path cannot be
# recovered from it -- an underscore is either a separator or part of a
# filename and nothing says which -- so only the function and the line, which
# are unambiguous, are reported.
def split_name(name):
    m = re.match(r"^(\w+?)__FILE_(.+)_L(\d+)$", name)
    if not m:
        return name.split("(")[0].strip('"')[:60], None
    func, _, line = m.groups()
    return func, int(line)

def pretty(name):
    func, line = split_name(name)
    return f"`{func}`" + (f" at line {line}" if line else "")

def regs(row):
    for key in ("registers_per_thread_mod", "registers_per_thread_baseline"):
        if row.get(key):
            return int(float(row[key]))
    return 0

# An arm whose pinned commit IS an ancestor of upstream main is strictly
# behind: everything in the diff is code it has not got. An arm that is not an
# ancestor carries its own commits, so a small diff there means its content is
# already upstream (CliMA squash merges) rather than that it is current.
behind = {
    repo: d
    for repo, d in drift["arms"].items()
    if d.get("pinned_is_ancestor") and d.get("lines_changed", 0) > 0
}
if behind:
    worst = max(behind, key=lambda r: behind[r]["lines_changed"])
    d = behind[worst]
    subjects = "; ".join(s.split(" ", 1)[1] for s in d["commit_subjects"][:3])
    headline = (
        f"**The `{worst}` arm is strictly behind**: its pinned commit is an "
        f"ancestor of upstream `main`, so all {d['lines_changed']:,} differing "
        f"lines across {d['files_differing']} files are code it does not have. "
        f"Missing: {subjects}."
    )
else:
    headline = "No arm is strictly behind upstream `main` under the declared paths."

# Upstream's own lane, harvested rather than re-run. Every sentence whose sense
# depends on a sign is composed here, not written in the prose, because the
# direction can flip and a value marker rewrites itself while a sentence does
# not.
def upstream_block(u):
    if u.get("status") != "ok":
        reason = u.get("status", "unknown")
        return {
            "available": False,
            "latest_display": "not fetched",
            "moved_headline": (
                "Main's own number is not available in this clone "
                f"(fetch status `{reason}`); set `BUILDKITE_API_TOKEN` and run "
                "`calkit run upstream-baseline` to refresh it."
            ),
            "excursion_headline": "",
            "dt": 0,
        }
    st = u["series_stats"]
    build = u["build"]
    latest = st["current_toolchain_latest"]
    display = (
        f"build {build['number']} at {latest['sypd']:.4f} SYPD on "
        f"{latest['finished_at']}"
    )
    moved = st.get("moved_pct_since")
    if moved is None:
        headline = f"The latest passed build is {display}."
    else:
        ref = st["reference_build"]
        word = "slower" if moved < 0 else "faster"
        headline = (
            f"Main is **{abs(moved):.2f}% {word}** than when this project's "
            f"baseline pair was recorded: {display}, against build "
            f"{ref['number']} at {ref['sypd']:.4f} SYPD on "
            f"{ref['finished_at']}."
        )
    exc = st.get("excursions") or []
    if exc:
        dates = sorted(e["finished_at"] for e in exc)
        lo = min(e["sypd"] for e in exc)
        hi = max(e["sypd"] for e in exc)
        exc_headline = (
            f"{len(exc)} of the {st['passed_in_series']} passed builds in the "
            f"series read between {lo:.4f} and {hi:.4f} SYPD, roughly "
            f"{st['median_sypd'] / hi:.0f}x below the median, spanning "
            f"{dates[0]} to {dates[-1]}. Every one of them is marked `passed` "
            f"and every one carries the current toolchain tag, so neither the "
            f"build state nor the toolchain distinguishes them."
        )
    else:
        exc_headline = "No build in the series reads an order of magnitude off the median."
    return {
        "available": True,
        "latest_display": display,
        "latest_sypd": latest["sypd"],
        "latest_build": build["number"],
        "latest_date": latest["finished_at"],
        "web_url": build.get("web_url"),
        "moved_pct_since": moved,
        "moved_headline": headline,
        "excursions": len(exc),
        "excursion_headline": exc_headline,
        "passed_in_series": st["passed_in_series"],
        "builds_in_series": st["builds_in_series"],
        "dt": u.get("implied_timestep_s") or 0,
        "toolchain": st.get("toolchain"),
    }

out = {
    "upstream": upstream_block(upstream),
    "bottleneck": {
        "name": "`" + split_name(top["kernel"])[0] + "`",
        "line": split_name(top["kernel"])[1],
        "display": pretty(top["kernel"]),
        "pct_of_device": share(top),
        "ratio_to_runner_up": share(top) / share(second) if share(second) else 0.0,
        "registers": regs(top),
        "runner_up": pretty(second["kernel"]),
    },
    "drift": {
        "n_arms": drift["n_arms"],
        "n_strictly_behind": drift["n_strictly_behind"],
        "behind_lines_changed": drift["behind_lines_changed"],
        "most_behind": "`" + str(drift["most_behind"]) + "`",
        "most_behind_files": drift["most_behind_files"],
        "most_behind_lines": drift["most_behind_lines"],
        "headline": headline,
    },
}
json.dump(out, open("results/docs/readme.json", "w"), indent=2, sort_keys=True)
```
