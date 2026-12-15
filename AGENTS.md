# Agent instructions

## Read docs/learnings.md before proposing a direction

On 2026-09-17 a day of work went into GPU idle and launch overhead measured from
nsys. Section 2b-i, written six weeks earlier, had already established that
profiled idle is dominated by the profiler and that "the GPU idles X%, therefore
launch-count work is worth Y" is unsupported. The conclusion was in the file the
whole time.

Before starting a line of work, search `docs/learnings.md` for the quantity you
are about to rely on. The file is long, so grep it --- for the metric, for the
subsystem, and for the word "wrong" or "unsupported", since its corrections are
written as corrections.

Device-side numbers from nsys (kernel times, launch counts) are trustworthy as
measurements of the run that produced them. Host-side numbers from nsys (idle,
gaps between kernels) are not a model of the real run. Wall-clock questions are
answered by the unprofiled AMIP stages.

That qualifier is new and it matters. On 2026-12-14 one baseline profile ran
slow across nearly every kernel, and against it a runtime-neutral toolchain
update read as a large, uniform device saving that a repeat of the profile
withdrew (`docs/experiments/gpu-toolchain.md`). A uniform shift that moves
every kernel alike, whatever its register count, is the shape of a slow run,
not of a treatment. Before quoting a device diff, compare each arm's kernel
span per step with its unprofiled AMIP steady-state step time; the document's
values block computes both, and an arm outside the historical band gets its
profile repeated before the diff is believed.

## Numbers in prose must be injected, not typed

A figure in `docs/`, `calkit.yaml` answers, or a commit message must come from a
file the pipeline produced. `docs/learnings.md` accumulated dozens of hand-typed
numbers that nothing could check, which is how a published tag ended up citing
figures its own results file did not contain.

The mechanism is calkit's Markdown stage. The analysis lives in an annotated
code block that writes a JSON output, and the prose refers to it by key:

```md
The marginal cost is <!-- calkit value key=marginal.host_us_per_launch
path=results/experiments/launch-cost/stats.json -->6.74<!-- /calkit value --> us.
```

Values are rewritten from the results file on every run, so the prose cannot
drift from the calculation, and the rendered numbers stay visible in Git.
`docs/archive/launch-cost.md` is the worked example.

One experiment, one document under `docs/experiments/`, registered as a
`kind: markdown` stage and cited from a `calkit.yaml` question so
`scripts/verify-evidence.py` checks it. `docs/learnings.md` keeps the reasoning
and links to those documents; it should stop carrying figures of its own.

### An answer is one or two sentences; the reasoning goes in a document

A `calkit.yaml` answer is the claim and nothing else, with only the figures it
actually quotes templated by name. The six answers here had grown to between
400 and 1135 words each -- whole arguments folded into one paragraph, which is
unreadable on the hub and impossible to check against, since a reader cannot
tell which sentence the evidence is supposed to support.

The reasoning belongs in a document under `docs/`, cited as `kind: document`
evidence with a `section`:

```yaml
    evidence:
      - kind: document
        path: docs/archive/wall-clock-conversion.md
        section: "What kind of floor: repeats, run order and GPU assignment"
```

This is not a convention this project invented. calkit **enforces** it: a
document evidence entry with no stage building it is reported by
`calkit check questions` as

    no pipeline stage builds this document, so nothing checks what it says
    against the results; build it with a Markdown stage

so a hand-written write-up is an error in the same way a typed-in number is.
The chain runs answer -> document -> Markdown stage -> results file -> the
stage that computed it, which is what makes a long-form explanation tie back to
the pipeline instead of drifting from it. There is no separate `details:` field
and there should not be; the reasoning is evidence.

Two consequences worth knowing before shortening an answer:

  * `scripts/verify-evidence.py` reports `NOT IN ANSWER` for every name in an
    evidence `values:` map that the answer no longer uses, so trim the maps to
    what the shortened answer templates. The figures that moved into the
    document are carried by its own value markers, which is where the checking
    moves too.
  * Several questions may cite one document at different `section`s. The Val
    questions do -- the occupancy gates and the dependency scope rest on the
    same device budget, and splitting them would duplicate it. `section` is
    free text, so write the heading as a reader would find it.

A document whose figures all come from existing results files still needs one
annotated code block, because a Markdown stage with no stage in it is an error.
Give it a `values` block: it is what declares the `inputs`, so the document goes
stale when the results do, and it is doing real work rather than copying
whenever a source is TOML -- value markers read JSON only.

### Keep value markers inline, one sentence per line

A `<!-- calkit value ... -->` that starts a line ends the paragraph and opens an
HTML block, so the rendered preview breaks apart and the document becomes hard
to read. The markers are long, which makes wrapping a sentence around them the
natural thing to do, and it is wrong.

Write one sentence per line and let the line run long. No line may begin with a
marker. `docs/archive/launch-cost.md` is the worked example.

Values are re-injected on every `calkit run`, even when the stage itself is
skipped as unchanged --- verified by corrupting a value and watching it be
rewritten. So the prose cannot drift even between runs of the analysis.

### An experiment document declares its own profiling stages

Copy `docs/experiments/TEMPLATE.md`. The document declares the nsys runs it
needs, writing to `results/experiments/<slug>/`, so the experiment owns every
artifact it cites. Nothing is shared, so nothing can be overwritten by the next
experiment, and freezing the file freezes the whole experiment at once ---
`frozen` applies to every stage a Markdown file declares.

This removes the failure rather than compensating for it. The earlier
arrangement had the write-up read `results/nsys/baseline.sqlite`, which holds
whichever experiment profiled last; keeping it honest then needed a freeze AND a
separate statistics snapshot, and getting that wrong once destroyed a
measurement outright.

Storage: a profile pair is about 1.9 GB, which is affordable only because it is
a cache rather than the record. The stage can regenerate it from the tag, so
profiles may be garbage-collected (`calkit dvc gc --workspace` after pushing);
the durable record is the statistics JSON, stored in Git at a few kilobytes.

`docs/archive/launch-cost.md` is the worked example (retired 2026-11-30, kept for the pattern): it declares its own baseline and probe
stages, writing under `results/experiments/launch-cost/`, so nothing it cites
can be overwritten by the next experiment. The write-up it replaced read the
shared `results/nsys/` paths instead and needed both a freeze and a snapshot
file to stay honest; it was deleted on 2026-09-22 once its figures were
withdrawn, and `meas/2026-09-17-launch-overhead` still has it. Do not copy that
arrangement.

### Freeze an experiment's document on main, leave it live at its tag

An experiment's document is generated from artifacts that the next experiment
overwrites. Two mechanisms keep it honest, and both are needed:

  * **Snapshot** the small derived numbers into their own committed results
    file, so the write-up does not depend on a 648 MB profile still being in
    the DVC cache (`results/launch-probe.json`).
  * **Freeze the stage on main** and tag the experiment. At the tag the stage is
    not frozen and its inputs exist, so `git checkout <tag> && calkit run <stage>`
    reproduces it; on main `calkit run` leaves it alone instead of regenerating
    the write-up against a different run. `compile-time-study` established this
    pattern; `launch-cost` follows it.

Question evidence then cites the document and its results file with
`git_ref: <tag>`, which is what `git_ref` is for: the claim is pinned to the rev
where it can be checked, not to whatever main happens to hold.

Freezing has a failure mode this project has already hit (see the ncu stages
above): a frozen stage goes quietly stale and its output can be mismatched with
whatever it is displayed beside. So a frozen snapshot must record its own
provenance --- source commit, input hashes, what was being measured --- inside
the file, as `results/launch-probe.json` does.

### A transient artifact cannot be a stage dependency

`results/nsys/mod.sqlite` holds whichever experiment ran last. The launch-cost
probe measured it, and making it an input to the write-up caused the pipeline to
regenerate the mod profile WITHOUT the probe, destroying the measurement --- and
the recovered figures came from a cache file whose `dvc.lock` entry had never
been committed.

When an experiment's artifact is transient, commit its derived statistics as
their own small results file (`results/launch-probe.json`) and depend on that.

### A name-paired subtotal is not the treatment's effect

`results/param-fold.json` carries two totals over the treated kernels.
`fold_attributable` sums the ones with a counterpart NAME in both arms;
`device_saving` falls back to the family total wherever a target is unpaired,
and records the `basis` it used. Divide by `device_saving`.

The distinction is not pedantic. A parameter fold can collapse two
specializations into one, so an arm's name covers work the other arm splits in
two and there is nothing to pair --- which is the case the fold is applied for.
On 2026-10-27 that put the fold's whole saving outside `fold_attributable`,
which reported it two orders of magnitude low, and
`compare-step-breakdowns.py` divided the measured per-step saving by it and
wrote a conversion of tens of thousands of percent into
`results/step-comparison.json`. Nothing complained: no check asserts that a
conversion is near unity.

`vs_prior_stack` has the same blind spot by construction --- it compares each
target across stacks by name, so a kernel the fold merged has no row and a
payoff that moved INTO it reads as a payoff lost. It lists `unpairable_now` for
that reason. Read it against `device_saving`, not instead of it.

The general rule: when the point of a treatment is to change the kernel
inventory, the aggregate that survives is the sum over every matching name.
Section 8g of `docs/learnings.md` has the three figures that got it wrong.

### A re-baseline makes fields unavailable, not just stale

`results/sypd-repeats.json` groups pairs by diff digest, so pulling upstream
`main` into both arms starts a FRESH group --- correctly, since it is different
code. Its spread between repeats is then 0 and its `by_order` map has one entry,
so anything reading `latest_treatment` for the noise floor gets zero and
anything reading it for run order raises `KeyError`.

Zero is the dangerous one. It flipped `diagnostics-cost`'s verdict on the
sampling residual from "a bound only" to "a measurement", because a residual
clears a 0-point floor trivially. Read `most_repeated_treatment` for the floor
and `latest_treatment` only for the headline.

While there: that same test compared `abs(residual)` against the floor. A
sampling cost cannot be negative, so a residual past MINUS the floor is not a
small share --- it is two differently-sourced runs disagreeing by more than the
quantity between them, which `sources_inconsistent` now records. Taking the
magnitude of a signed quantity reads a sign error as a resolved measurement.

### Quote the margin over the null census, not over the last null

`results/null-census.json` collects every pass whose arms `record-treatment`
found identical, split by benchmark window because an earlier window's noise is
not this one's. Read `current_window_mean_pct` as the floor and quote a headline's
margin over it. Never quote the margin over whichever null ran most recently: a
single null is one draw, and on 2026-10-22 that draw was the larger of the two
this window has produced.

`current_window_all_same_sign` is the field that says what kind of floor it is.
Both nulls here are positive, which is a confound that repeats rather than
jitter around zero --- and a confound that repeats is not reduced by averaging,
so repeating a pair tightens the wrong quantity. Three repeats of one pair agree
inside half a point while the nulls disagree by over a point; the repeats
measure repeatability of one arm pair on one stack, which is not what a headline
needs. Section 8h of `docs/learnings.md` has it.

### When a value marker's sign or boolean flips, re-read the sentences

A Markdown stage re-injects its values on every run, so the numbers in a
document cannot drift. The claims built on them can. On 2026-10-31 the
diagnostics residual crossed from negative to positive, `sources_inconsistent`
went true to false, every marker rewrote itself, and the prose between them
still explained at length that a negative residual means the two sources
disagree --- directly after a marker rendering `false`.

A document that says *why* a figure means something holds a second, uncheckable
copy of that figure's sign in its sentences, and the pipeline reports the stage
as up to date either way. There is no mechanical guard. After a pass that moves
a sign or a boolean, grep the document and the `calkit.yaml` answer for the
field name and read what surrounds it.

## Assert that every scripted edit matched

`str.replace()` returns the string unchanged when the pattern is absent, so a
scripted edit that misses leaves the file half-modified and silently wrong.

On 2026-09-16 a signature rewrite in `compute_interp_frac_press` did not match
(the pattern assumed a multi-line signature; the file had it on one line) while
the edits to the body DID match. The function then took a struct in a parameter
named for an array and referenced an undefined variable. It parsed fine, and
failed 40 minutes later on the GPU with `InvalidIRError: unsupported dynamic
function invocation (call to length)`. That was the third failed launch of one
experiment.

    assert s.count(old) == 1, f"pattern matched {s.count(old)} times"
    s = s.replace(old, new, 1)

Assert on every replacement, and after a multi-part edit verify each piece is
present before submitting a job. A parse check is not enough -- the file above
parsed.

### A post-check looser than the edit pattern matches the definition

The assertion above guards what was replaced. The natural companion --- assert
the old call is *gone* --- needs the same precision, and on 2026-11-22 it did
not have it. The edit replaced the two call sites
`bin = locate_merra_size_bin(size_bin_limits, aerosize)`, and the post-check
asked whether `locate_merra_size_bin(size_bin_limits` still appeared. It did:
in the function's own docstring and in its `function` line, neither of which
the edit should touch.

This failed in the safe direction, because the assertion ran before the write
and the file was left untouched --- confirmed with `git status` before
retrying. That is the whole argument for putting the absence checks before
`open(..., "w")` rather than after. Write the post-check against the same
anchored form the edit used (`bin = locate_merra_size_bin`), and assert the
definition SURVIVED:

    assert "bin = locate_merra_size_bin" not in s, "a call site survived"
    assert s.count("function locate_merra_size_bin") == 1, "the definition went"

A bare grep count is the trap underneath it: counting `locate_merra_size_bin`
returns 4 where there are 2 call sites, because the docstring and the
signature carry the name too. Count the form you are editing, never the name.

## Duplicating floating-point code is not duplicating its value

A bit-for-bit claim about rearranged GPU arithmetic is a claim about FMA
contraction, and the NVPTX backend contracts `a*b + c` into `fma` by default.
So two spellings of the same formula can differ by one ULP with no reordering
at all, and the equivalence check is what finds out.

On 2026-11-22 the dark-column skip needed the 550 nm aerosol optical depth off
the critical path, and the first design hoisted it into a new per-column
kernel --- a second copy of the accumulation arithmetic. It failed exactness
twice:

  * A register accumulator let the multiply fuse into the accumulating add,
    where the original's load-modify-store through global memory blocks the
    fusion. Fixed by accumulating through a 0-d view, which restored the
    barrier.
  * Then `aod_sw_sca` moved by exactly 2^-23 while `aod_sw_ext` stayed exact.
    The cause was discarding a return value with `_`: that dropped
    `τ_ssa`'s use count from two to one, which re-enabled a contraction the
    original prevented. **A value's use count is part of its arithmetic**, and
    nothing in the source says so.

The fix was structural --- delete the duplicate and nominate one g-point
inside the existing kernel as the sole writer --- which makes exactness true
by construction instead of by reasoning about the backend. Two reservations
went to the two FP failures. Prefer nominating a writer inside the kernel that
already computes the value over copying the computation somewhere cheaper, and
if a copy is unavoidable, expect the check to fail and budget a reservation
for it.

`scripts/check-gpoint-group-equivalence.jl` is the instrument. It builds the
real coupled simulation and compares the grouped solve against the ungrouped
one on live AMIP state, and its first group count is the reference compared
with itself --- a first point reading `worst_relative_deviation = 0.0` is not
evidence of anything.

### Report a deviation's magnitude, not just its exactness

The same pass hit a second, self-inflicted failure: all fourteen solves ran,
and the TOML write then died with `type Nothing is not a valid TOML type`
because the longwave has no aerosol optical depth and the new reporting field
was `nothing`. A whole reservation went to a serialization bug in the
instrumentation, after the measurement it was instrumenting had succeeded.

Omit the key instead of writing `nothing`, read it back with `haskey`, and
round-trip a hand-built example of the structure locally before spending a
reservation on it. The reporting was worth adding --- exactness alone does not
distinguish a few ULP of a reordered sum from the wrong band entirely, which
is the only question that matters when it fails --- but an output format is
not checked by the job that produces it.

## A `for` over a tuple in a GPU kernel spills it to local memory

Iterating a tuple indexes it with a runtime variable, which forces the whole
tuple into a stack slot --- so a kernel that writes a handful of arrays held
in a tuple pays local-memory traffic for the indexing rather than for the
writes. Recursing over `Base.tail` unrolls at compile time instead, because
each call takes a strictly shorter tuple type than the one above it, and the
spill disappears.

`_zero_planes!` in `RRTMGP.jl-mod/ext/cuda/rte_gpt_groups.jl` is the worked
example and carries the reason in a comment beside it. The shape to recognize:
local memory per thread on a kernel whose source has no array allocation in
it, with register pressure that does not fall when the cap is lowered. Both
sweeps kernels showed it before the unroll.

This is not the same failure as the register caps. A cap bounds how many
registers the compiler may use; a spilled tuple is the compiler being unable
to keep something in registers at all, and lowering the cap does not fix it.

## Use American spelling everywhere

Code comments, commit messages, docs/learnings.md, calkit.yaml answers, PR
bodies, and replies in the terminal. Write optimization, behavior, analyze,
center, modeling, normalize, rematerialization, parallelize, labeled --
not the -ise/-isation/-our/-re forms.

This is a CliMA codebase and the surrounding prose is American; mixed spelling
in the same file reads as careless. Note that `analysis`, `optimistic`,
`precise`, `basis` and `emphasis` are the same in both and must not be
"corrected".


In this project we are trying to optimize an AMIP simulation.
We have submodules for relevant packages, with and without a `-mod` suffix,
which indicates our modified version used to compare against baseline.

NVIDIA Nsight Systems profiling is set up to run as part of a Calkit pipeline,
submitting SLURM jobs on the `clima` cluster one at a time
(so we don't take up too many resources).

The logs in `.calkit/scheduler/logs` print important information like estimated
SYPD and a table of kernel resource consumption.

The general process we follow is:

1. Make some modifications to suboptimal kernels.
2. Run `calkit run mod-nsys` to profile and wait for the SLURM job to finish.
   You can use `calkit slurm queue` to view the jobs associated with this
   project.
3. If the `estimated_sypd` is significantly higher than baseline, run the
   rest of the pipeline with `calkit run`.
   If not, try some more modifications in the `-mod` suffix submodules.
4. If we have significant speedup from the longer AMIP simulation, e.g.,
   greater than 5%, stop and let the user make commits to the submodules,
   push, and run `calkit save` on the repo to push the Nsight reports to the
   cloud for archival.

## Never touch a GPU without reserving one

`clima` is a shared machine. Never run anything that uses a GPU on the login
node or outside a scheduler reservation. Reserve one first with `srun`:

```sh
srun-gpu   # alias for: srun --gpus=1 --mpi=none --time=180 --pty bash
```

This applies to everything, not just the pipeline: quick kernel benchmarks,
`CUDA.jl` sanity checks, package test suites, and one-off scripts all need a
reservation. The Calkit pipeline stages already reserve their own GPUs through
the `clima` SLURM environment, so `calkit run` is fine as-is.

### The one exception, and what makes it one

`scripts/gpu-lease.jl` drives a GPU from a process that is **not** inside the
job holding it. That is possible only because `clima` is a single node, and it
is legitimate only because of the placeholder: a `srun --gpus=1` job parked on
`sleep infinity` holds the gres, so SLURM will not hand that device to anyone
else while the REPL uses it. The reason to want this is that a REPL inside a
reservation dies with it, and about 19 minutes of a cold start is compilation
that the session could otherwise keep.

What it buys is narrower than it looks. Device memory does not survive a
release, so a simulation built under one lease is invalid under the next ---
only this session's compiled code carries across. And nothing outside that
file keeps the REPL on the right device, so `lease_gpu!` refuses rather than
guesses: it will not run inside an allocation, will not accept a lease with no
time limit (the limit is what bounds an orphan if the session dies), and
errors if SLURM's three GPU variables disagree, because then one of them is a
job-local index and using it would drive a device somebody else was allocated.
A `Timer` watches the placeholder and says so when the reservation expires,
since CUDA calls keep working on a device that is no longer ours.

Anything else that uses a GPU outside a reservation is still the rule above.

## `clima` is a shared single node cluster

We should usually only have one job in the queue during working hours,
when other typically need it, so we don't back things up behind us.

### GPU 5 was bad — guard now disabled (2026-08-13)

`clima` is one node with 8 A100s. GPU 5 was faulty; as of 2026-08-13 it reports
0 uncorrected ECC errors and is in normal use, so `BAD_GPUS` is now empty and
the guard is inert. Note SLURM never stopped offering it: `gres.conf` still
reads `File=/dev/nvidia[0-7]`. To re-arm, list the bad indices in
`scripts/gpu-guard.sh` — nothing else needs to change.

Historical detail follows. SLURM has no "allocate any GPU except N" flag,
so `scripts/gpu-guard.sh`
handles it from inside the job: SLURM sets `CUDA_VISIBLE_DEVICES` /
`SLURM_STEP_GPUS` to the *global* device index, so the guard checks that index
and calls `scontrol requeue` if it landed on a bad one. It is sourced at the top
of `run-nsys.sh`, `run-ncu.sh`, and `run-julia-script.sh`.

For interactive work, check what you were given and drop the allocation if it is
GPU 5:

```sh
srun-gpu
echo $CUDA_VISIBLE_DEVICES   # exit and re-run srun-gpu if this is 5
```

The proper fix needs a cluster admin, since `/etc/slurm/gres.conf` is root-owned:
change `File=/dev/nvidia[0-7]` to `File=/dev/nvidia[0-4,6-7]` and run
`scontrol reconfigure`.

Once the hardware is fixed, turn the guard off by setting `BAD_GPUS=""` in
`scripts/gpu-guard.sh` — and **do not delete the `source` block from the run
scripts**. `gpu-guard.sh` is deliberately not a stage dependency, so editing the
bad-GPU list invalidates nothing. But `run-nsys.sh`, `run-ncu.sh`, and
`run-julia-script.sh` *are* dependencies of the profiling stages, so removing the
block from them would invalidate every stage and force hours of re-profiling for
no scientific reason.

The `make-diffs` stage collects up all changes across all packages and
puts them in the `diffs` folder, so it can be archived along with the results.

This history of this repo serves as a record of numerical experiments.
If we see something interesting we should save it in the history by
running the pipeline so we ensure it's reproducible.

## Updating ClimaCoupler to reflect the latest `main`

We are running on branches that should be identical to `main` except for the
changes to their `experiments/AMIP/Manifest-v1.13.toml` files,
which dev in the local packages in the submodules.
So we can `cd` into each Coupler submodule and run

```sh
bash scripts/update-coupler-to-main.sh
```

### The manifest the stages read is toolchain-versioned

The AMIP environment carries both `Manifest-v1.13.toml` and `Manifest.toml`. The
GPU stages `module load climacommon/2026_11_06-1.13.3`, so they read the
**versioned** one. The login shell's `julia` is 1.11.5, and it writes the
**unversioned** one.

On 2026-11-16 that combination un-dev'd every treatment in one pass, silently.
`update-coupler-to-main.sh` checks out upstream main, which replaces
`Manifest-v1.13.toml` with its registry-only version, and then dev's the local
submodules -- under the login shell, which wrote the dev paths into
`Manifest.toml`, a file nothing reads. Both arms were left taking registry
ClimaCore, ClimaAtmos and RRTMGP, so the next run would have been a null test
with our own code absent. The tree was clean, the script exited 0, and Pkg
reports `Updating .../Manifest.toml` either way, so nothing said so.

`dev-local-repos-coupler.sh` now loads the stages' own module before any Pkg
call, and asserts that each arm's `Manifest-v1.13.toml` carries a `path =` for
ClimaCore, ClimaAtmos and RRTMGP. The assertion is the part that matters: the
module load fixes today's toolchain, and the next migration will move the
filename again.

## Freeze and unfreeze the two ncu stages together

`baseline-ncu` and `mod-ncu` are frozen by default because they cost ~1.5 hours
each, more than half the pipeline's cluster time. When they need refreshing,
**unfreeze both, run both, and re-freeze both** — never one alone.

`results/kernel-resources.csv` puts the two arms in adjacent `_baseline` and
`_mod` columns, so it reads as a single comparison. It only is one if both
exports came from the same revision. Freezing the stages separately breaks that
silently: on 2026-09-03 the baseline column turned out to be from 2026-08-20 (a
null test, both arms identical) and the mod column from 2026-08-23 (the
clear-air early-out), three days and one experiment apart. Nothing in the table
said so, and it had already been shared outside the repo.

`scripts/export-kernel-resources.py` prints each arm's source revision and
treatment when it runs, so the stage log records what the table describes. That
is a check, not a guard — the guard is running the two stages as a pair.

The same applies to any future pair of arm-specific stages.

## A full disk fails a stage where it is cheapest to misread

Two different disks filled on 2026-11-12, hours apart, with two unrelated
signatures and one shared consequence: a GPU reservation spent before the
failure appeared.

  * **`/tmp` is 40 GB, node-local, and shared by every user of this cluster.**
    `sw-gpoint-sweep` died on `opening file "/tmp/jl_E9QDgxUjUB.ptx": No space
    left on device` --- GPUCompiler writes each kernel's PTX through Julia's
    `tempname()`, so a full `/tmp` kills a job during compilation, after the
    model has already spun up. It is also not ours to clean: of the 40 GB in
    use, `du` can read 3.2 GB and the rest sits inside other users'
    directories. Our own stale footprint was 0.156 GB.
  * **`/home` is an NFS export with a server-side quota.** It reports
    `OSError: [Errno 122] Disk quota exceeded` while `df` still shows hundreds
    of GB free on the mount and `quota -s` reports no quota at all, so neither
    obvious check says what is wrong. It took out a NetCDF write inside a sweep
    job, then blocked `git commit` itself: `Unable to create
    '.git/index.lock': Disk quota exceeded`.

**The fix for `/tmp` is `TMPDIR`, and it belongs in `scripts/gpu-guard.sh`.**
`/scratch` is 70 TB. The obvious home for the export is the three run scripts
that need it, and that is the expensive mistake: `run-julia-script.sh` is a
dependency of `amip-baseline` and `amip-mod`, so exporting a variable there
restales the AMIP pair --- about four GPU hours for a change that cannot move a
measurement. `gpu-guard.sh` is sourced by all three and is deliberately not a
stage dependency, which makes it the right place for anything that configures a
job's environment rather than its inputs.

**Reclaim order on `/home`, cheapest first:** `uv cache prune` (6.0 GiB, pure
download cache), then `calkit dvc gc --workspace` once the artifacts are pushed
(3.2 GB, and see the force-cancel warning above --- check nothing is mid-run
first), then `output/`, which held 52 GB and is the
only large reclaim. Both gc passes are one-shot: a second run in the same
session reports `No unused 'repo' cache to remove`.

**`output/` is not referenced by the pipeline at all** --- zero mentions in
`dvc.yaml` and `calkit.yaml`, and it is gitignored --- so model run directories
are working files, not the record. The record is the scheduler logs, the
results JSONs and the DVC-tracked profiles. Clearing it on 2026-11-12 returned
52 GB and restaled nothing.

The one hazard is deleting the directory a running job is writing. Identify it
by mtime rather than by name, because the active run is not always the
highest-numbered one:

```sh
find output -type f -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort -r | head
```

The Julia-script stages create a fresh `output_NNNN` per run and never clean up,
which is where the bulk accumulates: 91 directories had collected there, 90 of
them stale, against about 0.22 GB each.

**`output/` is now a symlink to `/scratch/pbachant/clima-gpu-profiling/output`,
and it has to be recreated by hand on any other machine.** It is gitignored, so
a fresh clone gets a real directory on that machine's home instead and fills it
silently. Recreate it before the first run:

```sh
mkdir -p /scratch/${USER}/clima-gpu-profiling/output
rmdir output 2>/dev/null
ln -s /scratch/${USER}/clima-gpu-profiling/output output
```

The declarative version of this belongs in the `clima` environment, and cannot
go there yet. `.calkit/env-locks/clima/info.json` is the environment definition
serialized, and every GPU stage declares it as an input, so adding a
`default_setup` that exports `TMPDIR` restales the AMIP pair --- and calkit is
right to hash `default_setup`, because the `module load` line that selects the
Julia toolchain lives there and moves every register count. Tracked as
calkit/calkit#2069.

## A stale NFS lock looks like a broken pipeline, not a broken lock

Every DVC command, including `calkit status`, failed with

    OSError: [Errno 116] Stale file handle

raised from `zc/lockfile/__init__.py` closing `.dvc/tmp/rwlock.lock`. Nothing
in the message names the lock, and `calkit run` reports it as
`failed to reproduce '<the first stage>'`, so it reads as that stage being
broken --- running the stage's command by hand then succeeds, which makes it
read as a DVC bug.

`/home` here is an NFS export, and the lock files under `.dvc/tmp` are opened
and unlinked on every pass; a handle the server has forgotten gives ESTALE on
close however current the file looks to `ls`. The files are transient state,
not data: with nothing in the queue and no DVC process running, move
`.dvc/tmp/rwlock`, `.dvc/tmp/rwlock.lock` and `.dvc/tmp/lock` aside and the
next command recreates them.

Check both before touching them --- `calkit sch q` for a job that is mid-write
and `pgrep -u $USER -af "dvc|calkit"` for a pass still running --- because
clearing a lock that something holds is how two writers get into `dvc.lock` at
once.

## Use `calkit push`, not `git push`

**Enforced by a hook.** Run `bash scripts/install-git-hooks.sh` once per clone.
The `pre-push` hook refuses a bare `git push` while DVC-tracked data is missing
from the remote. `calkit push` sends DVC first and Git second, so it passes the
hook; `git push --no-verify` overrides it when Git-only is genuinely meant.

The hook exists because knowing the rule was not enough: on 2026-09-17 a whole
session's commits went out with `git push` inside compound commands, and the
user had to run `calkit push` by hand to ship the artifacts.

`git push` sends the git objects only. The pipeline's real outputs -- nsys
reports, their sqlite databases, the ncu exports -- are DVC-tracked, so they stay
in the local cache and reach nobody. `calkit push` sends both.

This is silent. `git status` is clean, `calkit status` reports "DVC: No changes"
(which means the local cache matches the workspace, NOT that the remote has the
data), and the local clone works because the cache is right there. It fails only
for someone else, and only when they try to open a report.

It also breaks a claim this repo makes about itself. `experiments.csv` advertises
that any row reproduces from `git checkout <commit> && git submodule update
--init --recursive && calkit run`, and an audit of submodule pointers can pass
while every nsys and ncu artifact is missing from the remote. That happened on
2026-09-09: pointers were verified fetchable for all ten tags, `git push` had
been used throughout, and five artifacts were sitting only in the local cache.

`calkit save` does the same for the archival case described above.

## The benchmark window, and why `--config_file` overrides are forbidden

`t_end` is **345600secs** (four simulated days, 2880 coupler steps at
dt = 120 s) and `scripts/run.jl` profiles **120 steps**. Both numbers are
deliberate:

  * The window mirrors `config/nightly_configs/amip_coarse_progedmf_1m_land.yml`,
    which is the configuration whose speed anyone cares about. It did not always:
    one simulated day at dt = 30 s put `sim_duration` one timestep below
    ClimaAtmos's `duration >= 86400` bucket, so the default diagnostics came out
    hourly instead of daily -- 24 write events a day rather than one, taking
    32.1% of the wall clock and leaving ordinary steps 51.9%. An every-step
    saving measured there reports a fraction of itself, silently. Fixed in
    CliMA/ClimaAtmos.jl#4900; the window no longer depends on the threshold
    either way.
  * **That mirror is currently broken, and it has to stay broken until someone
    chooses otherwise.** ClimaCoupler `4e766870c` moved the nightly and weekly
    AMIP configs to dt = 180 s; the benchmark config here stays at 120 s, which
    is what every SYPD figure in this repo was measured at. Following upstream
    is a re-baseline and not an optimization -- a third fewer steps per
    simulated hour raises SYPD by about half with nothing running faster, which
    is exactly the shape described below. `update-coupler-to-main.sh` guards the
    accidental version: it restores the benchmark config from HEAD after
    checking out main and then asserts the two arms are byte-identical. So the
    divergence persists by default. Adopt it only as a deliberate pass, and only
    with a note that figures either side of the boundary are incomparable.
  * 120 profiled steps = four simulated hours, a whole number of radiation
    (30-step), cloud-fraction (30-step) and gravity-wave (15-step) cycles, so
    each fires its exact long-run share wherever the window starts and the
    profile needs no offsetting or reweighting.
  * It is **not** a whole number of diagnostics cycles: the daily write is 720
    steps and the extra monthly-average block samples every 180. So the nsys
    profile contains no write event and reports the sampling as ordinary
    every-step work. A diagnostics cost therefore cannot be read off the
    profile at all: it has to be measured by differencing a diagnostics-off
    run, which is a second reservation per pass. The `amip-nodiag` and `diagnostics-cost`
    stages did that and were retired on 2026-11-30, because the cost is a
    constant no kernel treatment moves; `docs/archive/diagnostics-cost.md` has
    the figures and the `meas/*` tag re-runs them.
  * The 1200secs / 40-step window that preceded both was shorter than the
    gravity-wave period, so neither scheme ever fired. It was also about half
    first-call compilation: 0.2767 s per coupling step reported against 0.146 s
    measured in steady state with CUDA events.

The stale periods above outlived the config change by weeks, in this file, in
`scripts/run.jl` and in two `calkit.yaml` explanations. `run.jl` is an input to
both nsys stages, so correcting its comment costs ~2 GPU-hours of re-profiling
and is worth bundling with a pass that re-runs them for a real reason. It was
corrected on 2026-10-19, bundled with the re-baseline onto ClimaCore `cfdd310`
and ClimaAtmos `352fe98`, which had already invalidated both nsys stages -- so
the fix cost nothing.

Both arms' benchmark configs are edited **in the submodules** and must stay
byte-identical to each other. That is a deliberate deviation from "identical to
upstream main except the Manifest", and there are two.

The second is the Couplers' `[compat]` bound on ClimaAtmos. ClimaAtmos bumps its
minor version days before coupler main widens the bound to accept it -- 0.43.0
landed 2026-11-20 and main still read `"0.42.17"` on 2026-11-23 -- so the arms
carry `"0.42.17, 0.43"` or the AMIP environment cannot resolve the dev'd
ClimaAtmos at all. `update-coupler-to-main.sh` reverted it along with everything
else until 2026-11-24, and the pull then failed inside `Pkg.develop` with
`Unsatisfiable requirements detected for package ClimaAtmos`, which names the
package rather than the bound a `checkout origin/main -- .` had just reverted.
The script now carries the bound across and retires the deviation by itself once
main's bound mentions the dev'd minor version. Both arms' bounds are compared
before anything resolves, for the same reason the benchmark configs are.

**Do not change these by passing an extra `--config_file`.** It does not merge.
The additional file drops the primary config's coupler keys back to defaults: on
2026-09-10 it silently changed `dt` and `dt_cpl` from 30secs to 400secs in all
four arms, a 13x coarser physics timestep, and invalidated a full pipeline run.

The failure is worth recognizing by shape, because the SYPD looked spectacular:
**0.297 -> 2.986, an apparent 10x.** The tell was that *walltime per coupling
step went UP*, 0.2767 -> 0.3667 s. A real speedup lowers it. Throughput per
simulated year rose only because 13x fewer steps were being taken per simulated
hour -- a different, coarser problem, not a faster solution to the same one.
**When SYPD and per-step walltime move the same direction, the timestep changed.**

## Never accumulate in a top-level Julia loop

`count += 1` inside a `for` at top level creates a *new local*, so the loop dies
with `UndefVarError` on the first iteration. Julia warns about it, but only
after the job has already started, which on this cluster means the failure costs
a GPU reservation and ~10 minutes of model warmup.

This has now bitten four separate measurement scripts. Always put the
accumulation in a function and return the counts:

```julia
function tally(args...)
    n = 0
    for ... ; n += 1 ; end
    return (; n)
end
(; n) = tally(args...)
```

Measurement scripts are the usual victims because they are written quickly and
run once. Run them for a single step locally before submitting if possible.

### The same rule covers `let`, and there it fails silently

`for` and `while` are not the only soft scopes. Assigning a global from inside
a top-level `let` also creates a local, and unlike the loop case it does not
raise `UndefVarError` and Julia prints no soft-scope warning --- the global
simply keeps its old value.

`measure-radiation-phase-registers.jl` parsed its output path this way:

    out_path = "results/radiation-phase-registers.toml"
    let i = findfirst(==("--out"), ARGS)
        if !isnothing(i)
            out_path = ARGS[i + 1]      # a local; the global never changes
            deleteat!(ARGS, i:(i + 1))  # a mutation; this one takes
        end
    end

What makes it invisible is the asymmetry between the two lines. The
`deleteat!` mutates, so the flag really was consumed and `ArgParse` did not
complain about an unknown argument; the assignment did not, so the script
wrote its default path. The stage then failed on a missing output after a
35-minute GPU job whose measurement was perfectly good and in the wrong file.

Parse arguments in a function, which is the same fix as for accumulation:

    function arg_value(flag, default)
        i = findfirst(==(flag), ARGS)
        isnothing(i) && return default
        value = ARGS[i + 1]
        deleteat!(ARGS, i:(i + 1))
        return value
    end

`measure-thread-order.jl` already had this form, and a comment explaining why.
Copy it rather than rediscovering it.

## A package the arms do not dev cannot be imported by name

`import CloudMicrophysics...` worked only while CM was dev'd in the mod arm.
After the 2026-09-14 re-baseline neither arm devs it, so it is in the AMIP
manifest but not in `Project.toml`, and importing it fails. Reach such a package
through one that *is* a direct dependency -- `CA.BMT`, `CA.TD` -- rather than
adding it to the environment, which would change the manifest and invalidate
every profiling stage.

## A tag is only meaningful if the whole pipeline is green at it

Before tagging, run `calkit status` and confirm no stale stages. Running one
stage and reading its output directly bypasses the consistency the pipeline
exists to enforce: the downstream stages that write `results/top-kernels.csv`,
`results/summary.json` and `results/treatment.json` still hold the previous
run's numbers, and nothing says so.

That published `meas/2026-09-13-binary-search-alone` with a `top-kernels.csv`
carrying the previous configuration's radiation figures, cited in the Q&A for
numbers it did not contain. The tag was deleted and the measurement redone.

`scripts/verify-evidence.py` checks every evidence item resolves at its
`git_ref` **and** carries the value its answer quotes. Run it before pushing a
tag. A check that only confirms the file exists is what let this through.

`scripts/check-clone-reproducibility.py` answers the other half --- whether a
clone of the tagged commit hashes the same bytes this tree does, so
`calkit status` is clean for someone else. Neither is a stage; both are run by
hand before pushing a tag, which is why they survive the rule that a script no
stage runs is dead weight.

Editing a stage input after a run makes its stage stale even when the edit
cannot change behavior -- a comment rewrite counts. Either re-run before
tagging or tag the commit that was measured.

## Push every submodule before pushing the superproject

A committed submodule pointer to an **unpushed** commit is exactly as
unreproducible as a dirty tree, and far less visible. The superproject pushes
without complaint, `git status` is clean, and the local clone resolves fine
because the objects are still in the local store. It only fails for someone else:

```
fatal: remote error: upload-pack: not our ref 5ed945da...
fatal: Fetched in submodule path 'ClimaCoupler.jl-mod', but it did not contain
       5ed945da... Direct fetching of that commit failed.
```

That happened on 2026-09-09 to `ClimaCoupler.jl-mod`. The check below
used to test the exit status, which is always 0, so on 2026-10-14 it passed on an
unpushed `ClimaAtmos.jl-mod` pointer; count the output lines instead. Non-`-mod`
arms carry pointers too, so check them all. The cause is worth knowing
because it is not carelessness about the important repo — it is the opposite. The
three submodules with *code* changes were pushed; the one with only a *config*
change was forgotten, and its commits were the ones three experiment tags
depended on most directly, because the config value **was** the treatment.

Check before pushing:

```sh
for d in *-mod *.jl; do
  [ -d "$d" ] || continue
  ptr=$(git ls-tree HEAD "$d" | awk '{print $3}')
  [ -n "$ptr" ] || continue
  # Test the OUTPUT, not the exit status: `branch -r --contains` exits 0 and
  # prints nothing when no remote branch holds the commit.
  n=$(git -C "$d" branch -r --contains "$ptr" 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || echo "$d NOT PUSHED ($ptr)"
done
```

To audit the whole history rather than just HEAD, loop the same check over
`git tag --list 'exp/*'` with `git ls-tree <tag>`.

### Do not squash a submodule branch that tags point into

Squashing away an experiment-and-revert pair is tidy for reviewers and
catastrophic for reproducibility: it orphans every superproject commit whose
pointer lands in the squashed range, silently. `git status` stays clean and the
local clone still works.

Both cases arose in this project and resolved oppositely:

  * **ClimaCore, 2026-09-06.** The net change was comment-only, no tags pointed
    into the range, so the experiment and its revert were squashed to one commit
    before pushing. That orphaned five *superproject* commits, which then had to
    be squashed as well -- repointing them was not an option, since they
    genuinely ran the reverted code.
  * **ClimaCoupler, 2026-09-09.** Also three experiment/revert pairs with an
    empty net diff, so equally tempting. But `exp/2026-09-08-quadrature-order-1`,
    `exp/2026-09-08-quadrature-order-2-isolated` and
    `exp/2026-09-09-order2-full-stack` point at the *intermediate* commits.
    Pushed in full.

The rule: check whether any tag's pointer lands inside the range before
rewriting it. If one does, push the history as-is.

## Never force a stage with `calkit run --force`

`calkit run <stage> --force` does not force that stage. It forces the stage and
everything upstream of it, so a one-second CPU stage re-runs the whole pipeline
--- on 2026-10-10 `calkit run build-experiment-index --force` submitted
`baseline-nsys` twice and cost two GPU reservations on a shared machine for a
stage that reads git tags and writes a CSV.

Force exactly one stage with DVC's own flag instead:

```sh
calkit dvc repro --single-item --force <stage>
```

`--single-item` is the part that matters: it runs the stage without its
dependencies.

### A stage run outside `calkit run` leaves no record that it ran

Both escape hatches drive DVC directly, and the stage-run record is written by
`calkit run`, not by DVC. So a stage repro'd this way updates `dvc.lock` with
nothing behind it, and `calkit check stage-runs` reports it as unrecorded from
then on. That check cannot tell this apart from the cases it exists to catch ---
it names "an edit or merge of dvc.lock" and "running it outside Calkit" in the
same breath.

`amip-baseline` is in that state and cannot be got out of it cheaply: its
record is still the 2026-11-22 run, while its lock entry has been the
2026-11-24 upstream-main pair since `68ee574` --- a repeat taken the way the
section below prescribes, with `CALKIT_FORCE=1 calkit dvc repro --single-item
--force`. The measurement is sound; the run happened and its log and outputs
are committed. What is missing is anything checkable saying so, and the only
way to supply it is two more GPU-hours.

Recording a run costs the run. Only `calkit run` writes a record, so prefer it
over the escape hatch whenever the stage's transitive closure is CPU-only ---
check the closure, not the stage's own `inputs`, per the two sections below.
For a stage with no upstream stages at all, `calkit run --force <stage>` is
bounded to that stage, which is the one case the rule above does not cost
anything. That is how `make-diffs` and `record-treatment` were recorded again
on 2026-11-30, taking the count from three to one.

What made the escape hatch the only option is worth knowing, because it was
invisible: an **env-var requirement declared on the project** is checked before
any stage runs, so one credential this project no longer holds made
`calkit run` exit on every one of its 29 stages, whichever was named. Declared
on the stage that reads it, an unmet requirement skips that stage and keeps its
outputs, and the rest of the pipeline runs. Scope a requirement to the stage
unless every stage genuinely needs it.

### Naming a CPU stage does not bound the run to the CPU

`calkit run <stage>` runs the stage's stale **dependencies** too, and for the
analysis stages here those dependencies are the GPU ones. On 2026-10-31
`calkit run summarize` --- chosen deliberately as the CPU-only alternative to
`calkit run` --- submitted `step-breakdown` and then `amip-mod`, because both
were stale on a submodule edit, and took about two hours of reservations on a
shared machine that nothing in the command named.

The tell is that a CPU stage takes longer than a CPU stage can take. There is no
output saying a GPU job was submitted until it has been.

Check the stale list before naming a stage: `calkit status` prints each stale
stage with its `modified inputs`, and any `clima`-environment stage in that list
is a GPU submission waiting for something downstream of it to be asked for. To
run one stage and nothing else, use DVC's own flag --- `calkit dvc repro
--single-item <stage>` --- which is the same escape hatch as for `--force` above
and for the same reason.

The accident was not costly in that case: both stages genuinely needed to re-run
against the arm being measured, and the AMIP pair they produced tested a
prediction the experiment had already written down. That is luck, not a defense.

Reading the stale list is not enough, and on 2026-10-31 it failed a second time
in the same session. `calkit run wall-clock-conversion-doc` --- a Markdown stage
whose own inputs are all committed snapshots --- submitted `amip-mod`. The stale
list was checked, `amip-mod` was in it, and it was dismissed because it is not an
input of the document. It is an input of an input: the document reads
`results/sypd-repeats.json`, which `record-sypd-repeat` builds from
`.calkit/scheduler/logs/amip-*.out`, and those logs are **declared outputs of the
AMIP stages**. The chain is three deep and invisible from either end.

So the check is on the transitive closure, not the stage's own `inputs`, and the
shape to recognize is this one: the scheduler logs are stage outputs, so
**anything that reads a file derived from a run's log depends on that run**.
`results/sypd-repeats.json` and `results/null-census.json` are both in that
category, which puts most of the analysis documents one hop from a GPU
submission. `calkit dvc repro --single-item <stage>` remains the way to run one
stage, and it is the right default for a Markdown stage whose values come from
committed snapshots --- but note it does **not** recompile the Markdown stages,
so a `calkit run` is still needed after editing a document's code block, and
that is exactly the command that reaches the chain above.

### Never wrap `calkit run` in a timeout

Twice on 2026-10-31: `timeout 540 calkit run summarize` and `timeout 900 calkit
run wall-clock-conversion-doc`, both killed mid-pass with exit 143. A pipeline
pass that submits a GPU stage takes as long as the model takes, which is tens of
minutes, and no useful timeout is shorter than that.

What survives the kill is worth knowing, because it is not symmetric. The SLURM
job does **not** die with the wrapper --- it was submitted to the scheduler, so
it keeps running and keeps writing its log, and a later `calkit run` finds it
finished and harvests it. What dies is calkit's bookkeeping: the pass stops
before the downstream stages, and `dvc.lock` and the scheduler log are left
mid-write. So the right response to a killed wrapper is to check `calkit sch q`
first and, if the job is still running, change nothing and wait --- the recovery
procedure below is for a cancelled *job*, and running it against a live one
would clobber the log the job is still appending to.

Run it in the background instead of timing it out, and poll the queue.

### A scheduler stage needs `CALKIT_FORCE=1` as well, or it measures nothing

`--force` makes DVC re-run the stage *command*, and for a SLURM stage that
command is a submission wrapper, not the model. It looks for its own previous
job first, finds a completed one whose deps and command are unchanged and whose
exit code was 0, and harvests that result instead of submitting:

```
Job 'amip-baseline' already left the queue; using its result
```

The stage then "succeeds" in seconds and `dvc.lock` updates, so nothing in the
output says the measurement did not happen. That is the failure mode to
recognize: a forced GPU stage that finishes before a GPU could have started.

The branch is guarded by `elif not os.environ.get("CALKIT_FORCE")` in calkit's
`cli/scheduler.py`, so set it in the environment for a re-measurement:

```sh
CALKIT_FORCE=1 calkit dvc repro --single-item --force <stage>
```

This is how an independent repeat of an AMIP pair is taken --- the two pairs in
`results/sypd-repeats.json` ran the same committed code, and the second needed
both flags. Note the ordering constraint: a repeat **deletes and rewrites** the
scheduler logs, which are the stage's declared outputs, so record the previous
pair with `scripts/record-sypd-repeat.py` and commit it *before* forcing the
next one.

The cleanup is worse than the waste, because the cancelled job takes the
pipeline with it. A GPU stage declares its scheduler log
(`.calkit/scheduler/logs/<stage>.out`) as an OUTPUT, and DVC deletes a stage's
outputs before running it, so cancelling mid-run leaves the log rewritten and
the real artifacts missing. The stage then reads as stale on its own output and
drags `summarize` and `compare-kernels` with it. To recover: restore the log
with `git checkout HEAD -- .calkit/scheduler/logs/<stage>.out`, restore
`dvc.lock` the same way if the forced run updated it, then `calkit dvc checkout`
to pull the artifacts back out of the cache --- and check nothing is running
first, because a second `calkit run` will delete them again.

That recovery only worked because the artifacts were still in the DVC cache.
`calkit dvc gc --workspace` had been run earlier in the same session, before the
measurement, which is why it was safe; running it after a force-cancel would
have destroyed a 6-hour measurement.

## A stage that reports git state must always run

`record-treatment` records submodule SHAs, refs and whether a tree was dirty.
DVC decides staleness from file contents, and committing a submodule changes no
content, so the stage was skipped as unchanged while exactly what it reports had
changed --- it kept reporting a stale SHA and a dirty tree that was no longer
dirty, and `reproducible` stayed false after the problem was fixed.

It now carries `always_run: true`. It is CPU-only and takes seconds.

The general rule: if a stage's output depends on something DVC cannot hash ---
git metadata, the wall clock, the machine --- declaring inputs will not keep it
honest, so make it always run.

## Commit before running anything meant for the record

`experiments.csv` advertises that any row can be reproduced with
`git checkout <commit> && git submodule update --init --recursive && calkit run`.
That restores the **committed** state. A run made against a dirty working tree
measured code that exists nowhere afterwards, so the recipe cannot reproduce it —
however good the numbers are.

`record-treatment.py` writes a top-level `reproducible` flag and `dirty_trees`
list into `results/treatment.json`, and the experiment index carries a
`reproducible` column: `yes`, `NO (dirty tree)`, or `unknown` for rows predating
that file. Non-reproducible rows are visible in the log rather than buried.

Only **submodule** dirtiness counts. The superproject is dirty during every run —
`record-treatment` executes mid-pipeline while results and logs are being
written — so counting it would flag every row and mean nothing.

Iterating dirty is fine and is what the normal loop does. Just commit the
submodule change before the run whose result you intend to tag. It is also worth
not editing a stage input while a run is in flight: it invalidates stages
mid-pass and forces a re-run for a change that may not even affect behavior.
