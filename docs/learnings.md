# What we have learned optimizing the AMIP GPU run

This is the long-form companion to the `questions` section of `calkit.yaml`.
That file is the entrypoint: it states each question, its answer, and the
evidence the answer rests on. This document holds the reasoning, the failed
attempts, and the measurements that are too long to live there.

Every number below came from a run in this repository. Where a result is a
single measurement rather than a reproduced one, it says so.

A script named in a closed section may no longer be on `main`: when a subject
closed, its stage and script were retired along with it. Each is still live at
the `meas/*` tag that measured it, which is where the reasoning here can be
re-run; `docs/archive/README.md` says how.

> **Figures belong in experiment documents, not here.** Numbers typed into this
> file cannot be checked, and the habit produced a published tag citing figures
> its own results file did not contain, and a headline launch-cost result that
> had to be withdrawn. New work goes in `docs/experiments/<slug>.md` --- a
> `kind: markdown` stage whose analysis block writes a results file and whose
> prose is injected from it, so it cannot drift. Copy
> `docs/experiments/TEMPLATE.md`. Sections here written before that convention
> still carry their numbers inline; treat those as historical, and check the
> date on the section. Where an experiment document exists, this file links to
> it rather than restating it.

> **A note on how this is wired up.** `calkit.yaml` points at this file with a
> question-level `explanation: docs/learnings.md`, not as an entry in the
> question's `evidence` list. That distinction is the point: evidence is data
> supporting a claim -- a figure, a table, a result key, each of them a pipeline
> output that can be regenerated and checked -- whereas this is an elaboration
> of the claim itself, hand-written prose that no stage produces. Filing it as
> evidence produced an entry whose explanation read "see this for the
> explanation", which is a good sign the model was wrong.
>
> No such field exists in Calkit today, so this is a proposed extension; Calkit
> tolerates the extra key locally. The two earlier attempts are recorded because
> the reasoning may be useful upstream: a `documents:` object list with
> `kind: document` evidence (rejected -- it forces a new object kind for every
> sort of file, and the nearest existing kind, `publications`, wrongly implies
> intent to publish), and evidence carrying a bare `path` with no `kind`
> (reasonable on its own merits, since the path already identifies the artifact
> and the kind is derivable, but it does not fix the evidence-versus-explanation
> confusion).
>
> **That rejection was wrong, and the reason is worth keeping (2026-10-27).**
> `kind: document` evidence exists in Calkit and is what the long-form
> per-question documents now use. What the objection missed is the condition
> Calkit attaches to it: a cited document must be *built by a pipeline stage*,
> or `calkit check questions` reports it as an error. That is precisely the
> evidence-versus-explanation line this note was reaching for. A document whose
> numbers are injected from the results files is data supporting the claim and
> goes stale with them; hand-written prose is not, which is why *this* file is
> still a question-level `explanation` rather than an evidence entry. The
> distinction is not the file type, it is whether a stage produces it.

## 1. How to read a result here

### Two different numbers are both called SYPD

- **The AMIP-stage figure** (`Info: SYPD:` in `amip-*.out`) is what
  `scripts/summarize.py` turns into `speedup_pct`, and it is the one that
  belongs in `experiments.csv`.
- **The nsys-stage figure** (`sypd ≈` progress callbacks) is instantaneous and
  runs far higher — 0.337 against 0.272 for the same baseline on 2026-08-24.

They are not comparable, and confusing them will make a treatment look like it
moved the baseline when it did not. `summarize.py` reports the nsys number
separately as `nsys_speedup_pct`; treat it as a leading indicator only.

### Three different numbers are all "the hot kernel's duration"

The same L1013 kernel is timed by three instruments, and they do not agree
because they are not measuring the same thing:

| number | source | what it is |
|---|---|---|
| **26.29 ms** | `results/top-kernels.csv` | nsys mean over the profiled AMIP run |
| **30.86 ms** | `results/ncu/*-details.csv` | Nsight Compute `Duration`, inflated by ncu's serialization and replay |
| **26.00 ms** | `results/launch-bounds/launch-bounds.toml` | the `launch-bounds-study` harness, 50 calls in its own process |

Never build a ratio out of two of them. Doing exactly that — dividing a scratch
total from one instrument by an ncu duration from another — is what produced the
understated 0.76% figure that §4 used to carry. Within a section, pick one
instrument and stay on it: §2's cost model is nsys throughout, §4's launch-bounds
comparisons are `launch-bounds.toml` throughout.

### A tight noise floor is not the same as sensitivity

Four null tests (byte-identical arms) landed at −0.43%, −0.09%, −0.06% and
+0.21%, so the metric is *repeatable* to a few tenths of a percent. That is a
statement about variance, not about what the metric can detect.

The launch-bounds experiment made this concrete: a **−2.11% reduction in total
CUDA kernel time**, reproduced across two runs, produced a SYPD change of
**−0.016%** — indistinguishable from zero. The measured window is short (1200 s
simulated, 40 steps) and dominated by first-call compilation, so a change that
only makes already-compiled kernels faster has little room to show. Roughly 88%
of a profiling job is host-side Julia JIT.

**Consequence:** a few percent of GPU kernel time is below this benchmark's
resolution. To move SYPD by 5% you need to remove *work*, not reschedule it.
The one historical change that did move it by that much — the CloudMicrophysics
register work, +15–17% — cut the hot kernel roughly in half.

### What each stage costs

| stage | typical elapsed |
|---|---|
| `*-ncu` | 1:21 – 1:39 |
| `*-nsys` | 0:44 – 0:53 |
| `amip-*` | 0:39 – 0:55 |

The two ncu stages are over half the pipeline's cluster time, so they are frozen
by default. nsys already reports registers per thread, and `launch-bounds-study`
records registers, occupancy target and spill growth directly. Unfreeze both ncu
stages *together* — otherwise the two arms describe different revisions — only
when a claim genuinely rests on measured spill traffic, stack frame,
achieved-versus-theoretical occupancy, or stall reasons.

## 2. What actually limits the flagship kernel

The hot kernel is the SGS-quadrature environment broadcast in
`ClimaAtmos/src/cache/microphysics_cache.jl`, about **16% of GPU time**.

### It is latency-bound, not any of the usual things

| | |
|---|---|
| registers / occupancy | 255 per thread, 12.4% achieved, "limited by the number of required registers" |
| pipes | ALU 27%, FMA 22%, XU 16% — nothing saturated |
| memory | DRAM 4.7%, L2 7%, L1 3.3% |
| dominant stall | fixed-latency execution dependency, 2.5 of 5.9 cycles (42%) |
| IPC | 1.34 of a possible 4 |

So the standard GPU playbook does not apply. Coalescing and layout are
irrelevant at 4.7% of DRAM peak; there are ~1.55M independent points, so it is
not parallelism-starved; and no pipe is near its roofline. Memory is the *idle*
resource and occupancy is the exhausted one — which is what makes tabulation
interesting and makes anything that adds spill traffic dangerous.

### 2a-i. SUPERSEDED 2026-09-03: the barrier no longer holds, and the cost is the broadcast

The subsection below was measured pre-fusion and its central claim — that the
`@noinline` barrier holds, so nine evaluations cost 9 registers more than one —
**is no longer true.** Re-measured with the rebased launch-bounds branch
(`pb/launch-bounds-v2`), on a harness that reproduces *both* real microphysics
kernels exactly:

| | pre-fusion | now |
|---|---|---|
| single-call (real L970, and layer D) | 246 | **153** → 12 warps/SM |
| nine-point (real L1013, and layer E) | 255 | **255** → 8 warps/SM |
| gap attributable to the quadrature | **9** | **102** |

The fusion cut the single-call path by 93 registers and the quadrature path by
none, which is why L970 crossed to 12 warps/SM and L1013 did not.

**And the 102 registers are the broadcast context, not the physics:**

| | registers |
|---|---|
| quadrature body, **scalar** kernel | **147** |
| quadrature form, **broadcast** (layer E) | **255** |
| direct form, **broadcast** (layer D) | 153 |
| CloudMicrophysics `LinearizedAverage` standalone | 116 |

Identical physics costs 147 standalone and 255 inside a broadcast. The broadcast
adds +108 for the quadrature form against +37 for the direct form — and layer B
rules out field count as the cause (7 fields = 32 registers, *fewer* than 3
fields at 40), so the three extra quadrature inputs are not it.

**Leading hypothesis: the quadrature loop is being unrolled in the broadcast
context.** `sum_over_quadrature_points` deliberately uses `for` loops rather than
`ntuple`, and its own comment gives the reason — "each loop iteration releases
registers from the previous one". ClimaCore compiles broadcasts with
`always_inline = true`. If LLVM unrolls the 3×3 loops there but not in the
scalar context, nine copies of the body go live simultaneously, which is the
right order of magnitude for +108.

**Not yet established**, and both matter before acting:

- ~~Whether layer E's 255 is a demand or the hardware *cap*.~~ **Settled: it is
  the cap.** `results/val-params-registers.toml` compiles the quadrature body
  and finds 255 registers with 760 bytes of spill, so the demand is well above
  255. See 4aa.
- Whether the loop is actually unrolled. This is inferred from a register count.
  `@device_code_llvm` on the scalar and broadcast contexts would settle it, and
  is cheap.

If it holds, the fix is local — an unroll barrier inside the quadrature loop —
and it is the whole remaining obstacle to the occupancy win ncu ranks at 69%
estimated speedup. It also moves the target off CloudMicrophysics: the physics
is already at 147.

### The 255 registers are one CloudMicrophysics evaluation (PRE-FUSION; see 2a-i)

The single-call updraft kernel (one evaluation per point, no quadrature) uses
**246 registers**. The nine-point quadrature kernel behind its `@noinline`
barrier uses **255**. The barrier is working, and the quadrature scaffolding
costs **9 registers**. On sm_80 the occupancy steps are 255 → 8 warps/SM,
168 → 12, 128 → 16, so nothing that saves 9 registers can change occupancy.

A caution on mechanism: `@noinline` does **not** "free the callee's registers."
Under the NVPTX ABI the kernel's register count is the maximum over its whole
call graph, so a non-inlined callee's frame still sets the allocation. That is
precisely why the kernel sits at 255 despite the barrier holding.

### A cost model for the kernel

The updraft kernel runs `n_substeps = 3`; each quadrature point runs
`n_substeps_quadrature = 2`. Normalizing the two measured times
(3.63 ms and 26.29 ms / 9 = 2.92 ms per point):

```
a + 3b = 3.63     →   b ≈ 0.70 ms per substep
a + 2b = 2.92         a ≈ 1.51 ms fixed, per evaluation
```

`a` is a bound: the environment path does *more* fixed work per point than the
updraft path (transform, `q_sat(T̂)`, condensate diagnosis), so `b > 0.70` and
`a < 1.51`. Two consequences:

- **Fixed cost is ~52% of the kernel** (9 × 1.51 ≈ 13.6 ms of 26.3 ms).
- **Removing a quadrature point saves ~2.9 ms — about 11% of the kernel** — and
  attacks both halves, whereas cutting substeps only reaches the other ~48%.

## 2b. The kernel population, and where the time actually goes

Per-kernel tables answer "which kernel is slowest". They cannot answer "are there
too many kernels", and that turns out to matter more. From
`results/kernel-population.json`, regenerated by the `kernel-population` stage
from the nsys SQLite exports:

| | baseline |
|---|---|
| launches | 31,140 over 10 steps = **3,114/step** |
| distinct kernels | **343** |
| **GPU idle** | **30.9%** of the profiled span |
| launches under 25 µs | **17,941 (57.6%)**, for **13.4%** of kernel time |

More than half of all launches are short enough that the ~7.5 µs of host time to
*issue* one is comparable to running it, and together they account for an eighth
of the work. Meanwhile the GPU idles nearly a third of the time, of which launch
issuing is roughly a third (3,114 × 7.5 µs ≈ 23 ms against ~73 ms idle per step).

That splits the waste in two, and only the first has been worked:

- the GPU is **busy but inefficient** — occupancy, registers, spilling;
- the GPU is **idle** — kernel count, launch overhead, host gaps.

Idle time converts to wall clock far more directly than kernel time does (see the
conversion factor in section 5), so kernel-*count* work may beat kernel-*time*
work even though its share of GPU time looks small. By subsystem, spectral
element operators are 1,310 launches and 5.8% of kernel time; generic broadcasts
and `copyto_foreach` are 4,050 launches and 18.7%.

### 2b-i. Most of that idle is the profiler, not the model (2026-09-01)

The paragraphs above treat GPU idle as an optimization target. **They are wrong,
and the correction matters more than the original claim.** Instrumenting
`scripts/run.jl` with per-step `Base.GC_Diff` and then attributing the idle
directly:

| candidate cause | verdict |
|---|---|
| Julia GC | **ruled out** — `gc_pauses = 0` on every profiled step, `alloc_MB` flat at 7.9 |
| kernel compilation / allocation / sync | **ruled out** — 1.3 ms of CUDA API time inside 326.9 ms of large-gap idle |
| OS calls (mmap, futex, I/O) | **ruled out** — 41.1 ms of 344.5 ms, 12%, mostly driver `ioctl` |
| **Nsight Systems itself** | **the leading contributor** |

The `PROFILER_OVERHEAD` table accounts for **137.8 ms of 663.8 ms of idle
(20.8%)** explicitly, and it has exactly one row per large gap. CPU sampling
inside those gaps is dominated by `libToolsInjection64.so` — 78 of 223 samples,
35%, plus `pthread_mutex_lock`/`unlock` that is very likely the same library's
internal locking. Julia frames appear at 3 samples each.

The mechanism is the tracing volume: **1,020,691 traced CUDA API calls against
31,180 kernel launches — 33 per launch.** Every one carries injection cost, and
only the buffer flushes land in `PROFILER_OVERHEAD`; the per-event cost is
smeared across the timeline and never attributed.

**Consequence: do not project an idle fraction measured under nsys onto the real
run.** The two windows are not even measuring the same thing — the nsys window
runs 222.2 ms/step while the unprofiled AMIP stage runs 297.6 ms/step, so the
profiled window is not a scaled version of the real one. Any "the GPU idles
31%, therefore fusion/launch-count work is worth X" argument built on the
numbers in §2b is unsupported. Kernel *times* from nsys remain trustworthy
(they are device-side measurements); the *gaps between them* are not a model of
the real run's host behavior.

The honest ground truth for wall-clock questions is the AMIP stage, and the one
calibration we have from it is the conversion ratio in §3a: −5.37% GPU kernel
time bought +1.87% SYPD.

**Compute idle from the union of kernel intervals, not from summed durations.**
An earlier hand analysis summed the per-kernel-name summary table, missed rows,
and concluded the GPU was ~50% idle when the timeline says ~31%. The union is
also the figure to hand anyone working on fusion: their change should move
launches and idle, not necessarily kernel time.

## 2c. Where the hot kernel's registers actually go

Measured by the `cm-registers` stage, which compiles each layer and reads its
register count rather than running a simulation. Two halves: CloudMicrophysics on
its own, and the ClimaCore broadcast it runs inside, on the real AMIP layout.

**Revision, because this stage is cheap and therefore not frozen.** The table
below is CloudMicrophysics.jl-mod at `68007fb10` with ClimaCore.jl-mod on
`pb/launch-bounds`. The broadcast half is read out of
`ClimaCoreCUDAExt.LAUNCH_BOUNDS_CACHE` and exists only on that branch — with
upstream ClimaCore the stage logs "ClimaCore lacks the launch-bounds record;
skipping the broadcast layers" and writes a *partial* file rather than failing.
A 2026-08-31 run with CloudMicrophysics 12 commits further along (`cbfc5954`)
and ClimaCore back on main produced exactly that: LinearizedAverage at 112
registers / 480 B local instead of 163 / 32 B, and no A–D rows. Two variables
moved at once, so it is a confounded measurement of a different revision pair,
not a correction to this one. Always check for the A–D keys before reading a
comparison out of `results/cm-registers.toml`.

| layer | registers | warps/SM |
|---|---|---|
| CM source terms only | 32 | 16 |
| CM + aggregate | 48 | 16 |
| CM one linearized implicit step | 58 | 16 |
| **CM full `LinearizedAverage`** (nsub 1/2/3) | **163** | 12 |
| ClimaCore bare broadcast, 3 fields in | 50 | 16 |
| ClimaCore broadcast, 7 fields in | 48 | 16 |
| **+ 4-field NamedTuple out** | **68** | 16 |
| **+ the microphysics call** | **255** (capped) | 8 |

Reading, in order of what it overturns:

**Field count is free.** Going from three input fields to seven costs −2
registers: reads stream through rather than being held. So none of the gap
between a standalone evaluation and the real kernel is field access, which is
what one would naturally assume it to be.

**The substep count is free.** 163 registers at `nsub` = 1, 2 and 3 alike, so
`microphysics_n_substeps_quadrature` buys accuracy at the cost of time but not of
occupancy.

**The framework costs 68 registers** — 48 for ClimaCore's broadcast and indexing
machinery, plus 20 to hold four output accumulators live. Worth noting the bare
broadcast floor of 48 exceeds CloudMicrophysics' entire source-terms layer at 32.

**But the physics still dominates: roughly 70/30.** The parts sum to 68 + 163 =
231 against an observed 255, and 255 is the hardware ceiling, so the true demand
is higher still — consistent with the real kernel's 2208-byte stack frame and 21%
spill overhead. An intermediate reading of this data, that the register problem
was mostly framework rather than physics, was wrong: it came from differencing
246 − 163 = 83 before the framework had been measured directly.

**Consequence.** Reaching 168 registers, the next occupancy step, means cutting
roughly 63 from a demand of at least 231. Neither lever is obviously enough
alone, but they are additive: trim the 20-register NamedTuple output *and* bring
CloudMicrophysics from 163 toward ~120, and the kernel crosses into 12 warps/SM,
at which point the launch-bounds mechanism converts it with no further work. That
is the same superadditive structure `experiments.csv` recorded for `cm-and-core`.

**Method note.** Pass parameter structs as kernel *arguments*. As `const`
globals the compiler folds their fields and reports 101 instead of 163 for the
full evaluation — understating pressure by 62 registers, enough to invert a
conclusion.

## 3. What has worked

| change | effect | notes |
|---|---|---|
| CloudMicrophysics register/spill work | ~5% SYPD alone | removes spilling in the hot kernel |
| ClimaCore automatic register cap | ~0.1% alone, ~9% combined | needs CM's headroom first; **superadditive** |
| Clear-air early-out (ClimaAtmos) | +1.79% SYPD, kernel −21.5% | skips clear, subsaturated, precipitation-free quadrature points |
| Launch bounds (ClimaCore) | kernel −2.11%, **SYPD null** | `exp/2026-08-24-launch-bounds`; accepts 9 of 13 candidates, wins −22.4% on L970, correctly rejects L1013. See §4 and §6.5 |
| **Source-term/linearize fusion (CloudMicrophysics)** | **+1.87% SYPD**, kernel −5.37%, L1013 −27.2% | `exp/2026-09-01-cm-fuse`, CM `pb/1m-spill-fuse`. Combined with the `sd` rematerialization already on `pb/1m-spill`. See §3a |

### 3a. The fusion result, and the two things it overturned

`pb/1m-spill-fuse` (CM `2d583673`) folds each 1M source term into the
linearization accumulators at its point of computation instead of materializing
all eighteen first — bit-for-bit, since each accumulator still receives its
contributions in `_linearize`'s order. Measured against a baseline whose
ClimaAtmos and ClimaCore are byte-identical, so the delta is CloudMicrophysics
alone:

| | baseline | mod | Δ |
|---|---|---|---|
| AMIP SYPD | 0.27079 | 0.27596 | **+1.87%** |
| total GPU kernel time | 1685.0 ms | 1594.4 ms | −5.37% |
| hot kernel L1013 | 279.2 ms | 203.4 ms | **−27.2%** |
| updraft kernel L970 | 37.6 ms | 26.3 ms | −30.2% |
| launches | 31,180 | 31,180 | 0.00% |

Every other top-ten kernel moved by ≤0.11% and the launch count is identical to
the unit, so the isolation is clean.

**The nsys screen was sign-wrong, not merely noisy.** Its estimated SYPD read
the mod arm as 3–4% *slower* (0.3579/0.3650 against 0.3738/0.3737), and
`nsys_speedup_pct` recorded −1.12% against the AMIP stage's +1.87%. The process
in `AGENTS.md` — profile with `mod-nsys`, and only continue to the full pipeline
if `estimated_sypd` is significantly higher — would have discarded this change.
§1 called that figure a leading indicator; it is now demonstrated that it can
invert on a real effect. **Do not use it as a stop rule.** Its value is
diagnostic (per-kernel times, launch counts), not directional.

**Standalone register counts do not predict the real kernel.** The
`cm-registers` stage measures a `LinearizedAverage` compiled on its own. With
the fusion it reports **116 registers / 536 B local**, *worse* than the 112 /
480 without it — while the real kernel got 27% faster. The reason is that the
standalone layer is a small function where the allocator has room, whereas the
fusion's benefit is specifically about liveness at the source-terms/linearize
boundary inside a 255-register kernel carrying nine quadrature points. Use
`cm-registers` to decompose *where* registers go, not to predict whether a
change will help.

**And the conversion ratio is the reusable number.** −5.37% GPU kernel time
bought +1.87% SYPD: about 35% pass-through. Launch bounds got −2.11% → −0.016%,
essentially zero. The difference is that this removed *work* rather than
rescheduling it, which is what §1 predicted would be required. Use ~1/3
pass-through as the estimator for a work-removing change, and ~0 for a
rescheduling one.

### 3b. Re-measured on the updated stack (2026-09-02), and it is additive

The dependency update (§3c) moved both arms, so the numbers above describe the
old stack. Re-run with everything at upstream main:

| | baseline | mod | fusion |
|---|---|---|---|
| AMIP SYPD | 0.28312 | 0.28874 | **+1.95%** |
| GPU kernel time | 1520.2 ms | 1424.8 ms | **−6.28%** |
| hot kernel L1013 | 279.2 ms | 199.3 ms | **−28.6%** |
| launches | 31,180 | 31,180 | 0.00% |

Everything else in the top six moved by ≤0.7%, both arms report 357 distinct
kernels with zero name mismatches, and launch counts are identical to the unit —
so the arm comparison is sound on this stack even though it is *not* sound
across the update (see §3c).

**A prediction that was wrong, and why.** Before the run I expected the fusion to
come in *below* +1.87%, reasoning that ClimaCore PR 2606 had removed ~170 ms of
kernel time from the denominator. It came in slightly higher. The error was
treating total kernel time as the denominator for SYPD: 2606's gains are largely
device allocations and Cartesian index arithmetic, which do not sit on the
microphysics kernel's critical path. The fusion's saving held at ~80 ms in
absolute terms — the baseline arm's L1013 is 279.2 ms on *both* stacks — so its
share rose as the total fell. **The two changes are independent and additive**,
which is the more useful conclusion than either number.

**Two samples for the conversion ratio now**, rather than one: −5.37% → +1.87%
(35%) and −6.28% → +1.95% (31%). Roughly a third of GPU kernel time reaching
SYPD is a defensible estimator for a work-removing change.

### The mechanism, finally measured: the fusion removes the spill entirely

Both ncu stages refreshed together on the current stack (2026-09-03), the first
ncu data describing the post-fusion, post-2606 kernel:

| L1013 | baseline | mod |
|---|---|---|
| registers per thread | 255 | 255 |
| **local memory spill overhead** | **32.92%** | **0%** |
| stack frame | 2,272 B | 2,048 B |
| achieved occupancy | 12.39% | 12.40% |

Both arms sit at the 255-register cap, at the same occupancy. **nsys therefore
shows nothing changed** — it reports registers per thread and not spilling — so
the entire mechanism behind the −28.6% is invisible in `top-kernels.csv` and
appears only here. The baseline spills a third of its memory traffic; the fused
version spills none.

This retires two open items:

- **"Does the fused L1013 still spill?"** No. The 2208-byte stack frame and 21%
  spill overhead recorded in §2 were properties of the *pre-fusion* kernel.
- **"Is the hot kernel memory-bound?"** It never was on *global* memory — DRAM
  at 4.7% — but it did carry heavy *local* traffic, and ncu's own memory
  recommendations were all about local loads and stores (0.9 of 32 bytes
  utilized per sector). That traffic is gone, and it was removed by cutting
  register pressure rather than by any memory optimization. Spill is downstream
  of registers; there is no separate memory lever here.

Note the shape of the win: occupancy is *unchanged* at 12.4%. The kernel got
28.6% faster without gaining a single warp. Occupancy was never the only thing
the register pressure was costing.

## 3c. The upstream update is worth +4.36% on its own (2026-09-02)

Prompted by the nightly showing ~4%. Updated ClimaCore (24 commits), ClimaAtmos
(2), ClimaCoupler (63) in both arms, and merged main into CloudMicrophysics
`pb/1m-spill-fuse`.

| | SYPD |
|---|---|
| old baseline | 0.27079 |
| **new baseline** | **0.28312** |
| new mod (with fusion) | 0.28874 |

**This is the baseline moving, not a result of ours.** Upstream `main` is the
floor we build on and it changes continuously; a +4.36% baseline improvement
belongs to whoever wrote PR 2606. Our contribution is only ever the mod-vs-
baseline delta at a given revision, which is what `speedup_pct` measures and
what `experiments.csv` records. Do not add the two together and report a
cumulative figure — that silently claims upstream's work.

Absolute SYPD is still the right KPI for "how fast is the flagship model", and
`baseline_sypd` in `experiments.csv` is the column that shows when the floor
moved (0.26969 → 0.27079 → 0.28312). Keep the two questions separate: *what did
we contribute* is the delta; *how fast is it now* is the absolute.

The mechanism is ClimaCore **PR 2606**, and it is visible directly in the
profile: the CUDA.jl Cartesian broadcast path collapsed from ~168 ms in the
top ten alone to **one kernel kind, 30 launches, 0.4 ms**. Those broadcasts now
take ClimaCore's flattened linear-indexing path. Launch count did not change, so
nothing was merged — the same kernels got faster.

**PR 2598 no longer crashes AMIP.** `docs/misc/climacore-pr2598-report.md`
recorded a device-side `error_mismatched_spaces` on the first tendency
evaluation; on merged main all runs complete with zero errors. That report is
resolved.

### Per-kernel rows are not comparable across this update

Work moved *between* kernels: broadcasts that were separate unnamed Cartesian
kernels are now attributed to the enclosing NVTX-named kernel. So several
kernels appear to have roughly doubled —
`prep_hyperdiffusion_tendency` 19.5 → 38.8 ms, `apply_hyperdiffusion_tendency`
19.3 → 35.5, `horizontal_tracer_advection_tendency` 29.5 → 47.1 — and have not.
Launch counts identical to the unit rule out kernels being merged. Compare
**totals** across the update, and per-kernel rows only *within* a stack.

The superadditivity is the important pattern: the register cap was worth nothing
on its own because the kernel already spilled at its natural register count, and
worth a great deal once CloudMicrophysics had created headroom. Expect
occupancy-side and work-side changes to multiply, not add.

Launch bounds belongs in this table rather than the next one, and the distinction
is worth stating plainly because it has been misread once already: what §4
records as a failure is *forcing the annotation onto L1013*, which the shipped
guard refuses to do. The mechanism itself does what it was built to do — it just
has little to convert until CloudMicrophysics frees registers, so its measured
end-to-end effect today is a null rather than a loss.

## 4. What has not worked, and why

Recorded at least as carefully as the successes, because each one closes a
direction that otherwise looks attractive from the profile.

**Per-kernel L1 carveout** — −25.5% SYPD, +47.6% GPU time. A device-wide
per-kernel change that regressed everything.

**Register cap with a 1024-byte spill budget** — drove the hot kernel to 64
registers, −5.51% SYPD. A hard `maxregs` cap makes ptxas spill whatever does not
fit; below about 168 registers the spill costs more than the occupancy buys.

**GPUCompiler's on-disk kernel cache** — a no-op in this stack. The preference is
honoured (`disk_cache_enabled()` returns true) but compiling a kernel leaves 0
files in `disk_cache_path()`. Irrelevant anyway, since the cost is host-side JIT.

**AMIPWarmup (PrecompileTools)** — made the job 5.1% *slower*, with the penalty
landing in `CoupledSimulation`, the phase it targeted. It works in isolation
(grid build 45.4 → 32.4 s) but ~21 s of provable saving is ~1% of a 1836 s job,
so the ceiling was inside the noise before the package was written. Doing that
arithmetic first would have been cheaper than the experiment.

**Forcing launch bounds on the hot kernel** — *(SUPERSEDED 2026-09-04: this was
measured on a kernel spilling 21% at its natural register count, with no slack
to reschedule away. The fusion created the slack, and the same mechanism is now
accepted and worth −19.4% on the kernel. See §4a. The measurement below stands
as recorded; the conclusion drawn from it does not generalise.)* ptxas *can*
reach 168 registers and 12 warps/SM, but it costs +344 bytes of spill per thread
and the kernel runs **31.33 ms against 26.00 ms, 20.5% slower**
(`unguarded.kernels.L1013.mean_ms` against `off.kernels.L1013.mean_ms`).
Occupancy on this kernel is not reachable by codegen alone. The spill-growth
guard that rejects it is load-bearing: without it the change is net negative,
since the hot kernel is 16% of GPU time against the 2.3% of the kernel that
benefits.

Note that it is the *guard* that declines, not the kernel that fails. Of the two
rejection conditions in `uncached_launch_bounds`, the occupancy check passes —
the recorded decision has `bounded_regs = 168`, `bounded_warps = 12`,
`target_warps = 12` — and it is the spill check that fires, 344 bytes against a
256-byte budget. Saying the kernel "cannot reach 12 warps/SM" gets the mechanism
backwards and has already misled one reading of this file.

The reason it cannot afford the trade is that it had no slack left. ptxas can
meet a register target by rematerializing and rescheduling (nearly free) or by
spilling (costly), and prefers the first; L1013's demand is at least 231
registers, it is already pinned at the 255 ceiling, and it is already spilling
(2208-byte stack frame, 21.15% spill request overhead), so the whole reduction
comes out as new spill. The decision table shows that as a gradient — how far
above 168 a kernel starts predicts what reaching it costs:

| unbounded registers | spill growth | annotated |
|---|---|---|
| 255, 255, 255, 254 | 384, 344, 344, 336 B | **no** |
| 254, 234 | 192, 240 B | yes |
| 246 | 88 B | yes |
| 214, 202 | 56, 32 B | yes |
| 201, 196, 187, 173 | **0 B** | yes |

Everything starting at 201 or below reaches 12 warps/SM for free. All four
rejections are at 254–255, and the hot kernel is the worst case in the run. The
mechanism works best exactly where it matters least, which is why the treatment
nets out at −2.11% kernel time and a SYPD null. It also sharpens §6 item 5: if
one CloudMicrophysics evaluation brought the kernel's natural demand to ~200, it
would land in the free-of-charge band and convert with no spill at all.

**Point-level early-outs underdeliver because of warp divergence.** A warp
covers 32 grid points and pays for the slowest of them, so a per-point skip only
helps when the skippable points are spatially clustered. Measured on an AMIP
state, 77.7% of cells need no microphysics at all — no condensate at any
quadrature point, no precipitation — yet the clear-air early-out built on exactly
that condition won 21.5% of the kernel, not 77.7%. If skippable points were
scattered, `0.777^32` ≈ 0.02%, so essentially no warp would skip; the 21.5% is
what partial clustering by altitude and region recovers.

The corollary is that a criterion firing on a *small* fraction can be worth far
more than one firing on a large fraction. At the 0.3% of cells that straddle
saturation, `0.997^32` ≈ 91%, so nine warps in ten take the cheap path and
divergence stops being the obstacle. Always convert a "fraction of points"
estimate into a per-warp probability before believing it.

**Splitting the quadrature into per-point kernels** — dead, but not for the
reasons usually given. Launch overhead is negligible (9 extra launches × 10 calls
× ~7 µs ≈ 0.63 ms) and so is the extra field traffic (~1.1 GB/call ≈ 0.9 ms
against DRAM at 4.7% of peak). It fails because each split kernel still contains
one full CloudMicrophysics evaluation at ~246 registers, so every one of them
runs at the same 8 warps/SM.

**Fusing the environment scratch fields back into one point body** — the five
scratch kernels total **219 µs against the hot kernel's 26.00 ms, 0.84%**, and
all seven materialization kernels (those five plus `ᶜλ⁰` and `ᶜmu_S⁰`) total
277 µs, 1.07%. Fusing them would raise the hot kernel's register pressure to
save that. `foreach_point` is what the `@.` broadcast already lowers to, so
writing it explicitly changes syntax, not codegen. Both figures are
`off.kernels.*.mean_ms` from `launch-bounds.toml`, so numerator and denominator
come from the same instrument; an earlier version of this entry divided a
scratch total by the *ncu* duration of L1013 (30.86 ms) and understated the
share.

**Unrolling the quadrature loop** — the comment in `sum_over_quadrature_points`
saying loops beat `ntuple` for register reuse is still correct. Sweeping a
synthetic evaluator across register regimes:

| working set | loops | unrolled | |
|---|---|---|---|
| 78 regs | 64 B local, 0.742 ms | 80 regs, 144 B, 0.745 ms | tied |
| 193 regs | 64 B, 2.364 ms | 202 regs, 144 B, 2.616 ms | **unrolled 10.7% slower** |
| 255 regs | 1736 B, 28.161 ms | 255 regs, 1808 B, 27.972 ms | tied, both saturated |

Unrolling is never faster and *increases* local memory by a constant 80 bytes —
the opposite of the usual advice that dynamic indexing forces local memory and
unrolling fixes it. The diagnosis is right; the remedy is backwards.

**Fast math** — not tested, deliberately. It is Nsight Compute's own top
recommendation for this kernel's dominant stall and would attack both the
transcendental latency chains and the non-fused FP32 instructions. It is rejected
on **reproducibility** grounds, not performance grounds. Recorded here so it is
not rediscovered from the profile and re-proposed.

Also excluded by measurement: there is **no Float64** in this kernel (0% of FP64
peak, no `dfma` instructions), so the common "hidden Float64 promotion" diagnosis
does not apply. And parameter structs are not the driver — the updraft kernel
passes the same `cmp, thp` and sits 9 registers *lower*.

## 4a. Occupancy was not a dead end — it was waiting for headroom (2026-09-04)

§4 concluded that "occupancy is a dead end for the hot kernel itself." That was
correct on its evidence and is now false. The mechanism is unchanged; the kernel
underneath it changed.

| | pre-fusion | post-fusion |
|---|---|---|
| registers asked of ptxas | 168 | 168 |
| **spill growth to get there** | **+344 B** | **+48 B** |
| guard verdict (256 B budget) | rejected | **accepted** |
| measured effect | 20.5% *slower* | **19.4% faster** |

Measured end to end, with the mechanism on ClimaCore `pb/launch-bounds-v2`
(PR 2601 rebased onto the current base) and the fusion on CloudMicrophysics
`pb/1m-spill-fuse`:

| | SYPD | L1013 | registers | total kernel time |
|---|---|---|---|---|
| baseline | 0.28312 | 279.2 ms | 255 | 1520.2 ms |
| + fusion | 0.28874 (+1.95%) | 199.3 ms (−28.6%) | 255 | 1424.8 ms |
| **+ both** | **0.29056 (+2.56%)** | **160.7 ms (−42.4%)** | **168** | **1382.4 ms (−9.06%)** |

Launch bounds contributes **+0.63% SYPD** and **−19.4%** on the hot kernel on
top of the fusion. Every other top-five kernel moved by ≤0.14%, and nsys
confirms the mechanism fired in the real run: L1013 compiles at 168 registers in
the mod arm against 255 in baseline. **8 → 12 warps/SM on the largest kernel in
the run**, bought for 48 bytes of spill.

### The pattern this is the third instance of

| pair | alone | alone | together |
|---|---|---|---|
| CM register work + ClimaCore register cap | +1.107% | +0.433% | +2.372% |
| CM fusion + ClimaCore launch bounds | +1.95% | +0.433%¹ | **+2.56%** |

¹ the launch-bounds mechanism's own standalone measurement, from
`exp/2026-08-24-launch-bounds`, where it had no substrate and returned a SYPD
null.

Occupancy machinery converts register headroom; it cannot create it. Work
removal creates headroom but does not by itself convert it into warps. **Neither
is worth much alone and the pair is worth more than the sum** — three times now.
Expect it, and do not judge an occupancy-side change by its standalone number.

### And it nearly got thrown away

On 2026-09-01 the recommendation here was to close PR 2601: its payoff was
conditional on CloudMicrophysics work that did not exist, the target looked like
~100 registers, and it was worth −2.11% kernel time with a SYPD null on its own.
That reasoning was sound on the evidence available. The fusion invalidated the
evidence two days later by moving the target to a reachable place. The branch
survived only because the tag `exp/2026-08-24-launch-bounds` and the branch
itself were preserved rather than deleted — which is the argument for keeping
dead-end branches around rather than for the analysis that declared it dead.

**ncu's 69%-estimated-speedup figure for occupancy remains a poor estimator.**
The prediction made before this run — that it was optimistic, because the kernel
is latency-bound on execution dependencies rather than occupancy-starved, and
that the real gain would be "real but smaller" — held. −19.4% is real but
smaller.

## 4b. What the refreshed ncu reports actually show (2026-09-05)

The ncu pair was refreshed after the 16-warp step landed, because the table on
record still described the pre-launch-bounds mod arm. Only `mod-ncu` re-ran:
DVC found `baseline-ncu` up to date, correctly — the baseline arm has not
changed since its 2026-09-03 export, which was already post-dep-update. A
skipped baseline is not the mismatch AGENTS.md warns about; that one was two
arms from *different* project states. Here the baseline state is the same one,
and the skip is DVC saying so.

| | baseline | mod (128 reg / 16 warps) |
|---|---|---|
| duration | 31.70 ms | **11.38 ms** |
| registers | 255 | **128** |
| achieved occupancy | 12.39% | **24.60%** |
| SM throughput | 31.01% | **43.88%** |
| IPC | 1.27 | **1.79** |
| spill requests | 37,538,807 | **15,654,128** |
| spill overhead | 32.92% | **12.81%** |
| block size | 256 | **512** |

### The spill went down, not up

This was recorded backwards while the change was being made: the 16-warp target
was described as "reintroducing 208 bytes of spill," and §4a's budget table
frames spill growth as the cost paid for occupancy. On the real kernel, forcing
128 registers **halves** spill traffic against baseline — 37.5M requests to
15.7M, 32.92% to 12.81% overhead.

Both statements are true and they are about different baselines. `spill_growth`
in the guard is measured against the *unbounded* compile of the same kernel,
which is the right quantity for the guard's decision. It is not the quantity
that predicts the measured result, because the unbounded compile of the fused
kernel is not what the arm is being compared against. **When reporting a spill
number, say which compile it is relative to** — the guard's budget and the
profiler's overhead are not the same axis, and reading one as the other is what
produced the wrong description here.

### Part of the conversion anomaly is block size

The unexplained item from §3b — the mod arm gained SYPD out of proportion to its
summed kernel time — has a partial mechanism now. Block size went 256 → 512, so
each block covers twice the work and the grid-stride loop runs half as many
iterations. IPC rose 1.27 → 1.79 and SM throughput 31% → 44%: the kernel is not
merely holding more warps resident, it is *issuing* substantially better.
Summed kernel duration understates this, because part of the gain lands in how
work is scheduled rather than in any single kernel's wall time. This narrows the
anomaly; it does not close it, and the mechanism is inferred from the counters
rather than demonstrated.

### The next occupancy step does not exist

ncu still ranks occupancy first, at 55% estimated (down from 69%), on the same
grounds: 4.00 of 16 warps per scheduler, register-limited. The obvious read is
to take one more step. The register sweep says there is no step to take —
ptxas goes from 128 registers (16 warps) directly to 80 (24 warps), with nothing
between, and the hot kernel pays **+392 B** of spill growth to get there against
a 256 B budget. The nearest measured point on that axis, +344 B pre-fusion at 12
warps, ran **20.5% slower**.

So the register lever is not exhausted because occupancy saturated. It is
exhausted because the granularity of the next step overshoots. That is a
different claim and it fails differently: it would come back if the kernel body
shrank enough to reach 80 registers without the spill.

### Measured, not extrapolated (2026-09-06)

Raising `LAUNCH_BOUNDS_SPILL_BUDGET` to 512 lets the 24-warp target through, so
the step could be priced rather than argued about. Under nsys, over 10 launches
each:

| | L1013 total | per launch |
|---|---|---|
| 16 warps / 128 reg | 150.3 ms | 15.03 ms |
| 24 warps / 80 reg | **177.9 ms** | 17.79 ms |

**18.4% slower**, against the 20.5% the +344 B case lost pre-fusion. Reverted.
The 256 B budget now has a rejection on either side of its single acceptance,
and the two rejections cost almost the same amount — the budget is not a
conservative guess that happens to work, it is tracking something real.

Re-running the 16-warp build afterwards to restore `results/nsys/mod.sqlite`
produced an unplanned replicate: **15.07 ms** against the original 15.03 ms,
**0.31% apart**.

**That 0.31% was over-read, and this note originally over-read it.** It is one
pair. A second pair, taken on the evaluator build (§4d), came back **2.08%**
apart — 137.21 vs 140.10 ms. A repeat spread estimated from a single pair is not
a repeat spread; it is one draw from a distribution whose width is unknown. Treat
the instrument as good to a couple of percent on this kernel until there are
enough repeats to say otherwise. The 24-warp effect is large enough (+18.4%) to
survive that revision comfortably; it is still a sharper instrument than
full-AMIP SYPD, because it counts one kernel rather than a whole run's wall
time, but not by the order of magnitude first claimed. Prefer it for
kernel-local questions; it cannot answer whole-run ones, since it is blind to
everything that is not that kernel.

**A warning about the wrong number, because it nearly got reported as a win.**
The same run's `sypd ≈` lines read 0.4104 against the 16-warp run's 0.3784 —
apparently +8.5%. They are the progress logger's *running average* at coupler
steps 8 and 12 of a 10-step profiled run, so they carry JIT and profiler warmup
and are not the pipeline's `estimated_sypd`. When a proxy and a direct
measurement of the changed kernel disagree by 27 points in opposite directions,
the proxy is what is broken. Grepping a log for `sypd` will find these lines
first; they are not the metric.

## 4c. 80 registers is unreachable, and why the ladder says so (2026-09-06)

§4b closed on the idea that the 24-warp step "would come back if the kernel body
shrank enough to reach 80 registers without the spill", and named
CloudMicrophysics work removal as the way there. The register ladder already
measured says that is impossible, and it is worth stating plainly so nobody
spends a week on it.

| layer | registers | what it contains |
|---|---|---|
| B | 32 | 7 fields in, one scalar out |
| **C** | **64** | 7 fields in, NamedTuple out — **framework only, zero physics** |
| D | 153 | + the full non-quadrature microphysics |
| F | 193 | + quadrature machinery, 1 point |
| G | 215 | 4 points |
| E | 255 | 9 points |

**Layer C is the floor: 64 registers before a single line of physics runs.** An
80-register budget leaves 16 registers for all of microphysics, and the "source
terms only" layer alone is 44. Deleting the entire quadrature would land at 153.
There is no amount of CloudMicrophysics work removal that reaches 80, because
the thing standing in the way is not microphysics.

Note also B → C: **+32 registers for returning a 4-field NamedTuple instead of a
scalar.** That is half the framework floor, spent on output layout rather than
on any computation, and it is a ClimaCore question rather than a
CloudMicrophysics one. It is the only visible lever on the floor itself.

### The leak that is worth chasing instead

The same ladder shows something that should not be there. `Microphysics1MEvaluator`
carries a `@noinline` barrier precisely so that `sum_over_quadrature_points`
reuses registers across points, and the loop is hand-written (rather than
`ntuple`) for the same reason. If the barrier held, F, G and E would be equal.

    1 point   193
    4 points  215      +22
    9 points  255      +62      ~7.75 registers per extra point

**The barrier leaks, and the leak scales with point count.** That is the gap
between 255 and ~193, and closing it is worth real time even though it does not
reach 80: at the shipped 128-register bound, spill growth is 208 B at 255
unbounded but only 88 B at 193 (layer F), and spill is currently 12.81% of the
kernel's memory traffic.

So the target to chase is **not a lower register bound — it is a lower unbounded
register count, which buys less spill at the bound we already have.** Those are
different objectives and the ladder distinguishes them; conflating them is what
produced the 80-register goal in the first place.

### Attempt 1: it is not transform hoisting (rejected)

The first hypothesis for the leak was that `GaussianPhysicalPointTransform` is
small enough to inline, so LLVM computes all nine `(T_hat, q_hat)` pairs up
front and keeps eighteen values live across the barrier — which would scale with
point count exactly as observed. Marking the transform `@noinline` so each point
is transformed at its point of use:

| layer | before | after |
|---|---|---|
| D (no quadrature) | 153 | 153 |
| F (1 point) | 193 | 195 |
| G (4 points) | 215 | 216 |
| E (9 points) | **255** | **255** |

**No effect on registers.** Spill growth at the 128-register bound moved 208 →
192 B, which is not nothing but is not the mechanism either. Reverted — it added
an ABI cost for no register gain. The transform is not what is being kept alive.

### Attempt 2: it is not loop unrolling either (rejected)

Second hypothesis: with `N` a compile-time constant the loops fully unroll into
N² call sites, so the `@noinline` on the evaluator never produces a single
reusable call frame. Two tries:

- **`@noinline _opaque_trip_count(n) = n`** — changed *nothing*, to the byte.
  The reason is worth keeping: **`@noinline` blocks inlining, not constant
  propagation.** Julia's constprop runs independently and folded the identity
  straight back to `3`, so the loop still unrolled. A `@noinline` identity is
  not an optimization barrier.
- **`Base.compilerbarrier(:const, N)`** — the primitive that *does* block
  constprop. Registers: D unchanged, F unchanged, E unchanged at 255, G
  215 → 185.

That last number looks like a win and is not one, which is the real lesson here.

### The instrument was hiding the answer

`spill_growth_bytes` is a *difference* between the bounded and unbounded
compiles, and it was the only local-memory number recorded. A difference cannot
tell "demand fell" from "both compiles moved together", and a kernel pinned at
the 255-register hard cap reports 255 whatever its true demand — so neither
recorded quantity could answer whether a change did anything. Added absolute
`unbounded_local_bytes` / `bounded_local_bytes` to the launch-bounds decision
record. With those visible, barrier on vs off:

| layer | registers | unbounded local | bounded local |
|---|---|---|---|
| D | 153 → 153 | 1096 → 1096 | 1160 → 1160 |
| F (1 pt) | 193 → 193 | 592 → 592 | 680 → 680 |
| G (4 pt) | 215 → **185** | 640 → 640 | 816 → 816 |
| E (9 pt) | 255 → 255 | 1864 → 1864 | 2072 → 2072 |

**Every footprint is identical.** G's 30-register "improvement" is the compiler
choosing a different register/spill split at exactly the same total cost. The
barrier does nothing; it only moved where the compiler wrote the number down.
Reverted.

### What the absolute numbers say instead

| layer | unbounded local memory |
|---|---|
| F: 1 point | 592 B |
| G: 4 points | 640 B |
| E: 9 points | **1864 B** |

**The 9-point kernel spills 1864 bytes before launch bounds are applied at all.**
The 208 B of growth that the spill budget adjudicates — the number §4a and §4b
are built around — is an 11% increment on a kernel already deep in local memory.

This reframes the register story. Going 1 → 9 points does not mainly cost
registers (they are capped, so they cannot show it); it costs **+1272 bytes of
spill**. Reasoning about this kernel in registers was measuring the cap rather
than the demand, and the three failed attempts above are what that error looks
like from the inside: each targeted register pressure, and register pressure was
never the free variable.

## 4d. The evaluator payload, and what it does not buy (2026-09-06)

§4c ended by naming the evaluator's live state as the lead worth chasing. It was
the right lead and it produced the largest kernel-level win in the project, but
it does not do the thing it looked like it might.

`Microphysics1MEvaluator` stored `mp` and `tps` as fields, making it 472 B of
which **432 B was those two parameter structs** — identical for every cell and
every quadrature point. A struct built per cell is an alloca the ABI writes to
local memory before each `@noinline` call; the same values passed as arguments
stay in `.param` space and are read field-by-field. Threading them through
`sum_over_quadrature_points` as a defaulted `extra` tuple:

| | before | after |
|---|---|---|
| `sizeof(Microphysics1MEvaluator)` | 472 B | **40 B** |
| unbounded registers | 255 *(at the cap)* | **184** |
| unbounded local memory | 1864 B | **1432 B** |
| bounded local memory (shipped) | 2072 B | **1648 B** |
| L1013, 10 launches | 150.3 / 150.7 ms | **137.2 / 140.1 ms (−7.9%)** |

The −432 B is *exactly* `sizeof(mp) + sizeof(tps)`, which is what makes this
mechanism measured rather than inferred. Verified bit-for-bit: 400 randomized
states × 4 tendencies, identical bit patterns.

### The kernel win does not reach SYPD, and never could

Measured end to end over two runs: **3.78% and 4.52%, mean 4.15%** — against
4.25/4.36/4.10%, mean **4.24%**, for fusion+bounds@16 *without* this change.
The two ranges overlap and the difference is not resolvable.

Note the second sample also widens the SYPD noise picture: these two runs are
0.78% apart, against the 0.27% spread of the three-run set above and the 0.43%
"floor" quoted throughout this document. Like the kernel-level spread in §4b,
that floor is an estimate from few repeats and should be treated as a lower
bound on the true variability, not a constant.

The arithmetic was available before the run and should have been done first:
L1013 is now **10.1% of GPU time**, so −8.8% on it is ~0.95% of kernel time and
**~0.3% SYPD** at the ~⅓ pass-through this project keeps measuring. That is
below the noise floor by construction. **A kernel-level win on a kernel that is
10% of the budget cannot be validated by a whole-model measurement** — check the
share before spending 45 minutes of cluster time on the confirmation.

### It does not remove the need for the ClimaCore work

The tempting inference from 255 → 184 was that a little more slimming reaches
168 and 12 warps/SM unaided, making the launch-bounds branch unnecessary. That
is the wrong target. **Launch bounds already delivers 16 warps at 128
registers**; 168 would buy 12, which is a downgrade. The threshold that would
make ClimaCore redundant is ≤128 unbounded — 56 registers below where we are,
not 16 — and with a 64-register framework floor that leaves 64 for physics and
quadrature together, which currently cost 120.

**Occupancy at 16 warps is only reachable through launch bounds.** The
superadditive pattern holds a fourth time and the ClimaCore change is
load-bearing.

Nor is there an easy follow-up in narrowing the parameter struct:

    Microphysics1MParams = 328 B
      precip 132   terminal_velocity 76   process_params 56
      cloud   52   air_properties    12   processes        0 (singleton)

No large unused chunk — the physics touches most of it, so narrowing means an
invasive refactor for a fraction of 432 B.

## 4e. The adaptive quadrature collapse fails, and the criterion is why (2026-09-09)

§6a measured that the subgrid PDF sits a median 449σ from the saturation kink,
and that at 10σ **83.2% of 32-lane warps** are entirely clear of it — a far
better warp fraction than the clear-air early-out's 21.5%, which is why that one
returned only +1.79%. That made an adaptive collapse look promising: branch on
`|mu_S| > k·σ_S`, evaluate one point instead of nine where the PDF cannot reach
the kink.

The mechanism works. The accuracy does not.

| tendency (10σ) | rms / field RMS | max / field RMS |
|---|---|---|
| `dq_lcl_dt` | 1.8% | 0.72× |
| **`dq_icl_dt`** | **23.8%** | **7.0×** |
| `dq_rai_dt` | 3.3% | 2.1× |
| **`dq_sno_dt`** | **12.6%** | **30.6×** |

### Tightening the threshold does not help, which is the whole diagnosis

3σ → 10σ moves the ice error from 0.2316 to 0.2383 — **flat**. If the error came
from marginal cells near the kink, a stricter criterion would cut it. It does
not, so the error is intrinsic to collapsing rather than to the threshold.

**Distance from the kink does not bound curvature of the integrand.** Clear of
the kink the `max(0, ·)` is smooth — that is all the criterion establishes. It
says nothing about the rest of the integrand, and deposition, sublimation and
snow processes stay strongly nonlinear in T and q far from saturation. The
collapse error is O(σ²·f″) and f″ is large for reasons that have nothing to do
with saturation. §6a measures distance from the **kink**; the quantity that
governs collapse error is curvature of the **whole integrand**. Conflating them
is what motivated this branch, and it is the mistake to avoid repeating.

### What it did confirm

At 10σ roughly 98.7% of points collapse, but only **8.75% of cells change at
all** — so about 91% of collapses are **bit-identical**, not approximately
equal. The degeneracy claim is correct. The entire cost lives in the remaining
~9%, and no threshold on kink distance separates them from the rest.

### Two instrumentation errors, both mine, both worth not repeating

**A knob whose "off" value meant "always on".** `|mu_S| > 0·σ_S` is `|mu_S| > 0`,
true almost everywhere, so a threshold of zero collapsed *every* cell instead of
disabling the branch. The first error measurement therefore compared full
collapse against partial collapse and was discarded. It announced itself only
because the ordering inverted — a stricter threshold appeared to change *more*
cells (1.12% at 10σ against 0.36% at 3σ), which is impossible. **Build the
monotonicity check into the measurement**; it is what caught this.

**A synthetic distribution that sampled only the corner.** The first attempt used
randomized states with variances far larger than the real field's, so the branch
fired in 4% of cases — the marginal ones — and reported a 194% relative error on
tendencies of order 1e-8, a small-denominator artefact. Normalize by the field's
own RMS, and measure on the real state, which is what
`scripts/measure-adaptive-error.jl` does by calling the real cache function and
diffing its output rather than reconstructing the kernel's inputs.

The branch is kept and disabled. The mechanism — a real branch rather than a
mask, warp-uniform in 83% of warps, nearly free to evaluate because `mu_S` and
the σ's are already computed — is sound and worth reusing if someone finds a
criterion that actually bounds the error.

## 4f. The model is densely GPU-bound: there is no launch-overhead headroom (2026-09-09)

Asked whether a structural change to how kernels are created could reach +50%
SYPD, the obvious hypothesis was launch overhead. The model issues **3118 kernel
launches per coupler step** across **346 distinct kernels** at a mean duration of
43.7 µs, and nsys reports 30.5% GPU idle. That profile says "launch-bound", and
CUDA graphs are the textbook answer.

**It is wrong.** Measured without a profiler, using CUDA events around
`step!(cs)` (two event records against a ~145 ms step, so the instrument cannot
dominate what it measures):

| | median over 12 steps |
|---|---|
| wall | 145.2 ms |
| GPU span (first to last GPU activity) | **145.2 ms — 100.0% of wall** |
| gap (host time outside the GPU timeline) | **0.0 ms** |

`gpu_span` is a *span*, so it includes inter-kernel gaps and bounds GPU busy time
from above; the gap is therefore a **lower** bound on host time. It is zero. And
against nsys's ~136 ms/step of kernel time, the GPU timeline is **~94% kernel
execution** — only ~6% gaps.

**So CUDA graphs would buy at most ~6% of GPU time, and probably less.** 3118
launches per step sounds enormous but they pipeline; the GPU never starves. Any
route to a large speedup has to remove arithmetic, not improve scheduling.

The 30.5% idle figure that motivated the hypothesis is the nsys artefact §2b-i
already identified — the same profiled run reports 48.3% idle for the *mod* arm
against 30.5% for baseline while being **faster** in SYPD, which is incoherent.
Two independent observations now say that number is instrument, not model.

### An unresolved discrepancy, recorded rather than smoothed over

SYPD 0.29716 implies **276.6 ms per coupler step**. The measurement above gives a
median of 145.2 ms and a mean of 168.2 ms over 12 steps — **61% of the implied
value**. Roughly 108 ms/step is unaccounted for.

The likely explanation is periodic work outside a 12-step window: one step in the
sample took **421 ms**, nearly 3× the others, and the configuration has radiation
on a 600 s cycle (20 steps), gravity wave drag on 1800 s (60 steps), and hourly
diagnostics (120 steps). A short window samples the cheap steps and misses the
duty cycle.

If that is right it matters more than the launch-overhead question ever did:
**about 40% of long-run wall time would sit in periodic work that the per-step
kernel optimization in this project never touches.** The flagship microphysics
kernel runs every step; radiation does not. Nobody has measured the duty cycle,
and doing so needs a window of at least 120 steps rather than 12.

Do not treat the 61% as established. It is the difference between two
instruments — a CUDA-event window and the model's own SYPD accounting — and this
project has repeatedly found that such differences are the instrument rather than
the model.

## 4g. The optimization reverses over a realistic window (2026-09-10)

Every performance result in this project was measured in a 10-step profiling
window on a 40-step run. Lengthening the window to 120 steps (one simulated
hour, the phase-independent LCM) shows the headline result does not survive.

`set_microphysics_tendency_cache` L1013, mean ms per launch, 120 launches:

| launches | baseline | mod | mod/base |
|---|---|---|---|
| 1–12 | 27.49 | **14.16** | **0.51** |
| 25–36 | 28.40 | 19.69 | 0.69 |
| 49–60 | 28.72 | 27.38 | 0.95 |
| 61–72 | 28.73 | 30.49 | **1.06** |
| 97–108 | 28.70 | 37.00 | 1.29 |
| 109–120 | 29.14 | **38.13** | **1.31** |

**Baseline is flat (+6% across the window). The mod arm degrades monotonically,
crosses parity at launch ~60, and ends 31% SLOWER than the code it optimizes.**

End to end over one simulated day: **baseline 0.21458 SYPD, mod 0.20111,
−6.70%** — against +4.72% measured on the old window. Walltime per coupling step
0.3828 s baseline against 0.4084 s mod.

### This is not a configuration error

All four arms ran `dt = 30secs`, `t_end = 86400secs`. The manifests dev the
optimized packages. The launch-bounds mechanism fired: `top-kernels.csv` records
255 registers for baseline and 128 for mod, exactly as designed. The
optimization is present and working as specified; what it does is not what was
wanted.

### Probable mechanism, and the reason to distrust the guard

The likely cause is that the 128-register cap is adequate for the kernel's early
working set and inadequate later, so spill grows with the atmosphere's activity
while baseline's 255 registers absorb it. That is precisely the trade
`LAUNCH_BOUNDS_SPILL_BUDGET` exists to adjudicate — **but the guard evaluates
spill at COMPILE time, once, against one input. It cannot see a working set that
grows at run time.** A budget validated at three points (§4a, §4b) was validated
at three *compile-time* points, all of which said the same thing about a state
the kernel would leave within half a simulated hour.

This is inferred, not measured. Separating the three changes needs one run each
with the mechanism disabled; the register cap is the obvious suspect but the CM
fusion and the evaluator payload have not been ruled out.

### What this invalidates

Every SYPD and kernel figure in this project predating 2026-09-10 was measured
in the first 10 steps of a spin-up, which is the regime where this optimization
looks best and is least representative. That includes +1.87%, +4.24%, +8.05%,
the −7.9% kernel result, and the quadrature-order comparisons. **The A/B
structure was sound; the window was not.** Re-measurement on the 120-step window
is required before any of those numbers is quoted again.

The general lesson is sharper than "use a longer window". **A short window at the
start of a run does not sample a representative state, it samples an
unrepresentative one — and the direction of the error is not random.** An
optimization tuned against early-state behavior will look best exactly where it
was tuned.

## 4h. SUPERSEDED — see 4i. The divergence is upstream CloudMicrophysics, not the fusion (2026-09-10)

Chasing the §4g reversal produced a bigger finding. The two arms do not compute
the same atmosphere.

### The model is deterministic, so the comparison is exact

A null test — the baseline arm run twice, same config, same everything —
is **bit-identical at every snapshot, all 12 prognostic fields, all statistics**.
There is no run-to-run nondeterminism to hide behind, which makes any difference
between arms real by construction.

    BASELINE vs BASELINE    0/12 fields differ at every step
    BASELINE vs MOD        12/12 fields differ from step 20 on

### Bisected to CloudMicrophysics

| configuration | diverges? |
|---|---|
| full mod (fusion + evaluator + launch bounds) | yes |
| launch bounds disabled | yes, identically |
| evaluator reverted, fusion only | **yes, byte-identical to full mod** |

The fusion-only run reproduces the full mod arm's divergence *to the digit*, so
`pb/evaluator-param-args` contributes nothing and its bit-identity does hold in
the coupled model. `pb/1m-spill-fuse` is the sole cause.

### What it changes

    field      step   baseline        mod       mod/base
    c.ρq_sno     20   9.92e-04   7.75e-04         0.781
    c.ρq_sno    120   6.66e-01   6.28e-01         0.943
    c.ρq_rai    120   3.81e-01   3.81e-01        1.0015
    c.ρq_tot    120   5.16e+03   5.16e+03        1.0000

**Total water is conserved to six digits**; the fusion shifts the snow/rain
partitioning, producing ~22% less snow at step 20 and settling near 6% less.
This is not a mass-conservation bug and not roundoff — it is a systematic
process-level difference that appears within 20 coupled steps.

### Why the equivalence test missed it

`test/bulk_tendencies_tests.jl` compares fused against unfused over 2000
randomized trials per float type and asserts zero mismatches. It passes. The
model still diverges.

**A randomized unit test samples a distribution the author chose; the model
samples the one the physics produces.** The same error shape as the 10-step
profiling window in §4g: a sample that looked broad and was not representative.
Whatever the fusion does differently, it does it in states the random sampler
generates rarely or never — and the commit message's claim that each accumulator
receives contributions "in `_linearize`'s order" is therefore not true in
general.

### What this invalidates

The fusion is not a pure optimization and must not be presented as one. Every
performance comparison involving it measured two arms solving *different
problems*, so the attribution of any speedup to the fusion is unsound
independent of the window issue in §4g.

It does NOT explain §4g's kernel degradation. The mod arm produces *less*
condensate, which would make its microphysics cheaper, not 2.4x more expensive.
Those are two separate open problems.

## 4i. The arms were comparing different CloudMicrophysics versions (2026-09-11)

§4h blamed the source-term fusion for the state divergence. That was wrong, and
the way it was wrong is the lesson.

### The bisection, completed

| configuration | step-20 worst | step-120 worst |
|---|---|---|
| full mod (upstream drift + our CM changes) | 2.190e-01 | 5.752e-02 |
| **CM = upstream main at our branch point, NONE of our changes** | **2.190e-01** | **5.771e-02** |
| CM = v0.38.3, identical to baseline | **0** | **0** |

Removing every change we wrote leaves the divergence **identical to three
digits**. The cause is upstream CloudMicrophysics between v0.38.3 and
`cf58726f` — 3 source files, chiefly `MicrophysicsNonEq.jl` (64 lines) and
`Microphysics1MOptions.jl` (18 lines). None of it ours.

Two independent confirmations that our work is not responsible:

  * `_fused_linearize` matches `_linearize(_microphysics_source_terms(...))`
    **bit for bit on all 1,548,288 real model states** after 20 coupled steps,
    measured by `scripts/measure-fusion-mismatch.jl`. §4h's claim that the
    fusion's accumulation order "is not true in general" was unfounded.
  * With CM pinned to v0.38.3, the mod arm — still carrying ClimaCore's launch
    bounds and ClimaAtmos's evaluator payload — is **bit-identical to baseline at
    every snapshot**. Both of those changes are provably neutral in the full
    coupled model over 120 steps, which is a far stronger statement than the
    unit-level equivalence tests that were being quoted for them.

### The design flaw this exposes

**The baseline arm pins CloudMicrophysics to a registry release; the mod arm
tracks a branch off main.** So every CM experiment in this project has compared
our change *plus* however much upstream had moved, and `arms_differ_in` reports
`CloudMicrophysics.jl-mod` either way — it cannot distinguish the two. The signal
was visible earlier and went unread: the `make-diffs` split showed 39 files
against the 5 we authored, and that gap *is* the drift.

The fix is to pin both arms to the same CloudMicrophysics base, so the arms
differ only by what we wrote. Until that is done, no CM experiment in
`experiments.csv` isolates its stated treatment.

### On the attribution error

The bisection was sound at every step; the attribution ran ahead of it. Each
experiment showed *some part of the mod stack* was responsible and the part named
was the one already under discussion, rather than the one the evidence isolated.
**"The mod arm differs" is not "our change differs" whenever the mod arm also
carries a different upstream.** Check what else rides along before naming a
cause.

## 4j. A clean number: the evaluator payload change is −5.46% (2026-09-11)

The first performance result in this project measured without a confound.

| | registers | mean over 120 launches | first-qtr | last-qtr | ratio |
|---|---|---|---|---|---|
| baseline | 255 | 28.51 ms | 27.88 | 28.81 | 1.03 |
| + evaluator payload | 255 | **26.96 ms** | 26.35 | 27.20 | 1.03 |

**−5.46% on `set_microphysics_tendency_cache`, flat across the window.**

### Why this one is trustworthy where the others were not

  * **Phase-independent window.** 120 steps = LCM(20, 60, 120), so radiation,
    both gravity-wave schemes, cloud fraction and the diagnostics write each
    fire at their true long-run frequency. The old 10-step window fired the
    gravity-wave schemes 0 or 1 times depending on phase (§4g).
  * **Byte-identical everything else.** ClimaCore at the baseline commit,
    CloudMicrophysics at v0.38.3 in both arms. No upstream drift riding along,
    which is what invalidated every CM comparison (§4i).
  * **Bit-identical model state** over 120 coupled steps, on a model shown
    deterministic by a null test (§4h/§4i).
  * **Reproduced.** An earlier configuration — ClimaCore's branch present but
    its launch bounds correctly declining to apply — gave 28.53 → 26.98,
    −5.43%. Two setups, 0.03 points apart.
  * **Both arms flat** (ratio 1.03). No degradation, unlike §4g.

### The constraint this ran into

ClimaAtmos main now requires CloudMicrophysics **0.39** (`PrescribedIceNumber`),
which is incompatible with the v0.38.3 pin that removes the CM drift. Those two
cannot both hold, so the measurement runs at ClimaAtmos `31d34486b`. That is
sound here: the 7 commits to current main touch only `cloud_fraction.jl` in the
microphysics tree, not the two files the change lives in.

Measuring against current main needs CM 0.39 in **both** arms, where the drift
is common-mode and cancels. That is the dependency-update cycle §4i already
calls for, and it is the prerequisite for any future CloudMicrophysics
measurement.

### Scale

Honest framing for a reviewer: L1013 is ~14% of GPU time on this window, and
diagnostics are ~34%. A 5.46% kernel improvement is roughly 0.8% of GPU time.
This is a clean, real, modest result — not a headline.

## 4k. Radiation is 43.9% of GPU time, and occupancy is not its lever either (2026-09-11)

Once the profiling window is representative, the target this project has been
optimizing is not the one that matters.

| | share of GPU kernel time |
|---|---|
| **radiation (4 × `rte_*_2stream`, RRTMGP)** | **43.9%** |
| `set_microphysics_tendency_cache` (L1013) | 10.3% |

On the old 10-step window radiation fired twice and looked marginal; L1013
looked dominant. Neither was true — see §4g for why the window produced that.

### Why RRTMGP had never been examined

The kernels launch themselves:

    @cuda always_inline = true threads = (tx) blocks = (bx) rte_lw_2stream_solve_CUDA!(args...)

They never enter ClimaCore's `auto_launch!`, so they get no occupancy targeting,
no launch-bounds machinery, and no stack-trace naming — which is why they appear
in every profile this project has produced as unnamed mangled symbols. Their
launch geometry comes from `_max_threads_cuda() = 256`, a hardcoded constant with
no occupancy query.

### The diagnosis is familiar, the fix is not

All four sit at **255 registers — the sm_80 cap — at 12.5% occupancy, with ZERO
local memory**. Genuine register demand, not allocator pessimism. Block size is
not the lever: at 255 registers, 256 threads/block is already optimal and every
alternative is equal or worse.

So the only route to more occupancy is fewer registers. Asking for 2 blocks/SM
via CUDA.jl's `blocks_per_sm = 2`:

| | registers | occupancy | radiation total |
|---|---|---|---|
| baseline | 255 | 12.5% | 14549 ms |
| 2 blocks/SM | **128** | **25%** | **15120 ms (+3.93%)** |

**Rejected.** The mechanism did exactly what was asked and the result was worse.

The reason is visible and differs from the microphysics case: **local memory
stayed zero in both arms.** ptxas met the 128-register budget by
*rematerializing* values rather than spilling them, and the recomputation cost
more than the doubled occupancy returned. The 24-warp microphysics rejection
(§4b) lost to spill; this one loses to recompute. **A register budget can be met
two ways and both can be losses.**

### What is actually in the way

`rte_lw_2stream!` runs **one thread per column**, with two sequential vertical
sweeps — bottom-up for albedo and source, top-down for fluxes — where each level
depends on the previous. The vertical dimension (63 levels) is therefore serial
by construction, and parallelism is capped at `ncol`. The measured grid is **96
blocks on 108 SMs**: the device is not filled even once, at 1 block per SM.

That is a structural limit, not a tuning one. Two directions follow, neither
cheap:

  * **Remove work to free registers.** `lw_2stream_coeffs` is evaluated *twice
    per layer* — once in each sweep, from the same `τ`, `ssa`, `g` and level
    sources. The upward sweep computes `Rdif, Tdif, src_up, src_dn`; the
    downward sweep recomputes `Rdif, Tdif, src_dn`. Storing them costs
    `nlay × ncol` of traffic against recomputing; at 63 layers neither is
    obviously right, and it is measurable.
  * **Restructure the parallelism.** The sweeps are recursive, so the vertical
    cannot be parallelized directly, but the optical-property computation that
    precedes them may be.

## 4l. Radiation is one resident wave, so load balancing cannot help (2026-09-11)

Four experiments on the RRTMGP kernels, and the useful result is the diagnosis
rather than the speedup.

| experiment | shortwave | longwave (control) |
|---|---|---|
| 2 blocks/SM via `blocks_per_sm` | — | rejected, **+3.93%** on radiation |
| skip solve where `μ₀ ≤ 0` | −0.59% | −0.20% → measured nothing |
| skip solve where `μ₀ ≤ eps` | **−2.63%** | −0.20% |
| + 64-thread blocks | **−4.04%** | −0.24% |

Net: **−4.04% shortwave, −1.52% of all GPU kernel time.** Real — the longwave
arm is untouched by every one of these and moves ≤0.24%, which is the noise
floor — but far below what the night fraction suggests.

### The condition that never fires

The first skip tested `μ₀ ≤ 0` and saved nothing, because ClimaAtmos sets
`cos_zenith = max(insolation.μ, eps(FT))` — RRTMGP requires a non-zero μ, so
RRTMGP's own `set_flux_to_zero!` branch is **dead code** under this
configuration. Testing against the clamp floor instead is what made it fire.

### The skip is warp-coherent, and that still is not enough

Measured over the real state (`results/night-warps.toml`):

    night point fraction   0.5000
    night WARP fraction    0.4596      <- 46% of warps entirely dark
    mixed warps            0.0807

So unlike the microphysics clear-air early-out (77.7% of points, 21.5% of
warps), this criterion **is** coherent — and it still bought only −4%.

### Why: the whole problem is resident in one wave

    A100: 108 SMs x 256 threads (at 255 registers) = 27,648 resident threads
    problem: 24,576 columns                        = 89% of capacity

    block  32:  768 blocks vs  864 slots -> single wave
    block  64:  384 blocks vs  432 slots -> single wave
    block 256:   96 blocks vs  108 slots -> single wave

**At every block size the entire grid is resident simultaneously.** There is no
second wave, so a block that finishes early does not free capacity for queued
work — its SM simply idles. Kernel duration is set by the slowest thread, and
removing work from other threads changes almost nothing. The 64-thread block
change helped a little (−2.63% → −4.04%) but could never have delivered the 46%.

This also re-reads the occupancy rejection: ncu ranked occupancy first at 74%
estimated speedup, and doubling it made things worse. **ncu's occupancy estimate
assumes more resident warps would hide latency; it cannot know the problem is
too small to have a second wave.** That is the third time in this project ncu's
top-ranked recommendation has been the wrong lever (§4a, §4b, here).

### What would actually work

The binding constraint is **serial work per thread**: each column loops over
~224 spectral g-points, each doing a full optical-property lookup and two
63-level vertical sweeps. The vertical sweeps are recursive and cannot be
parallelized, but **the g-point loop is independent** apart from flux
accumulation.

Parallelizing over g-points would give 24,576 × 224 ≈ 5.5M threads — far beyond
resident capacity, hence many waves, hence throughput-bound rather than
latency-bound, and load imbalance would finally be absorbable. It needs a
reduction across g-points for the accumulated fluxes (atomics or a two-pass
scheme) and is a substantial RRTMGP restructure, not a tuning change.

## 4m. A linear scan in the aerosol optics was 27% of radiation (2026-09-12)

The largest result in this project, and it is one function.

**The binary search is the entire result.** Measured separately (2026-09-13):

| change | radiation | all GPU kernel time |
|---|---|---|
| binary search alone | **−26.71%** | **−11.81%** |
| + 64-thread blocks | −26.66% | −11.74% |
| block size contributes | **+0.05 points** | nothing |

The block-size change is not part of the proposal. It *did* help earlier —
shortwave went −2.63% to −4.04% on top of a night-column skip — but that was
while the kernel was dominated by divergent scan work, where load imbalance
mattered. Once the scan is gone the kernel is uniform enough that finer
scheduling has nothing left to fix. **A scheduling fix and a work-removal fix
are not additive when the scheduling problem was caused by the work.**

| | baseline | + 64-thread blocks + binary search |
|---|---|---|
| longwave | 7768 ms | **5668 ms (−27.03%)** |
| shortwave | 6781 ms | **4988 ms (−26.44%)** |
| radiation | 14549 ms | **10656 ms (−26.76%)** |
| **all GPU kernel time** | 33106 ms | **29048 ms (−12.26%)** |

**Model state is bit-identical over 120 coupled steps**, all 12 prognostic
fields, on a model shown deterministic by the null test in §4i. No accuracy
trade, no configuration change.

For scale: the entire microphysics effort — three repositories, the fusion,
launch bounds and the evaluator payload — is worth 1–2% SYPD (§4j). This is
roughly an order of magnitude more.

### What it was

`loc_lower(xi, x)` in `src/optics/optics_utils.jl` did a **linear scan**:

```julia
@inbounds for (i, xval) in enumerate(x)
    xi < xval && return i - 1
end
```

It is reached per layer, per g-point, per aerosol species from
`interp1d_loc_factor`, which interpolates relative humidity in the MERRA aerosol
optics. Replaced with a binary search returning the same index — verified over
100,000 randomized cases with zero mismatches, then bit-identical in the coupled
model. RRTMGP already had an O(1) index computation for uniformly-spaced axes
(the four-argument `loc_lower`); this is the non-uniform path.

### ncu's source attribution understated it by 4x

ncu put **7.2%** of the kernel's time on those two lines. Removing them cut
radiation **27%**.

**Source-line sampling undercounts warp-divergent code.** A sample lands on the
instruction a lane is stalled at, but the cost is the whole warp waiting for its
slowest lane. A linear scan exits at a different index in every lane, so the
warp pays the maximum; the binary search has a lane-independent trip count of
`ceil(log2 n)` with only the branch direction differing. The divergence removal
is worth more than the instruction-count reduction, and the profiler cannot see
that in a per-line sample count.

Read source attribution as a pointer to WHERE, not a measurement of HOW MUCH.

### The route here, including the wrong turns

1. ncu ranked **occupancy** first (74% estimated). Tried it: **+3.93%**, rejected.
2. Night-column skip on `μ₀ ≤ 0`: **measured nothing** — ClimaAtmos clamps
   `cos_zenith` to `eps`, so that branch is dead code.
3. Skip on `μ₀ ≤ eps`: −2.63%, and the night fraction is 50% of points and
   **45.96% of warps** — genuinely coherent, unlike the microphysics early-out.
4. So why only −2.63%? **The whole problem is one resident wave** — 24,576
   columns against 27,648 resident threads at 255 registers, at every block
   size. A block finishing early frees no capacity; kernel time is the slowest
   thread's time. 64-thread blocks helped marginally (−4.04%).
5. **Source attribution**: 99.0% of RRTMGP time is optics, **0.1% is the
   recursive vertical sweeps** — the part everyone would assume is the obstacle.
   Hottest line: the linear scan.

Three experiments went to occupancy and load balancing before anyone looked at
what the code was doing. **ncu's top-ranked recommendation has now been the
wrong lever four times in this project** (§4a, §4b, §4k, here). Its estimates
assume the limiter it names is the binding one; they do not know whether the
problem has a second wave, or whether a hot line is divergent.

## 5. Methodology lessons

**A mechanism that wins on the GPU can still lose the run.** The first full
pipeline run of launch bounds improved CUDA kernel time by 2.55% and every
per-kernel prediction held, yet estimated SYPD fell ~19%. The cause was host-side:
the decision cache was keyed on the compiled kernel, so it called `cufunction` on
every launch just to build the key, from two call sites. An AMIP step spends most
of its host time issuing many small kernels, so the cost landed on the
launch-dense ranges at identical call counts — `copyto_foreach!` +116% per call,
`ldiv!` +92%, `set_implicit_precomputed_quantities!` +88%. Keying on
`(typeof(f), typeof(args))` fixed it: per-launch host cost with the target
enabled went from 6.95 → 11.47 µs (+65%) to 7.05 → 7.21 µs (+2.3%).

**Use the interactive harness to iterate, never to conclude.**
`scripts/repl_perf_setup.jl` times GPU kernels at one call site and is blind to
per-launch host overhead accumulated across a step. It reported the buggy
treatment above as a clean win. It is otherwise trustworthy — it reproduces the
pipeline's per-kernel times to within 1–2% — which is exactly what makes it
dangerous to over-trust.

**Measure the counterfactual, not just the shipped configuration.** The spill
budget that gates launch bounds was originally a guessed constant, and it
silently rejected the most expensive kernel in the run. Only by loosening it
until the kernel was accepted did we learn the guard was right (+20.5% slower)
rather than arbitrary. A rejected configuration never appears in an ordinary
run, which is why `launch-bounds-study` measures one deliberately.

**Do the arithmetic before the experiment.** AMIPWarmup and the disk cache both
had ceilings that were computable in advance and smaller than the noise.

**Run the upstream test suite before calling a change proposable.** The
benchmark exercises one configuration, and a package supports many. The
radiation fusion rewired `update_lw_fluxes!` to the fused solve
unconditionally, but the fused solve existed only for the two-stream solvers;
`NoScatLWRTE` hit a `MethodError` on the first case of RRTMGP's own
`test/all_sky_with_aerosols.jl`. Nothing this project measures could have found
it -- the AMIP config uses two-stream for both bands, so the broken path is
never entered, and every profile, every state comparison and every SYPD number
was valid while the change was unproposable. The suite is CPU-only and took
three minutes. Force the device (`CLIMACOMMS_DEVICE=CPU`) when running it here:
`ClimaComms.context()` would otherwise take a GPU on the login node, which is
the same machine as the compute node.

**One control draw is not a control.** When a change alters how a stochastic
scheme consumes randomness, it cannot reproduce the baseline state step for step,
so the only honest test is whether it diverges by more than a different draw of
the same scheme does. The radiation fusion changes how McICA samples the cloud
mask, and the first attempt at this compared fused-vs-baseline against a single
reseeded run. That looked like a failure: at step 80 the ratio was 3.5. It was
not. Two chaotic trajectories cross, so the control's divergence is
non-monotonic and at any chosen step its denominator can dip near zero, which
makes the ratio arbitrarily large for no physical reason --- the fusion curve
grew smoothly the whole way and ended at the same magnitude as the control. Seed
offsets {0, 1, 2} give three control pairs and a spread to sit inside, at the
cost of one extra run. Note the failure mode is symmetric and the benign
direction is the dangerous one: a control that happens to be large at the step
you look at will clear a change that is actually broken.

**Savings add; speedups compound. Pick the denominator before predicting.**
Stacking the fused radiation solves on the microphysics parameter fold was
expected to land well below the sum of the two, on the argument that radiation
is a large share of baseline kernel time and the fold a smaller one, so each
treatment shrinks the share the other has left to work on. It landed at the
sum. The argument prices the second treatment as a fraction of the
already-faster run, and that is the wrong denominator when both figures are
quoted against the same baseline: two treatments on disjoint kernels save
disjoint absolute time, so their percentages of a common baseline add. Amdahl
bites when speedups are compounded --- the second treatment's own percentage
being of a smaller total --- not when the savings are. The way to tell the two
apart before measuring is to work in milliseconds saved rather than percent,
and the way to tell afterwards is whether the device saving decomposes into
the per-treatment kernel savings; here it closed to a fraction of a percent.
The `calkit.yaml` question on whether the two compose has the figures and
`results/combined-stack.json` the snapshot, which carries the two
single-treatment measurements read out of Git at the commits that made them.
This is not a controlled A/B: each single was measured against its own
baseline and the stack moved between the runs.

## 6. Where the remaining headroom is

The binding constraint is the number of CloudMicrophysics evaluations:
**9 quadrature points × 2 substeps = 18 per grid point per call**. That is a
modeling choice, not a compiler outcome, and it is the only lever large enough
to clear the benchmark's resolution.

Ordered by preference — ClimaCore first, then ClimaAtmos, then CloudMicrophysics:

1. **~~Collapse the quadrature where the SGS PDF is degenerate.~~ DEAD, measured
   2026-09-01.** The idea was that where `σ_q` and `σ_T` are both zero the nine
   points map to the same state and the weights sum to one, making the collapse
   exact and free. Measured across all 1,548,288 cells: **0.00%** qualify. `σ_q`
   is never identically zero — its minimum is `3.25e-16`. There is no free,
   exact collapse. See §6a.
2. **Adapt the order to why the quadrature exists.** It resolves the `max(0, ·)`
   kink at saturation. Where the PDF sits wholly on one side —
   `|mu_S| > k·σ_S`, both already computed — the integrand is smooth and low
   order suffices. Error controlled by `k`. **Measured and viable: 98.74% of
   points and 83.22% of warps are more than 10σ clear of the kink. See §6a,
   including why this is a science question before it is a performance one.**
3. **Collapse the 2-D rule to 1-D in the saturation excess**, evaluating the
   smooth temperature-dependent rate coefficients at the mean. Error
   `O(σ_T²)`, 9 → 3 evaluations.
4. **Integrate the SGS average analytically instead of sampling it.** The closure
   already does this for the mean condensate — `λ_lagrange` is calibrated so that
   `E[max(0, λ + α·S′)] = q_c` in closed form. The tendencies need `E[q_c^p]` for
   power-law rates, which also has closed forms for a truncated Gaussian. This
   removes the quadrature entirely, but is a reformulation of the
   ClimaAtmos/CloudMicrophysics interface rather than a local edit.
5. **Reduce one CloudMicrophysics evaluation below 168 registers.** Least
   preferred layer, highest leverage: the launch-bounds machinery is *written*
   and measured, so this would immediately convert the hot kernel from 8 to 12
   warps/SM. Expect superadditivity, as with the earlier CM + register-cap pair.
   To find where the 246 registers go, bisect with temporary returns partway
   through the evaluation and watch `CUDA.registers` spike.

   **The target is ~133, not ~100.** Subtracting the 68-register framework from
   the 168 threshold gives 100, which is probably unreachable. But the
   launch-bounds decision table shows kernels *entering* at ≤201 registers reach
   12 warps/SM for **zero** bytes of spill, and the hot kernel's true demand is
   ~231 (163 CM + 68 framework). So the ask is ~30 registers, not ~63. That is
   the difference between "probably impossible" and "plausible", and it is the
   number to aim at.

   **Three CloudMicrophysics techniques exist, and they are orthogonal.** All
   three trade the idle resource (ALU at 26%, DRAM at 4.7%) for the exhausted
   one (registers), which is why they read as pessimizations anywhere that is
   not register-bound — worth stating in any PR description, since upstream's
   instinct is the opposite.

   - **Rematerialize** — `pb/1m-spill`. Removes the hoisted
     `sd = CM1.size_distr_parameters(...)` (λ⁻¹, n₀, v₀ for rain/snow/ice,
     pow/exp-heavy) that main computes once and threads through ~10 of the 18
     process calls, so each process recomputes what it needs instead of holding
     it live across the whole evaluation. Measured **+1.107%**
     (`2026-08-21-cm-only`).
   - **Fuse** — `pb/fuse-source`, commit `e619a1eb`. `_linearize` is already an
     accumulator over 13 values (M11…M44, e1, e2, e4) consuming each `src.S_*`
     in turn, so the 18 source terms exist as a batch only because they are
     produced in one function and consumed in the next. `_fused_linearize`
     folds each source term into its M/e accumulators at its point of
     computation, cutting peak liveness from ~18 src + 13 accumulators to ~13
     plus the term in hand. It is bit-for-bit: each accumulator receives its
     contributions in `_linearize`'s statement order, so only *when* each term
     is computed moves — no sum is reassociated. Measured **+3.299%**
     (`2026-07-06-run-with-cm-b8de82423fe-fuse-source`), the largest recorded
     CM-side number, though on a 2026-07 baseline (0.26113) not directly
     comparable to the August runs. That branch also hoists `p_vs_liq` /
     `p_vs_ice` (the two saturation vapor pressures, a log + exp each) into the
     processes that need them — the *opposite* direction from `pb/1m-spill`,
     and consistent with it: hoist what is expensive to compute and cheap to
     hold, rematerialize what is cheap to compute and expensive to hold.

   **Combined on `pb/1m-spill-fuse` (2026-08-31), not yet measured.**
   `_fused_linearize` ported onto the current `pb/1m-spill` tip, transcribed
   statement-for-statement from *today's* `_linearize` rather than merged from
   the July branch (which predates the `options`→`processes` rename and the `sd`
   hoist). The `p_vs_liq`/`p_vs_ice` hoist is deliberately NOT included, so the
   fusion can be attributed on its own; it touches three more files and is the
   obvious follow-up. Bit-for-bit equivalence verified on CPU over 520,000
   accumulator comparisons in Float32 and Float64, including the negative-input
   clamping paths, and pinned by a new test in `test/bulk_tendencies_tests.jl`
   so the fused and unfused implementations cannot silently diverge —
   `_microphysics_source_terms` + `_linearize` remain as the tested reference
   for the `Instantaneous` paths.

   **SUPERSEDED 2026-11-10: the tip fits, and the fusion is the regression.**
   This paragraph read 480 bytes of `CUDA.memory().local` as spilling and
   concluded `pb/1m-spill` was "spilling its way down rather than fitting".
   `ptxas -v` separates the stack frame from spill and reports **zero spill
   bytes at every revision measured**, so that conclusion was an artifact of the
   instrument: the 480 bytes is the Float32 `LinearizedAverage` stack frame.
   Rematerialization fits, takes 23 registers off the path the hot quadrature
   kernel compiles, and removes the one real spill in the sweep — the Float64
   path, which is otherwise pinned at the 255 cap. Fusing on top of it gives 15
   of those registers back, and that cost isolates to the fusion commit rather
   than to the main merge above it. So the ordering this section implies is
   inverted: build on the rematerialization, not on `pb/1m-spill-fuse`. Figures
   and provenance in `results/cm-register-probe.json`, which is an ad-hoc probe
   and not a stage, so promote it to an experiment document before quoting any
   figure in an answer.

   Three instrument lessons sit behind that, all cheap to repeat and expensive
   to skip. `CUDA.memory(k).local` is dominated by the stack frame of the
   returned `NamedTuple` and is not a spill measurement — the harness
   `pb/1m-spill-fuse` ships says exactly that in its own header, which is where
   it should have been read instead of inferred. That harness compiles only the
   `Instantaneous` path, where the fusion is invisible because `_linearize` is
   reached solely through `LinearizedAverage`, so measuring the four kernels it
   defines reports the fusion as precisely neutral. And its `TOOLKIT_BASELINES`
   predate the current toolchain: the untouched 2M control moves 74 → 57
   registers under Julia 1.13.3 / CUDA 13.4, so every absolute register figure
   in this section is toolchain-bound and only comparisons made inside one run
   are valid.

   **It is written, not merged, and not currently in either arm.** The mechanism
   lives on `ClimaCore.jl-mod` branch `pb/launch-bounds` (ClimaCore PR 2601) as
   two commits — `5428c6e2c` "Target occupancy with `__launch_bounds__` instead
   of a register cap" and `45bf1792c` "Key the launch-bounds cache on types, not
   on the compiled kernel" — on top of `505982708`. As of 2026-08-31 that branch
   is not an ancestor of `ClimaCore.jl-mod` HEAD (`74b837bfc`, on `main`), and
   both ClimaCore arms sit at the same commit, so the working tree carries no
   ClimaCore treatment at all. Re-pointing the mod arm at `pb/launch-bounds` is a
   prerequisite for this lever, not something that comes for free with it.

Splitting by *process* is the one live decomposition, but only in the variant
that materialises per-quadrature-point state into scratch first (~223 MB, cheap
against idle DRAM). Splitting with the quadrature loop left inside each process
kernel multiplies the ~1.5 ms fixed cost by the number of processes and is not
viable.

## 6a. How much work the SGS quadrature is actually doing (2026-09-01)

> **THE CONCLUSION BELOW IS OVERTURNED (2026-09-22), THOUGH THE MEASUREMENT
> STANDS.** The distances from the saturation kink are still what this section
> reports, and the quadrature still looks idle by that criterion. But reducing
> the rule to 2×2 changes most of the cells on the current configuration against
> about one percent of them before ClimaAtmos main re-enabled cloud ice
> formation and liquid freezing on 2026-09-21 — a fifty-fold increase, in
> `results/retired/sgs-quadrature-values.json` as `now.changed_pct` against
> `before.changed_pct`. So the quadrature is integrating structure this section
> never looked at. Those processes are nonlinear in temperature away from
> saturation, and the quadrature integrates over temperature too. **Distance
> from one kink is necessary but not sufficient evidence that a quadrature is
> degenerate.**
>
> **The recommendation to reduce the order was therefore withdrawn, and that is
> the current decision.** Do not reduce the quadrature order on this
> configuration without new science sign-off. The order-reduction diff is the
> test that settled it; its per-tendency errors are in the same file. The
> decision record that held them, `docs/sgs-quadrature.md`, and the
> `quadrature-order-error`, `sgs-degeneracy` and `kernel-shares` stages that fed
> it were all deleted in `4934ef1` ("Cut the pipeline back to what bears on AMIP
> SYPD"), so the figures were recovered into `results/retired/` rather than left
> in git history alone — see that directory's README for how to regenerate them.
> The SYPD costs below also predate the update, which is the other half of why
> the trade cannot be struck: the saving is priced on the old stack and the error
> on the new one.


Measured by `scripts/measure-sgs-degeneracy.jl` on a settled AMIP state (three
steps in), reading `ᶜT′T′`, `ᶜq′q′`, `ᶜT⁰` and `ᶜq_tot_nonneg⁰` from
`p.precomputed` and the prognostic `Y.c.ρ`. Log:
`.calkit/scheduler/logs/sgs-degeneracy.out`.

### The distribution

| | |
|---|---|
| `σ_T` | median 0.0112 K, max 0.465 K |
| `σ_q` | median 2.25e-7, max 1.07e-3 |
| `σ_S` | median 3.04e-6, max 0.0336 |
| `\|mu_S\|` | median 1.64e-3 |
| **`\|mu_S\| / σ_S`** | **p1 7.8, p25 266, median 449, p75 899, p95 2761** |

`σ_S² = σ_q² + (∂q_sat/∂T)²σ_T² − 2·corr·σ_q·σ_T·(∂q_sat/∂T)`, with
`∂q_sat/∂T` from Clausius-Clapeyron. Cross-checked independently: the median
`|mu_S|`/median `σ_S` ≈ 540 against the measured median ratio of 449, same
order, so the formula is behaving.

**At the median cell the saturation excess sits 449 standard deviations from
the kink the quadrature exists to resolve.** Even the worst 1% of cells are
~8σ clear of it.

### And it survives the warp test, which is the part that usually kills these

| criterion | point frac | warp frac |
|---|---|---|
| exact: `σ_T == 0 && σ_q == 0` | 0.00% | 0.00% |
| `\|mu_S\| > 2·σ_S` | 99.76% | 94.30% |
| `\|mu_S\| > 3·σ_S` | 99.63% | 92.24% |
| `\|mu_S\| > 5·σ_S` | 99.36% | 89.12% |
| `\|mu_S\| > 10·σ_S` | 98.74% | **83.22%** |

Scattered, `0.9874³²` would give 66.7% of warps; measured 83.22%, so vertical
clustering adds ~1.25×. But the reason this works is not clustering — it is that
the point fraction is so close to one that warps qualify almost regardless.
Contrast the clear-air early-out: 77.7% of points returned 21.5%.

### What the quadrature costs, so the trade is a decision and not an abstraction

Priced by a config-only bounding run — `quadrature_order: 1` in the mod arm,
collapsing 3×3 points to 1, compared against the *mod* arm rather than the
baseline so the fusion is held fixed and only the quadrature moves:

| configuration | SYPD |
|---|---|
| baseline (upstream CloudMicrophysics) | 0.27079 |
| + fusion (`exp/2026-09-01-cm-fuse`) | 0.27596 |
| + quadrature collapsed to one point | **0.29973** |

**The nine-point quadrature costs 5.45% SYPD** (tagged 2026-09-08; an earlier
measurement on a slower stack put it at 7.93%, and the difference is the
optimization work since). Removing it entirely would put
the flagship run 9.66% above today's baseline.

This is an **upper bound and not a candidate**: `quadrature_order: 1` changes
results, and the config was reverted immediately after. It exists so the science
question has a number attached — *is the quadrature worth 8% of the flagship
run's throughput, given the PDF sits 449σ from the feature it resolves?*

An adaptive collapse (item 2) captures only the warps that qualify, so expect
roughly `0.83 × 5.45% ≈ 4.5%` before subtracting the branch cost and the
divergence in the ~17% of mixed warps. The full 5.45% is available only if the
quadrature can go entirely.

### Three caveats, all load-bearing

**It is an approximation, not an exact collapse.** Being clear of the kink makes
the *condensate reconstruction* smooth, but the rest of the integrand — the
evaporation and sublimation rates, which depend on `T̂` and `q̂` — still varies
across the PDF. The error is `O(σ²·f″)`; the relative PDF width is tiny
(`σ_q/q_tot` ≈ 2e-5 at the median), so it should be small, but it must be
measured against the nine-point answer rather than assumed. Item 1 was exact;
this one has a knob.

**The 98.74% is dominated by cells where nothing happens anyway.** The median
cell is dry upper atmosphere. `σ_q` reaches 1.07e-3, comparable to `q_tot`, so
the cells that matter physically are exactly the minority where σ is large and
the quadrature *is* doing work. The saving is real but concentrated in cheap
cells, which means it **overlaps heavily with the clear-air early-out**
(ClimaAtmos `3b38b0e50`, +1.79%) — and that early-out is *not* in the currently
checked-out ClimaAtmos (v0.42.8). The two are not additive and must not be
estimated as though they were.

**It is a science question before it is a performance one.** If the SGS PDF
genuinely sits 449σ from saturation at the median cell, the nine-point
quadrature is buying almost nothing physically in this configuration — while
costing 9× on the largest kernel in the run. Either the covariance closure is
producing variances that are too small, or the quadrature is unnecessary here.
Those have *different* remedies: if the variances are wrong the fix is in the
closure and the quadrature stays; if they are right, the quadrature order should
be reconsidered outright rather than worked around. Put this to whoever owns
`_compute_sgs_moments` before writing kernel code.

### Two method errors made getting here, both worth not repeating

**The first version of this measurement used the wrong yardstick.** It compared
`σ_q` and `σ_T` against absolute constants and reported 99.77% of warps under
`σ < 1e-3`, which looks like a headline result and means nothing — "σ is small"
is dimensionally arbitrary. A tiny σ still needs the quadrature if the mean sits
on the kink; a large one does not if the cell is far from it. Only the ratio to
`σ_S` is meaningful.

**And `calkit scheduler batch` silently returned the previous result.** It keys
on job name, and with no declared dependencies it reported *"Job
'sgs-degeneracy' already left the queue; using its result"* — so the corrected
script's output was the old script's numbers. This was caught only because the
output *format* had changed; a threshold-only edit would have been reported as
fresh. **Always pass `--dep` for the script itself.** This is the same failure
as the `CloudMicrophysics.jl-mod` input bug in §3a: an under-declared dependency
reusing a cached result.

## 7. Reference

**A100 register occupancy steps** (65536 registers/SM, 4 schedulers, 256-register
allocation granularity), for `round_up(regs × 32, 256)` per warp:

| registers ≤ | warps/SM | occupancy |
|---|---|---|
| 255 | 8 | 12.5% |
| 168 | 12 | 18.75% |
| 128 | 16 | 25% |
| 96 | 21 | 32.8% |

The exact threshold for 12 warps is 168, not 170: it needs
`round_up(regs × 32, 256) ≤ 16384/3`.

### 4n. A stage that does not declare an input is silently never stale

> **SECOND INSTANCE (2026-09-22), and a worse one.** Thirteen stages declared
> `config/benchmark_configs/amip_progedmf_1m_land_he16.yml` but not the
> `config/atmos_configs/climaatmos_progedmf_1m.yml` it names in
> `atmos_config_file` — which is where `rad`, `dt_rad` and `quadrature_order`
> live. Setting `rad: allsky` in the mod arm left the whole pipeline reporting
> nothing stale but `make-diffs`, so the treatment would have been "measured"
> by reusing cached profiles of the untreated arm. Declared on all thirteen
> now. A config a stage reads through another config is still an input.


`make-diffs` listed the Coupler, Core, Atmos and CM submodules as inputs but not
RRTMGP, even after `make-diffs.sh` was taught to enumerate RRTMGP. The script
knew about the repo; the stage did not. So a radiation change never marked the
stage stale, and `diffs/RRTMGP.jl.diff` still held the combined block-size +
binary-search experiment while `results/` beside it came from the binary search
alone. `calkit status` reported the pipeline up to date throughout.

This matters more than a stale file normally would, because the diffs are cited
as answer evidence: the point of archiving them is to show the change that
produced a given SYPD number, and here they would have shown a different one.

Teaching the *script* about a new repo is half the job. The stage's `inputs:`
list is what DVC uses to decide staleness, and nothing cross-checks the two.

### 4o. Diff against the branch point, not the baseline pin

The base-vs-mod submodule comparison answers "how do the two arms differ", which
includes everything upstream landed since the baseline pin. For RRTMGP that was
872 lines, almost all vendored dev-guides, around a 14-line change — the same
complaint raised earlier about the CloudMicrophysics diff.

`make-diffs.sh` now also writes `<repo>-authored.diff` from
`git diff origin/main...HEAD` in the mod submodule: the branch's own change since
it diverged. For RRTMGP that is 30 lines in one function. Both are kept, because
the total delta is what determines behavior and the authored delta is what gets
proposed upstream.

### 4p. DVC honours `.dvcignore`, not `.gitignore`

`meas/2026-09-13-binary-search-alone` was verified green here and showed six
stale stages on another clone. The tracked content was identical; the dependency
*hashes* were not, because every file reachable under a directory dependency is
hashed whether or not git tracks it. Package-root `Manifest.toml` files, `.calkit/`
tooling state and a generated `experiments/ClimaEarth/` were inside the
submodule deps, and none of them are tracked by git.

A first explanation -- that manifests are machine-dependent -- was wrong. They
contain versions and tree hashes, no absolute paths, and the committed AMIP
manifest uses relative `path` entries. What breaks the hash is that upstream
CliMA repos gitignore the package-root manifests, so a fresh clone has no copy.
The manifest that does determine the run, `experiments/AMIP/Manifest-v1.13.toml`,
is committed and separately declared by 13 stages, and is deliberately not
covered by the ignore patterns.

The asymmetry is what makes it dangerous: the stage is stale only on machines
that *lack* the file, so it never fails where the tag is made.

Over-correcting is worse. A first pass used `*/.dev/` and `*/*/Manifest.toml`,
which swallowed 5 tracked files per repo — real changes to them would no longer
invalidate anything, and nothing reports that. `scripts/check-dep-hygiene.py`
now asserts `dvc nfiles == git ls-files` for every whole-submodule dependency,
which catches both directions.

Only `make-diffs` was affected. The GPU stages depend on `src`/`ext`/`lib`
subdirectories, which contain no machine-local files — worth knowing, because it
meant the fix cost one CPU stage rather than a re-profile.

### 4q. nbstripout makes notebook stages stale on every clone

The two notebook stages survived the `.dvcignore` fix, and for a different
reason. A notebook stage depends on the *cleaned* copy of its notebook, which
`calkit status` regenerates locally -- so the file is present everywhere, and
the earlier "untracked dependency" framing does not apply to it.

`clean_notebook` is deterministic, which is the problem. nbstripout rewrites
cell IDs to ordinals and has no smudge filter, so one commit has two byte
streams: the working tree it was committed from (executed, random hex IDs) and
what any checkout materializes (stripped, IDs 0, 1, 2...). Cleaning propagates
that difference faithfully.

  source in the working tree   86,664 bytes   cleaned -> 62e8730f (= dvc.lock)
  source as Git stores it      39,470 bytes   cleaned -> 78c8a121

Across all 16 cells the only differing field was `id`. So the recorded hash
matches only the machine that ran the stage, permanently, with `git status`
clean and nothing reported as modified.

Fixed upstream in calkit/calkit#1662 by dropping cell IDs when cleaning. The
cleaned copy is only ever hashed, never executed.

Worth noting what the three causes had in common: all were invisible locally and
appeared only on another clone. `calkit status` on the machine that ran the
pipeline cannot detect any of them.

### 4r. The microphysics cache kernel is not bound by microphysics

The clear-air early-out fell from -21.5% (2026-08-23) to -3.27% on current main
with the kernel the same size, so the obvious suspect was upstream #4779's
refit of `λ_lagrange` leaving tiny nonzero condensate where the bit-for-bit
guard needs exact zero. Measured over 13,934,592 quadrature points
(results/earlyout-hits.toml), that is wrong:

  guard fires                      88.31%   (was 77.7% in August -- MORE, not less)
  CM returns all-zero anyway       90.62%   <- ceiling for any skip
  condensate exactly zero          88.31%
  condensate in (0, 1e-10]          0.36%   <- a threshold version buys this

So the hit rate is not the problem. Skipping the CloudMicrophysics call at
88.31% of points makes the kernel 3.27% faster, which bounds that call at
~3.7% of the kernel's cost. The other ~96% is the quadrature machinery, the
per-point saturation call, and -- on a kernel already known to run at 255
registers with 24.5% spill -- moving data.

That explains the ordering that otherwise makes no sense: slimming the
evaluator struct (472 B -> 40 B) is worth -4.2%, MORE than skipping 88% of the
physics. The kernel is bound by register pressure and memory traffic, not
arithmetic.

Consequence: skip-based optimizations for this kernel are capped near 4% and
the remaining headroom is in register pressure. Do not spend another experiment
on smarter early-outs here.

#### The heading above is wrong, and the measurement under it is not (2026-11-13)

Everything measured in 4r holds. The inference does not, and the error is one
this file states the rule for three sections earlier: a fraction of POINTS is
not a fraction of WARPS.

"Skipping the call at 88.31% of points buys 3.27%" was read as "the call is
~3.7% of the kernel". That step needs the per-point cost to be uniform. It is
not: the guard fires where the call returns early and is cheap, and under SIMT
a warp runs the cloudy path if any ONE of its 32 lanes is cloudy, so at that
clear rate nearly every warp pays it whatever the points do. The 3.27% is what
SKIPPING buys. It never bounded what the call COSTS.

Measured directly, by fitting the kernel against `n_substeps_quad` -- CM runs
`_substep_1m` exactly `nsub` times per node and nothing else reads the count,
so the slope is one CM evaluation over the whole field and the intercept is
everything else -- the CM calls are three quarters of the explicit kernel, not
4%. `docs/experiments/sgs-substep-cost.md` has the figures, the flat implicit
control, and the reconstruction that ties the probe to the profiled kernel
within a percent.

So the kernel IS bound by microphysics. What 4r correctly rules out is
early-outs, because an early-out is a per-point mechanism against a per-warp
cost. What it does not rule out, and what it was taken to, is changing which
LANES run the call: the same document measures the clear fraction per point and
per 32 consecutive points of the layout the kernel indexes, and the gap between
them is the whole treatment.

The general rule, which 4 already states and 4r did not apply to itself: before
turning any fraction of points into a saving, raise it to the 32nd power.

### 4s. Caching the longwave layer coefficients buys nothing

`rte_lw_2stream!` evaluates `lw_2stream_coeffs` twice per layer with identical
arguments -- once per vertical sweep -- and that function holds a `sqrt`, an
`exp` and an `expm1`. §4k flagged removing the second evaluation as the untried
lever, since the single-wave structure (§4l) rules out occupancy work and leaves
per-thread serial cost as the only thing that can move.

Implemented as three extra slices on the existing `leveldata` array: the upward
sweep stores `Rdif`, `Tdif`, `src_dn`; the downward sweep reads them and no
longer reads `τ`, `ssa`, `g`. Reads per layer are unchanged at three, the cost is
three coalesced stores, and the downward sweep ends up with zero transcendentals.

Measured with shortwave as an untouched control:

| | baseline | mod | |
|---|---|---|---|
| longwave (treated)   | 5743.7 | 5677.6 | -1.15% |
| shortwave (control)  | 5055.6 | 5014.2 | -0.82% |

The control moved -0.82% by itself, so the excess is 0.33 points -- and in the
null run on the same base, longwave-minus-shortwave was already -0.15 points
with identical code. Indistinguishable from zero. **Rejected.**

Why it should have been expected: these kernels are one thread per column with a
serial 63-level recurrence, at 255 registers and 12.5% occupancy. There is
almost nothing to hide memory latency behind, so trading three transcendentals
(which issue to the SFU pipe and overlap with the dependent FMA chain) for three
dependent global stores does not help. Arithmetic was not the bottleneck; the
dependency chain is.

That is now three rejected attempts on these kernels, each losing to a different
mechanism: spill (§4b), rematerialization (§4k), and here, memory latency on a
serial chain. The common thread is that the kernel has no spare parallelism to
absorb any of it.

### 4t. What the short window actually missed, in periods

§4g says the old setup was a 10-step nsys window on a 40-step run and that
lengthening it reversed the headline result. It never wrote down the period
arithmetic, which is what tells you *which* processes a window misrepresents.
Measured from the 120-step profile (`dt = 30 s`):

| process | launches / 120 steps | period | share of GPU kernel time |
|---|---|---|---|
| radiation, each of 4 `rte_*_2stream` | 6 | **20 steps** | 36.70% |
| microphysics cache | — | every step | 13.47% |
| cloud fraction / diagnostics | — | **120 steps** | 3.04% |
| gravity waves (all kernels) | — | 20 steps, some every step | **0.66%** |

Two corrections follow.

**The 40-step run was never the problem for radiation.** 40 steps is exactly two
20-step radiation periods, so radiation is weighted correctly in a 40-step
window. What misrepresented it was the **10-step nsys window**: against a
20-step period that catches radiation 0 or 1 times depending on phase, i.e. 0%
or ~2x its true share. Window length matters relative to each process's period,
and the profiling window is not the run length.

**Gravity waves were never a reason to lengthen anything.** The benchmark config
claimed both schemes fire every 1800 s = 60 steps and so never ran in a 40-step
window. They fire every 20 steps, some components every step, and they are 0.66%
of GPU kernel time. The comment has been corrected in both arms.

What genuinely requires more than 40 steps is the **120-step** work -- cloud
fraction and the diagnostics write, 3.04% -- plus diluting first-call
compilation, which was about half the reported per-step cost on the old window.
So the nightly extension is still worth having; radiation just was not the
reason.

### 4u. RRTMGP is latency-bound with no divergence, and the 12-warp step was never tested

ncu on `rte_sw_2stream_solve_CUDA` (results/ncu/radiation-details.csv):

| metric | value |
|---|---|
| Compute (SM) throughput | 19.89% |
| DRAM throughput | 9.00% |
| L1 hit rate | 85.33% |
| Achieved / theoretical occupancy | 12.40% / 12.50% |
| Active warps per scheduler | 1.99 of 16 |
| **Eligible warps per scheduler** | **0.25** |
| Executed IPC | 0.92 of 4 |
| **Avg. active threads per warp** | **31.25 of 32** |

Neither compute- nor bandwidth-bound: both pipes sit ~80-90% idle. The kernel is
latency-bound, and with 2 warps per scheduler of which 0.25 are eligible, ~87% of
the time both resident warps are stalled with nothing to switch to.

**31.25 of 32 active threads means there is essentially no warp divergence.**
That retroactively explains every skip experiment on these kernels: the night
skip was 45.96% warp-coherent and bought -2.63%, and the clear-air analogue in
microphysics underdelivered too. There was never divergence to recover -- the
lanes were already doing useful work.

It also reframes memory. DRAM at 9% with an 85% L1 hit rate means reads are
nearly free here, so trading arithmetic for cached loads is affordable, contrary
to what §4s suggested. §4s failed because it targeted the vertical sweeps, which
are 0.1% of RRTMGP time (§4l item 5) -- a targeting error, not evidence about
the trade.

**The untested lever:** §4k rejected occupancy after testing `blocks_per_sm = 2`,
which drove registers to 128 for 16 warps/SM and lost to rematerialization. The
sm_80 occupancy steps are 255 -> 8 warps, 168 -> 12, 128 -> 16. The 12-warp
middle step was never tried, and it is the one this project's own notes name as
the A100 target. At 256-thread blocks it is unreachable (two blocks need
2x256x168 > 65536 registers); it needs 128-thread blocks, 3 per SM.

### 4v. Occupancy via register capping loses at every step

§4k rejected occupancy after one test at 16 warps. §4u noted the 12-warp middle
step had never been tried and is the one this project's own notes name as the
A100 target. Tried it: 128-thread blocks with `maxregs = 168`, three blocks per
SM.

| register cap | warps/SM | radiation |
|---|---|---|
| 255 (shipped) | 8 | baseline |
| 168 | 12 | **+2.91%** |
| 128 (§4k) | 16 | **+3.93%** |

Null bands on the same base: radiation -0.64%, longwave -0.71%, shortwave
-0.56%. Both caps are far outside them, and shortwave alone is +4.08%.

The response is monotonic: the harder the cap, the worse the result. ptxas meets
a register budget by rematerializing rather than spilling (local memory stayed
zero in §4k), and the recomputation costs more than the extra warps return --
at 1.5x occupancy as well as 2x.

**Occupancy is closed as a lever on these kernels.** The remaining route is to
RELIEVE register demand so occupancy rises on its own, not to cap it: move live
state and recomputed work off the register file, which ncu says is the saturated
resource while both compute and memory pipes sit idle (§4u).

### 4w. Idle memory pipes do not make loads cheap on a latency-bound kernel

ncu says these kernels run at 19.89% SM throughput, 9.00% DRAM throughput and an
85.33% L1 hit rate (§4u). I read that as "the memory system is idle, so moving
work off the register file onto it is affordable", and tested it by caching
`log(p_lay)` -- computed once per column-layer in `refresh_transposed_state!`
instead of ~224 times per layer in the g-point loop.

| | baseline | mod | | null |
|---|---|---|---|---|
| longwave | 5688.2 | 5769.9 | **+1.44%** | -0.71% |
| shortwave | 5019.7 | 5091.0 | **+1.42%** | -0.56% |
| radiation | 10707.8 | 10860.9 | **+1.43%** | -0.64% |

Worse, and both bands move together as a change in shared gas optics should.

**The inference was wrong.** Low DRAM utilization on a latency-bound kernel does
not mean there is spare capacity to spend: the pipes are idle *because* the
kernel is stalled, not because it has room. Adding a load adds latency to the
dependency chain, and with 0.25 eligible warps per scheduler there is nothing to
hide it behind. Bandwidth headroom and latency tolerance are different things,
and only the second one matters here.

ptxas also has `p_lay` as loop-invariant across the g-point loop and can hoist
the `log` itself, so the arithmetic saving was probably zero to begin with while
the extra slice cost a load per layer per g-point plus a larger working set.

Five attempts on these kernels now, and the pattern is consistent:

| change | result |
|---|---|
| 2 blocks/SM, 128 regs, 16 warps | +3.93% |
| 128-thread blocks, 168 regs, 12 warps | +2.91% |
| cache layer coefficients between sweeps | nothing (targeted the 0.1% sweeps) |
| cache log(p_lay) | +1.43% |
| binary search in `loc_lower` | **-26.9%** |

The only winner reduced *instruction count on the dependency chain* using
registers alone -- a linear scan became `ceil(log2(n))` iterations, adding no
memory traffic and capping no registers. Everything that added a load or forced
a register budget lost.

**Rule for these kernels: reduce instructions, touch neither memory nor the
register cap.**

### 4x. Reciprocal multiplies in the gas optics: not significant

The interpolation divides by the reference grid spacings four times per layer per
g-point, and both spacings are constants the loader already computes.
`ReferencePoints` was given their reciprocals so the inner loop multiplies --
the one shape that has worked here (fewer instructions, no added memory, no
register cap).

| | baseline | mod | | null | excess |
|---|---|---|---|---|---|
| longwave | 5688.2 | 5646.4 | -0.73% | -0.71% | 0.02 |
| shortwave | 5019.7 | 4952.5 | -1.34% | -0.56% | 0.78 |
| radiation | 10707.8 | 10598.9 | -1.02% | -0.64% | 0.38 |

Longwave lands exactly on its null. Radiation's 0.38-point excess is inside the
per-kernel null spread (-0.24% to -0.87%). **Rejected** -- and it was never free:
`a*(1/b)` is not bit-identical, and both quotients feed `unsafe_trunc` to choose
a table cell, so a last-bit difference can select a different cell.

Probable reason it did nothing: ptxas already hoists these divides. Both
divisors are loop-invariant across layers AND g-points, so the division is
computed once per kernel regardless, and only the multiply remained in the loop
either way.

**Comparing by kernel name breaks when a type parameter changes.** Adding `FT`
to `ReferencePoints` changed the mangled symbol, so `top-kernels.csv` showed the
radiation kernels with a baseline column and an empty mod column -- the join
silently found no match. The numbers above come from aggregating the profiles by
symbol prefix. Any change to a type that appears in a kernel signature has this
effect, and an empty column is easy to mistake for a missing kernel.

### The RRTMGP ledger

| attempt | mechanism | result |
|---|---|---|
| binary search in `loc_lower` | fewer instructions | **-26.9%** (merged upstream) |
| night-column skip | skip work | -2.63% |
| 64-thread blocks | scheduling | nothing |
| 2 blocks/SM, 128 regs, 16 warps | cap registers | +3.93% |
| 128-thread blocks, 168 regs, 12 warps | cap registers | +2.91% |
| cache layer coefficients between sweeps | add memory | nothing (hit the 0.1% sweeps) |
| cache log(p_lay) | add memory | +1.43% |
| reciprocal multiplies | fewer instructions | not significant |
| fuse the clear-sky and all-sky solves | do the shared optics once | **the second win** (`exp/2026-09-24-fused-radiation`) |
| slim the kernel's payload | fewer registers | nothing: descriptors cost 0 registers |

Two wins, and both came from deleting redundant work rather than from making the
same work faster. Everything in between was scheduling, register budgets,
caching, or arithmetic the compiler was already handling. The kernel is
latency-bound at 0.25 eligible warps per scheduler with no divergence to recover
(§4u) and occupancy hard-capped by real register demand, so the sentence this
ledger carried for weeks --- **further gains need the algorithm to change, not
the code** --- was right, and the fusion is what changing the algorithm looked
like: `rad: allskywithclear` ran the whole solver twice, and the two passes
differ only by the cloud increment, so one copy of the gas and aerosol optics was
pure duplication. Figures are pinned to the tag from the Q&A answer "Can the
clear-sky diagnostics be had for less than a second radiation solve?" -- not
repeated here.

The pattern is worth naming, because it is now 2 for 2 against 7 for 0 the other
way: look for work the configuration performs twice before looking for a faster
way to perform it once.

### 4y. Hoisting the gas-optics fractions out of the g-point loop, priced

ESTIMATED, NOT MEASURED. The figures below are arithmetic on numbers already in
this file; nothing was run. Recorded so the next person can check the reasoning
before spending a GPU on it.

The fused kernel is one thread per column with `for igpt in 1:n_gpt` outermost
and the layer loop inside the optics, so `compute_gas_optics_core` runs n_gpt x
nlay times per column -- 256 x 63 for longwave. Of what it computes, `tropo`,
`jftemp`, `jfpress` and `vmr_h2o` depend only on (layer, column), and the eta
fractions only on (layer, band). Only the two table lookups, `kmajor` and the
minor contribution, actually depend on the g-point. So roughly a 256-fold
redundancy sits in plain sight, and the instinct is to cache it per (column,
layer).

The ledger argues the prize is smaller than it looks. The binary search in
`loc_lower` bought -26.9%, and it was an optimization OF this same slice: it
turned an O(59) scan into ~6 steps. Taking S as the original scan's share of
kernel time, 0.898 S = 0.269 gives S ~= 0.30, so the pressure search now costs
about 0.03 of the kernel -- eliminating it entirely is worth ~3%, because the
binary search already collected that ground.

What is left is not arithmetic but loads: per (layer, g-point) the core does
roughly fifteen global reads (the `ln_p_ref` steps, `t_ref`, three `vmr`
lookups, `vmr_ref`, `key_species`) where a cache would do about six. On a
kernel that is latency-bound with 0.25 eligible warps per scheduler (4u),
REMOVING dependent loads is the one lever that has not been tried -- 4s failed
by ADDING stores, which is the opposite. Estimated ceiling: a 2:1 cut in the
optics' memory operations, optics being 88% of a solve and radiation 25% of
kernel time after the fusion, is 3-4% of kernel time, or about 2-3% SYPD at the
69% radiation pass-through. Above the +-2% noise floor, but not far above it,
against a substantial and error-prone implementation.

So this is worth a counterfactual probe before an implementation: compute the
fractions once per column, wrong on purpose, and time it. That bounds the prize
in one run without threading a cache through three call layers. If the bound
comes in under ~5% of the solve, the idea is dead and the ledger's closing
sentence stands.

### 4z. The radiation kernels' registers are arithmetic, not payload

`results/radiation-registers.toml`, compiled with `launch=false` so nothing runs.

| variant | registers | spill |
|---|---|---|
| longwave fused, cloud + aerosol | 255 | 216 B |
| longwave fused, cloud only | 255 | 112 B |
| longwave fused, neither | 255 | 56 B |
| shortwave fused, cloud + aerosol | 255 | 256 B |
| longwave UNFUSED, cloud + aerosol | 255 | 192 B |

Dropping the entire aerosol lookup -- eleven array fields -- frees zero
registers, as does dropping the cloud lookup. Array descriptors live in
parameter space, so a slimmer payload buys nothing here. That closes the
question "are we spending registers on data we do not use", which was worth
asking because the microphysics kernel answered it the other way: there,
parameters as const globals took 246 registers to 101, and slimming the
evaluator struct beat skipping 88% of the physics (4r).

Folding the one foldable payload cannot reach the step either. `RRTMGPParameters`
is seven Float32 scalars riding inside the source struct, and the next occupancy
step is 170 registers, so the shortfall is 85. Capping registers to force that
step was measured at 2.91% slower (4v).

Two corrections. Radiation does **not** run at 255 with zero spill, which this
repo asserted in the `radiation-ncu` stage comment: every variant spills, even
with no cloud or aerosol lookups. And fusing the two skies added 24 bytes of
spill (192 -> 216), not the large increase its +10% might suggest -- the
unfused kernel was already over budget.

So the occupancy lever is closed from both ends, and the ledger's closing
sentence holds for a third mechanism.

### 4ae. The fold can be decided by compiling, not by profiling -- and not by counting parameters

`docs/fold-decision-rule.md` and `results/fold-decision.json`, which
`scripts/export-fold-decision.py` assembles from the stages below. The figures
live there; this is the reasoning.

The natural rule for "is this kernel worth folding" is the size of its parameter
set, and it fails. One parameter payload produced savings from zero to the whole
of it, at six sites in the same source file. The payload bounds them, so it
prices the prize; it orders nothing, because a bound that every outcome from
nothing to everything respects predicts none of them. A small payload does not
mean a small prize either: the Thermodynamics call passes a parameter struct it
never spends registers on, so there was nothing to recover whatever the size
suggested.

Size earns its keep in exactly one place, and 4z is the example rather than
anything in the microphysics work: `RRTMGPParameters` is too small to close the
gap to the next occupancy step however perfectly it folds, which settled that
candidate by arithmetic alone. So the parameter count can veto and cannot
approve.

What does predict is const globals, which are the ceiling of any constant-
folding scheme. A body whose register count does not move when its parameters
become compile-time constants cannot be folded by any means, and that is a
compile-only measurement -- `CUDA.@cuda launch=false` and `CUDA.registers`, no
simulation, minutes. On the record it matched `Val` wherever both were measured,
and it flagged in advance exactly the sites where a fold went on to return
nothing, with no false condemnations. Both failures this project actually hit --
the evaluator's struct field boundary (4ac) and a kernel not paying for its
parameters at all -- were catchable before the fold was written.

That is the useful conclusion and it is a process one: **a profile prices a
fold, it does not decide one.** The occupancy screen (4ab) and the device-share
screen come from measurements the pipeline already holds, the const-global probe
is minutes, and 4ad's finding that a payoff is a property of the current kernel
body rather than of the pattern is the reason to keep the decision cheap --
it has to be redone whenever upstream moves.

Two things the record does not settle, both stated in the file rather than left
to the reader: the occupancy threshold is bracketed rather than located, and
every kernel that stayed flat is also a small one, so these four kernels cannot
separate occupancy headroom from device share.

### 4ad. The occupancy step sets the SIZE of the fold's payoff, not whether there is one

`results/param-fold.json` for the current stack and
`results/param-fold-prior.json` for the stack before the 2026-10-07
re-baseline; the figures are injected into `docs/val-fold-scope.md`, which
the CliMA/ClimaCore.jl#2676 answer cites as its document evidence. Read from the nsys databases
rather than `results/top-kernels.csv` --- that table averages over a kernel
name, and `set_sgs_moments_and_cloud_fraction` covers two kernels at different
register counts.

**An earlier version of this section claimed the payoff was all-or-nothing: a
fold either reaches the next occupancy step or buys nothing.** Three kernels
had crossed a step and paid, and a fourth had not and gained nothing, which
read as a clean control. It was wrong, and the way it was wrong is instructive:
that fourth kernel saved five registers. Nothing distinguished "missed the
step" from "barely changed the kernel," and the conclusion helped itself to the
stronger reading.

The re-baseline separated them. Upstream threaded a vertical-velocity argument
through the microphysics path, which pushed the updraft kernel's register count
up far enough that ClimaCore chose a smaller launch block for it, and it lost
the step it had crossed before. The same fold, on the same kernel, now saves a
large number of registers and crosses nothing --- and still pays, modestly.
A fold that misses a step is not a fold that does nothing.

What the step itself is worth is now measurable, because two kernels switched
sides between the stacks and in opposite directions. The updraft kernel lost
its step and gave back most of its payoff; the SGS-moments kernel, whose
baseline register count fell under the same upstream change, gained a step and
picked up a comparable amount. Both moved the way the step predicts. This is
not a controlled A/B --- the change that moved the step also changed the kernel
bodies --- but two kernels agreeing in opposite directions is hard to arrange
by accident, and it is a much better-founded claim than the one it replaces.

The quantity that decides the large payoff is warps per SM, not registers, and
the two are not interchangeable because **ClimaCore sizes the launch block from
the register count**. At a fixed block size the biggest register saving in this
set would have changed nothing: both arms fit exactly one block per SM. The
launch configurator is what converts a saving into residency. So the question
to ask of a candidate kernel is its distance to the next step, computable from
registers and block size before any code is written --- and the corollary, which
this re-baseline demonstrated, is that the distance is not stable under
upstream change. A fold that pays today can stop paying because someone added
an argument.

Spill is not the mechanism here, which is worth separating from the
CloudMicrophysics #750 precedent in 4r where it was: `localMemoryPerThread` is
0 in both arms for every kernel in this set. The isolated probe body spills
because it is compiled without the launch configuration the model gives it; the
kernels the model runs do not.

A practical note on the export, since it failed on the rebase: ClimaCore builds
a kernel's name from its source file and line, so every one of these names
moved when upstream inserted code above them, and
`scripts/export-param-fold.py` matched on the old lines and found nothing. It
now selects by total device time rank within a name pattern, refuses when the
claimed ranks are not well clear of the first unclaimed one, and cross-checks
the ranking against source order so a swap fails loudly instead of silently
relabeling two kernels.

A second export fix, from stacking another treatment on this one: the device
total over every kernel in the arm stops measuring the fold the moment the mod
arm carries anything else, and the #2676 answer was templating exactly that
number as the fold's device-wide effect. The export now also reports a subtotal
over the kernels the fold was applied to, which is what the answer cites. The
general form is worth keeping: a whole-arm aggregate is only a treatment's
effect while the arm has one treatment in it, and nothing in the file says
which case it is unless the file is made to say so.

For CliMA/ClimaCore.jl#2676 the answer is narrower and more useful than "yes":
the fold pays roughly in proportion to the registers it frees, and pays a step
change on top when the freed registers let another block onto the SM. 4ab
bounds how many kernels could be in that second position.

### 4ac. The evaluator struct erases the fold, and that is the whole story

`results/val-params-registers.toml`. All of these run the REAL
`integrate_over_sgs` over the real quadrature; they differ only in where the
parameters live.

| parameters | registers | spill | warps/SM |
|---|---|---|---|
| in the evaluator's FIELDS, from kernel arguments | 255 | 856 B | 8 |
| in the evaluator's TYPE | **93** | **32 B** | **16** |

162 registers, 27x less spilling, and occupancy doubles. The field variant
reproduces the production kernel, which ncu measures at 255 registers and
12.5% occupancy, so this is the real situation and not a probe artifact.

It explains the null results above. `microphysics_tendencies_1m` builds a
`Microphysics1MEvaluator(scheme, cmp, thp, ...)` holding the parameters as
FIELDS. A caller handing it a compile-time constant -- a const global, a Val,
anything -- has that constant stored into a struct and read back at run time.
The fold is erased at the struct boundary, which is why 4aa measured Val at
exactly zero through this path while measuring 206 -> 91 on a body that calls
the physics directly.

Two earlier conclusions were wrong for this reason and are withdrawn:

  * "Payload folding is dead for microphysics" (4aa). It is not; it was being
    tested through a boundary that discards it.
  * "The 255 is intrinsic to the computation." It is not. One evaluation with
    folded parameters, inside the same nine-point loop, is 93 registers.

The loop was never the problem, and neither was inlining.
`sum_over_quadrature_points` already loops dynamically rather than unrolling
and says so in a comment, and compiling with `always_inline` off changes
nothing (255, and more spill).

So the change worth making is in ClimaAtmos, which owns the evaluator: carry
`cmp` and `thp` as type parameters rather than fields. The kernel is
latency-bound -- ncu gives 0.38 eligible warps per cycle, 31.8% compute
throughput, 4.78% DRAM -- so doubling occupancy has room to convert, and the
cost is a specialization per parameter set rather than per parameter value.

Generalizes to CliMA/ClimaCore.jl#2676 in a way worth stating: putting
parameters in `Val` works only if nothing boxes them back into a struct field
on the way to the arithmetic. The functor-and-evaluator pattern this codebase
uses to avoid closures does exactly that, so the issue's idea needs the
boundary fixed before the wrapping is worth anything.

### 4ab. Registers cap occupancy for most kernels, but only a third usefully

`results/pointwise-registers.json`, from a wide ncu run with static launch
metrics only (no kernel replay, so the whole population costs one job).

| | kernels |
|---|---|
| profiled in a 120-step run | 241 |
| registers are the binding occupancy limit | 213 |
| already at full occupancy | 98 |
| **capped by registers alone AND below full occupancy** | **86 (35.7%)** |
| of those, sitting at the 255 cap | 5 |

The middle two rows are the trap. "Register-limited" sounds like 88% of the
population is addressable, and the first version of this analysis reported
exactly that -- but a register limit that still permits full occupancy costs
nothing, and 98 kernels were already at 100%. The number that matters is 86.

Two corrections to §4aa fall out, and the second is a correction to a
correction:

  * The kernels at the cap are named now: both fused radiation kernels and
    `non_orographic_gravity_wave_forcing`.

    **Corrected 2026-11-04.** This bullet used to name two
    `set_microphysics_tendency_cache` kernels among them and put five kernels
    at the cap at 12.5% occupancy. That was wrong on its own source: the
    `results/ncu/pointwise-details.csv` this section cites records those cache
    kernels at 118 registers, and the live nsys profile records the two the
    model actually launches at 129 and 117, holding 18.8% and 25.0% of warp
    capacity rather than 12.5%. Only the two radiation solves and the
    gravity-wave forcing are at 255. `at_register_cap` in
    `results/pointwise-registers.json` said three all along, against the five
    in this prose.

    The error mattered because of what the paragraph below drew from it. It
    excused the largest two kernels in the profile from register work on the
    grounds that a kernel at the cap spends any freed register on live state --
    and they are not at the cap. `docs/experiments/wave-census.md` has the
    current census.
  * The 255 figure from the compile-only probe was **right**, and the frozen
    `results/kernel-resources.csv` showing 32-128 registers for that cache was
    the stale thing. I had used the stale table to call my own probe an artifact
    of `always_inline`, which was the wrong way round. A frozen table pinned to
    `exp/2026-09-07-evaluator-repeat` predates the 2026-09-21 stack update; it
    is not evidence about current code, and treating it as such reversed a
    conclusion. This is the failure mode AGENTS.md warns about for frozen
    stages, arriving from the direction nobody watches: the stale artifact was
    not displayed beside something mismatched, it was used to overturn a fresh
    measurement.

What it means for the Val idea: payload folding is worth testing on the
addressable kernels BELOW the cap, where a saving can still convert to
occupancy. For the ones AT the cap the live state has to come down instead,
which is what splitting a kernel does. §4r and the comments in
`microphysics_cache.jl` record that hoisting invariants out of the quadrature
was already worth doing twice.

And the kernels worth the most are **below** the cap, not at it, which is the
opposite of what this section said until 2026-11-04. The two
`set_microphysics_tendency_cache` kernels and `update_implicit_1m_tendency` are
the three largest in the profile and sit at register counts that still cap
their occupancy, so a register saving there can convert. That is where the next
chunk is, and `docs/experiments/wave-census.md` prices it against the
alternatives rather than ranking it by register count alone.

### 4aa. Folding the microphysics parameters is huge in isolation and nothing in place

`results/val-params-registers.toml`, compiled with `launch=false`.

| body | parameters as | registers | spill | warps/SM |
|---|---|---|---|---|
| one evaluation | runtime arguments | 206 | 32 B | 8 |
| one evaluation | const globals | 91 | 32 B | 16 |
| one evaluation | **Val type parameters** | **91** | 32 B | **16** |
| quadrature (9 points) | runtime arguments | 255 | 760 B | 8 |
| quadrature (9 points) | const globals | 255 | 736 B | 8 |
| quadrature (9 points) | **Val type parameters** | **255** | 736 B | **8** |

Val reaches exactly what const globals reach, in both bodies, so the mechanism
works: an isbits struct as a type parameter is folded to literals. Both
parameter sets qualify -- 348 bytes for the 1M parameters, 104 for
thermodynamics. And it needs no CloudMicrophysics release, which is what blocks
most work here: `microphysics_tendencies_1m`, `Microphysics1MEvaluator` and
`integrate_over_sgs` are all ClimaAtmos code.

In isolation that is 115 registers and two occupancy steps. On the path the
model runs it is **zero**, because the nine-point loop is already past the
255-register cap and spilling 760 bytes; registers freed from the payload are
immediately taken by the loop's live state.

The lesson is about the measurement, not the mechanism. An isolated body at 206
registers has room for a payload saving to show up in the register count. The
real kernel is clipped at the cap, so the same saving shows up only as 24 bytes
less spill. Any register experiment run on a layer rather than on the kernel can
mislead this way, which is the caveat §2c flagged and this settles.

What it leaves: the microphysics kernel is limited by the quadrature's live
state, not its payload. Reducing that means fewer points or fewer live values
per point -- and order 2 was priced and withdrawn, because it changes the
majority of cells (6a).

## 6. Launch-overhead work, and why most of it is unsupported

Figures live in `docs/experiments/launch-cost.md`, injected from
`results/experiments/launch-cost/stats.json`. Read section 2b-i before using any
of them.

### 6a. This line of work repeated a mistake the project had already made

On 2026-09-17 I measured GPU idle and host gaps from an nsys profile, concluded
the host was starving the GPU for about 14% of a step, and built a case for
kernel fusion on it. **Section 2b-i, written on 2026-09-01, had already ruled
that out**: most of the idle in an nsys profile is the profiler. The tracing
volume is roughly 33 traced CUDA API calls per kernel launch, each carrying
injection cost that is smeared across the timeline, and the profiled window does
not even run at the same rate as the unprofiled one.

Its conclusion is unambiguous, and I did not check it:

> Any "the GPU idles 31%, therefore fusion/launch-count work is worth X"
> argument built on the numbers in 2b is unsupported. Kernel times from nsys
> remain trustworthy; the gaps between them are not a model of the real run's
> host behavior.

What that invalidates, and what survives:

| claim | status |
|---|---|
| 3,301 launches/step; 1,737 under 25 us | **stands** --- device-side counts |
| kernel times, per-kernel comparisons | **stands** --- device-side |
| driver calls per launch (25.5 `cuCtxGetId`, 10.8 `cuStreamGetCaptureInfo`) | counts stand; the time attributed to them does not |
| GPU idle ~40% of a step | **unsupported** --- largely profiler |
| host gap is ~14% of step time | **unsupported** |
| marginal launch cost 6.74 us | **contaminated** --- measured under nsys, so it includes per-launch injection cost, and is an upper bound |
| fusion ceiling ~3% of a step | **upper bound at best**, since it is priced with the above |

The earlier 18.51 us figure was withdrawn for a different reason --- it compared
runs profiled a day apart, and host gap varies about 30% between sessions
(4,656 / 6,837 / 6,214 ms for identical code). Both retractions have the same
root: **host-side timing taken from nsys is not a measurement of the real run.**

### 6b. How to price a launch honestly

Not under nsys. Section 2b-i names the ground truth: the unprofiled AMIP stage,
whose wall time is what SYPD is computed from. The probe already exists as a
ClimaAtmos branch that adds a known number of launches per step; running it
through `amip-baseline`/`amip-mod` instead of the nsys stages gives a SYPD
difference attributable to launch count, with no profiler in the path.

That has not been done. Until it is, the fusion ceiling should be quoted as "at
most about 3%, measured under a profiler that inflates exactly this quantity",
and the honest summary is that we do not yet know what a launch costs in a real
run.

### 6c. What still points at the host

Two things survive independently of the profiler argument:

  * The conversion ratio in section 3a, from unprofiled AMIP runs: -5.37% of GPU
    kernel time bought +1.87% SYPD, about 35% pass-through. Kernel time is
    therefore not the whole story, whatever the profiler says about gaps.
  * CUDA.jl really does issue about 25 context queries and 11 capture queries
    per launch. Those are calls the library makes; nsys reports them rather than
    causing them. Whether they cost enough to matter is unmeasured.

A newer CUDA.jl is blocked regardless: v6 removes `CUDA.shfl_recurse`, which
ClimaCore's CUDA extension extends.

## 8. Closed lines of work, and where their evidence lives

On 2026-10-08 the pipeline was cut back to what bears on SYPD for AMIP. Five
questions were retired from `calkit.yaml` along with the eight stages that
existed only to answer them. Nothing is lost: each question's evidence was
pinned to a tag with `git_ref`, and at that tag the stages are not frozen and
their inputs exist, so `git checkout <tag> && calkit run <stage>` reproduces the
figures. They are deliberately absent here --- this file carries reasoning, and
the numbers belong to the tag that measured them.

The test for retiring a question is not "is the answer still true" but "would a
different answer change what we do next". All five were already settled.

  * **The ceiling on kernel fusion**, at `meas/2026-09-19-launch-cost` with
    `docs/experiments/launch-cost.md`. Answered: the ceiling is small and no one
    package can deliver it, which closed the line of work rather than directing
    it. Section 6 records why most of the launch-overhead case was unsupported;
    the write-up and its stage stay on main as the worked example AGENTS.md
    points at for the Markdown-stage mechanism.
  * **Whether the SGS microphysics cache kernel can be sped up from inside one
    package**, at `exp/2026-09-15-microphysics-cache-atmos`. Answered yes, by a
    clear-air early-out plus a slimmer evaluator payload --- and then overtaken.
    Section 4ac found the evaluator struct was erasing the parameter fold at the
    struct boundary, so the lever is register payload, not the guard. Keeping
    both answers side by side invited reading the superseded one first.
  * **Whether the radiation kernels can be made faster without changing
    results**, at `exp/2026-09-12-rrtmgp-optics`,
    `meas/2026-09-12-rrtmgp-bit-identical` and
    `meas/2026-09-13-binary-search-alone`. Answered: a binary search replacing a
    linear scan in RRTMGP's aerosol-optics interpolation. It merged upstream as
    CliMA/RRTMGP.jl#628 and is now baseline in **both** arms, so the question no
    longer describes a difference this project can measure.
  * **Whether the nine-point SGS quadrature earns its throughput**, at
    `b668913`, with `docs/sgs-quadrature.md` at that rev. Answered yes: reducing
    the rule changes real cells, because the ice formation and liquid freezing
    upstream re-enabled on 2026-09-21 are nonlinear in temperature away from
    saturation, and the quadrature integrates over temperature too. Section 6a
    keeps the full reasoning. A "yes" here is a direction closed, and it was
    costing two GPU stages and a document stage per pass to re-confirm.
  * **How much of a profiling job is compilation, and whether caching recovers
    it**, at `0551f45` and `compile-time-warmup-ab`, with `docs/compile-time.md`.
    A negative result, and negative results do not need re-measuring: the
    GPUCompiler on-disk cache writes nothing, and the PrecompileTools warmup
    package made the job slower rather than faster.

### 8a. Three GPU stages were running for nobody

The audit that prompted the cut found `radiation-ncu`, `microphysics-bound` and
`keyed-mcica` producing outputs that no question cited and no downstream stage
consumed --- about three GPU-hours per green pass, spent on files nothing opened.
`radiation-ncu` was the single most expensive stale stage in the pipeline.

They were not mistakes at the time; each answered a live question once, and
stayed behind when the question moved on or was rewritten to cite something
else. Nothing in the pipeline notices this, because DVC tracks whether an output
is up to date and never asks whether anyone wants it.

So the check is worth running deliberately, and it is mechanical: for every
stage output, does a question cite it, or does another stage declare it as an
input? Follow `from_stage_outputs` when doing this --- four stages in this
pipeline are reached only that way, and a check that misses the indirection
reports live stages as orphans.

The same audit found `scripts/measure-fusion-mismatch.jl` had been dead for
weeks, referenced by nothing. Two of the scripts deleted in this cut had been
repaired hours earlier the same day, and one ncu kernel filter had just been
made to resolve its target dynamically instead of hardcoding a source line.
Fixing a measurement is not evidence that the measurement is wanted; ask what
reads the output before repairing the thing that writes it.

## 8b. A measurement is of a branch, not of an idea (2026-10-08)

The fused clear-sky work exists as two implementations of the same idea on two
RRTMGP branches. The stacked +28% was measured on `pb/optics-split-rebased`,
while the open PR, CliMA/RRTMGP.jl#631, is `pb/fused-clear-sky`: the same
restructuring with different entry-point names, different accumulator fields,
and keyed McICA sampling that the other does not carry. The pipeline recorded
the submodule SHA faithfully the whole time. Nothing recorded that the SHA was
not the thing being proposed, because no stage was asking.

Re-measuring the arm against the PR heads is what settled it, and the headline
reproduced to 0.07% --- so the two implementations are performance-equivalent and
the single-treatment figure measured on the older branch transfers. Worth
knowing that this was not predictable: the renames were cosmetic, but keyed
sampling is a real behavior change, and "the diff looks equivalent" is not a
measurement.

Two mechanisms came out of it, both cheap and both general:

  * **A verification script should resolve the API, not spell it.** The
    fused-radiation check broke twice on renames, 24 minutes into a GPU job each
    time. It now looks up each entry point and accumulator from a list of known
    names, fails with a message naming the branches if none matches, and records
    which it found in its own output. The evidence then states which
    implementation it measured instead of leaving that to be inferred from a
    submodule pointer.
  * **A frozen snapshot should carry the snapshot it supersedes.** Re-measuring
    the same treatment on a different implementation leaves the old frozen file
    describing a stack that no longer exists. `export-combined-stack` read
    its own previous version out of Git at that file's last commit and recorded
    the delta, so the re-measurement was injected rather than asserted, and the
    reason a pinned single-treatment figure still transferred was in the file
    beside the figure. The stage was retired with its question on 2026-10-09
    (8d); `pass-through` carries the same read-out-of-Git mechanism.

The sharper lesson is about criteria. The check's tolerance had been written for
keyed sampling, where the reference is bit-reproducible and the fused solve must
agree to Float32 roundoff. Run against the unkeyed branch it failed on numbers
that were fine, because the reference no longer agreed with itself. The fix was
not to loosen the threshold but to let the measurement choose the test: compare
the reference against itself first, and demand roundoff equality only if that
control is zero. Changing a criterion after a failure needs saying out loud, so
it was verified arithmetically against the already-measured file before any GPU
was spent, and the branch that was taken is now written into the output.

That self-selection then paid for itself without an edit. On #631 the control
came back exactly zero, the strict branch engaged on its own, and the same stage
that had been passing a resampling-band test became an equality test --- the
stronger claim, arrived at by measuring rather than by assuming.

## 8c. An upstream rewrite can take an occupancy step away (2026-10-09)

ClimaAtmos #4874 and #4875 fused the sigma_S quadrature pass and the
cloud-fraction evaluation into one `DataLayouts.foreach_point` kernel. Both arms
were re-measured on that main. The baseline got faster and the mod arm did not
move at all, so the stack's advantage fell by almost exactly what the baseline
gained.

I predicted the wrong cause and should not have. Two `TD.q_vap_saturation` calls
in the newly fused kernel still took the thermodynamics parameters bare, which
they could when that code was a separate broadcast, so the closure captured the
struct in the very kernel the `Val` was there to keep it out of. That reads like
a complete explanation: a broadcast captures each argument independently, so one
bare term puts the parameters back in the argument buffer whatever the other
terms do. It was true and it was irrelevant.

Closing it and re-measuring moved the AMIP pair by less than the noise floor,
and the device decomposition said why. `set_sgs_moments_and_cloud_fraction` is
under a third of a percent of the arm's device time; a perfect fold there cannot
pay, because there is nothing to win. Meanwhile the real loss was elsewhere
entirely: the updraft kernel and the cloud-fraction kernel **lost occupancy
steps** when the rewrite changed their register counts, and gave back payoff
accordingly. Different cause, different lever --- launch bounds, not more
folding.

Two things to carry forward:

  * **Price the kernel before explaining it.** A mechanism that is obviously
    real is not thereby worth measuring. The first number to reach for is the
    kernel's share of device time, which caps the whole argument, and it was
    already in `results/param-fold.json` before I wrote the hypothesis.
  * **A fold's payoff is not a property of the fold.** It is a property of where
    the freed registers land relative to an A100 occupancy step, and an upstream
    change that touches the kernel body can move a kernel across that line in
    either direction without anyone intending it. `results/param-fold-prior.json`
    exists to price the step from such a move; that snapshot now holds a stack
    two rewrites back, and the comparison it supports has gone one-sided because
    the kernel that supplied the gaining side no longer crosses a step. A
    held-still prior ages; the comparison should read the preceding measurement
    out of Git the way `pass-through` does.

## 8d. The radiation questions close (2026-10-09)

CliMA/RRTMGP.jl#631 merged and released as RRTMGP 1.1.0, so both arms now dev
RRTMGP at main and the fused all-sky/clear-sky solves are in the baseline. Three
questions went with it, along with the eight stages that existed only to answer
them. The same test as section 8 applies --- not "is the answer still true" but
"would a different answer change what we do next" --- and a treatment that is
upstream in both arms cannot answer either way, because the project can no
longer measure a difference it does not have.

  * **Whether the clear-sky diagnostics could be had for less than a second
    radiation solve**, at `exp/2026-09-23-fused-lw-optics`,
    `exp/2026-09-24-fused-radiation` and `meas/2026-09-26-fused-remeasured`,
    with the per-call agreement check at `meas/2026-09-25-fused-state-divergence`.
    Answered yes, and merged. Its stages were `radiation-split`,
    `fused-lw-check`, and the five-stage `state-*` divergence cluster.
  * **How much of the radiation cost was clear-sky diagnostics**, at
    `exp/2026-09-22-clearsky-bound` with `meas/2026-09-11-radiation-occupancy`.
    Answered: about half, and the bound it priced was the question put to the
    science owners. Fusing the two passes delivered most of it with the
    diagnostics kept, which is what made the bound moot.
  * **Whether the fused radiation and the parameter fold composed**, with
    `export-combined-stack`. Answered yes, and the reasoning worth keeping is
    in section 7: two treatments on disjoint kernels save disjoint absolute
    time, so against a common baseline their percentages add. Amdahl bites when
    speedups are compounded, not when savings are. With radiation upstream
    there is only one treatment left to compose.

The three `exp/*` tags are rows in `experiments.csv`, which is generated from
those tags, so they are indexed whether or not a question cites them. The three
`meas/*` tags are not indexed --- the generator reads `exp/*` only --- and the
retired questions were the only thing pinning two of them, which is why they are
named here. A tag nothing points at is reachable but not findable.

Deleted with the stages: `compare-state-divergence.py`,
`export-combined-stack.py`, `measure-radiation-split.jl`,
`measure-state-divergence.jl` and `verify-fused-lw.jl`, by 8a's rule that a
script no stage runs is dead weight. `run-julia-script.sh` stays --- three live
stages use it, and AGENTS.md warns against touching its GPU-guard block.

## 8e. The null test measures the noise floor, and one criterion was inside it (2026-10-22)

CliMA/ClimaAtmos.jl#4879 merged, so the fold is in `main` and both arms sit on
one commit. `record-treatment` prints `arms differ in: NOTHING (null test)`,
which makes this pass a measurement of the pipeline rather than of a treatment,
and the first one that can say how large a difference has to be to mean
anything. The figures are injected into the question that uses them rather than
written here, per the rule at the top of AGENTS.md: see
`docs/wall-clock-conversion.md`, which the conversion question cites, and
`results/null-record/`.
`exp/2026-10-21-fold-same-revision` holds the fold's figures; this pass holds
the floor they should be read against.

On the device the chain reports what it should: the treated kernels do not move,
and the quadrature kernel shows the same register count and the same warps per
SM in both columns. Device-side nsys numbers are trustworthy, as section 2b-i
already had it, and this is the direct check of that.

The wall clock is the part worth remembering, because the three wall-clock
measurements of nothing --- the unprofiled AMIP pair, the step-breakdown pair
and the profiled nsys pair --- disagree with each other by several points, and
two of the three have the wrong sign. All three are zero. So a wall-clock result
of a few percent on one pair of runs is not a result; the fold's headline is a
small multiple of the spread rather than comfortably outside it; and the three
figures must keep being quoted separately, because a throughput ratio and a
duration reduction are not one number, and neither is an average of runs that
disagree this much.

The criterion that broke is the lesson. `compare-step-breakdowns.py` picked its
steady-state window as "after the last compilation spike", with a spike defined
as the mod arm running more than 200 ms slow --- a threshold chosen on a run
where the mod arm genuinely compiled extra specializations early. With identical
code and no compilation difference possible, the null test still found several
such spikes, and slightly fewer excursions the other way: the threshold was
inside the jitter all along, and the filter was counting noise in the direction
it happened to be looking. One of them landed in the final diagnostics cycle,
which pushed the window start past the end of the run and divided by zero.

A fixed threshold cannot work here, because the quantity it is compared against
has no fixed scale. The cutoff is now calibrated against the run's own jitter:
only the mod arm compiles extra specializations, so a step where the *baseline*
ran slow cannot be compilation, and the largest such excursion is a floor on
what noise alone produces. Only a penalty above it counts as evidence. Both runs
then find no spikes and settle on the first diagnostics boundary, and an
explicit guard reports an unusable window instead of dividing by zero.

This reaches back one step. The fold's published steady-state figure came from a
window that a noise spike selected, and the same data under the calibrated rule
gives a slightly larger saving. Both sit inside the sensitivity spread the stage
already recorded, so nothing published was wrong --- the sensitivity table was
doing its job, which is why this is a correction to a criterion and not to a
result. But a window chosen by jitter is a window chosen by nothing, and the
pinned record keeps the figure that was actually published rather than drifting
to the new one.

## 8f. Three pairs of the same code agree far more closely than the null test, and neither order nor hardware explains the gap (2026-10-26)

Section 8e concluded that a wall-clock result of a few percent on one pair of
runs is not a result, and read the null test's several points as the noise floor.
That conclusion was reached without ever running the same pair twice. This pass
did: the updraft-cache treatment was measured end to end, then the two AMIP
stages were forced to resubmit and it was measured again on the same committed
code, twice, the second time with the arms in the opposite order. The three
pairs agree to half a point. Figures are in `results/sypd-repeats.json`,
injected into `docs/wall-clock-conversion.md`, which the conversion question
cites as its document evidence.

That is several times tighter than the null test's apparent speedup between two
*identical* arms, and both cannot be run-to-run variation. Either the null
figure is a systematic asymmetry between the arms --- which every treatment's
headline would then sit on top of, making the honest effect the margin over it
rather than the headline --- or that one null pair was unlucky. The two
candidate asymmetries are both testable, and both have now been tested.

**Run order is not it.** The arms run one after the other, so running second
could be worth something; if it were worth all of the null's figure, one order
would measure T + A and the other T - A, so reversing the arms would move the
headline by twice the null. That prediction was computed and committed *before*
the reversed pair ran, which is what makes it a test --- `b30fb5c`, as
`predicted_if_order_explains_null_pct` in `results/sypd-repeats.json`. The
reversed pair came back near the other two instead: running second is worth a
tenth of a point, and the order-corrected figure is within the repeats' own
spread of the raw mean.

**Nor is the GPU.** SLURM hands out whichever device is free, so the arms need
not share one. `run_id` in the repeat record is a hash of both scheduler logs,
which makes the commit holding any past pair's logs findable from the record
itself --- so each pair's device assignment was recovered from history rather
than assumed. The three pairs span a matched assignment, a mismatched one, and a
second matched one, one of them with the baseline arm on the device this cluster
used to blacklist, and they agree inside half a point regardless.

The history agrees with the repeats rather than with the null. `census-null-tests`
walks the committed record for passes whose arms `record-treatment` found
identical in content, and the ones at earlier benchmark windows sit within a
fifth of a point of zero; the figure in question is the only null at the window
in use now. That census needed a guard worth keeping: before `record-treatment`
carried `always_run` it could be skipped while the pass went ahead, so one
commit pairs a null treatment record with a +12.6% measurement. A commit counts
only where one pass wrote both files.

So the caution stands --- a candidate worth a percent or two is not resolved by
one pair --- but its reason is back to noise, with the floor near the repeats'
own spread rather than the null's. What would settle it is a second null pair at
this window, two unprofiled AMIP runs. Until then the margin over the null is
worth quoting beside the headline, because the one reading this cannot exclude
is the one where the margin is the whole result.

It also cost a figure, which is the honest part. `diagnostics-cost` differences
a diagnostics-on run against a diagnostics-off one and subtracts the write-step
share measured separately, leaving a residual read as the sampling spread across
ordinary steps. Re-running the baseline arm alone, twice, with no code change at
all, swung that residual from its original value to zero and most of the way
back --- the three values are in the committed history of
`results/diagnostics-cost.json`. It is smaller than the spread between repeats,
so it never measured the sampling share; it bounds it. The stage now reads the spread out of the repeat record and says which of the
two it is, so the next pair restates the verdict instead of the prose carrying a
number that a re-run can erase.

Forcing the repeat needed a flag worth knowing: a scheduler stage under
`calkit dvc repro --single-item --force` harvests its own completed job instead
of submitting a new one, so it finishes in seconds and measures nothing.
`CALKIT_FORCE=1` in the environment is what reaches the scheduler. See AGENTS.md.

## 8g. A re-baseline moves where a fold pays, and three derived figures read the move as a loss (2026-10-27)

Pulling upstream `main` into both arms and re-measuring the implicit updraft
cache fold kept the end-to-end result (the pair is in
`results/sypd-repeats.json`, filed as its own treatment group because the diff
digest changed) but moved the mechanism entirely. On the prior stack the fold
took registers off the SGS quadrature closure and crossed an occupancy step
there. On this one that kernel saves no registers and moves by a fraction of a
percent, while a separate high-register specialization of the updraft tendency
cache disappears from the mod arm altogether: its work merges into the shared
pointwise closure at the lower register count. The device saving is intact and
is almost entirely that merge.

The lesson is not about the fold. Three different derived figures reported the
move as a collapse, each for its own reason, and all three had been correct on
the stack they were written against:

  * **`fold_attributable` is name-paired, so it drops exactly the kernel a fold
    merges.** It sums the targeted kernels that have a counterpart name in both
    arms, which is sound until the treatment changes the kernel *inventory* ---
    and changing the inventory is what a parameter fold does when it collapses
    two specializations into one. It reported the fold's saving two orders of
    magnitude low. `results/param-fold.json` now also carries `device_saving`,
    which takes the family total wherever a target is unpaired and records the
    `basis` it used; the exporter refuses outright if an unpaired target belongs
    to no declared family, rather than quietly omitting it.
  * **The consumer divided by it.** `compare-step-breakdowns.py` turns the
    device saving into a per-step prediction and compares the measured median
    step against it, and with the wrong numerator it wrote a conversion of tens
    of thousands of percent into `results/step-comparison.json` --- a number
    nothing could have meant, sitting in a committed results file, because no
    check asserts that a conversion is near unity. With `device_saving` it lands
    just above 100%, agreeing with the fold record's own figure.
  * **`vs_prior_stack` cannot see a merged kernel at all.** It compares each
    target across the two stacks by name, so the kernel the payoff moved *into*
    has no row, and the table reads as the fold losing two occupancy steps and
    most of its payoff. It now lists `unpairable_now` and says in its own note
    to be read against `device_saving`.

The shape worth recognizing: a subtotal that pairs by name is a measurement of
the treatment only while the treatment leaves the names alone. When the point of
the treatment is to change them, the aggregate that survives is the family total
over every matching name, which is why `FAMILIES` exists --- the mistake was
computing both and then dividing by the wrong one. Two of the three figures were
published, and the third was committed, before anyone looked at a kernel table.

The same pass turned up two instances of a related trap, where a re-baseline
makes a field *unavailable* rather than wrong. `results/sypd-repeats.json`
groups pairs by diff digest, so a re-baseline starts a fresh group whose spread
between repeats is zero until it is repeated. Reading `latest_treatment` for the
floor therefore returns zero, which flipped `diagnostics-cost`'s verdict on the
sampling residual from "a bound only" to "a measurement", and broke the
conversion document outright when it asked the new group which arm ran first.
Both now read `most_repeated_treatment`. And the same residual test took the
magnitude of a signed quantity: a sampling cost cannot be negative, so a
residual past minus the floor is not a small share but two differently-sourced
runs disagreeing by more than the quantity between them, which
`sources_inconsistent` now records. Taking `abs()` of it published a sign error
as a resolved measurement. The reasoning is in
[the diagnostics cost document](archive/diagnostics-cost.md).

## 8h. The second null says the floor at this window is a confound, not jitter (2026-10-31)

The fold merged upstream, so re-baselining both arms onto current ClimaAtmos
made them byte-identical and the pass became a null test for free. That was the
measurement [the wall-clock conversion document](archive/wall-clock-conversion.md) had
been asking for, and it came out against the reading that document carried.
Figures are in `results/null-census.json`, injected into that document, which
the conversion question cites as its document evidence.

Section 8f left two readings open: either the one null at this window was an
unlucky draw, which would put the floor near the three repeats' own half point,
or it is a systematic asymmetry every headline sits on top of. The second null
decides it. Both nulls at this window are positive, both are several times the
repeat spread, and the census now reports `current_window_all_same_sign`. Jitter
of the repeats' width cannot produce two draws that far out, so the floor here
is the mean of the two --- near two points, not half a point.

What two draws cannot separate is *why*. Either the mod arm is favored by
something that survives a re-baseline, or the jitter is simply wider across
stacks than within one, since the three repeats share a stack and the two nulls
do not. The distinction does not change what to do, because both readings say
subtract the same amount, so the census publishes `current_window_mean_pct` and
every consumer quotes a margin over that rather than over whichever null ran
last.

The reason this matters more than a wider error bar: a confound that repeats is
not reduced by averaging. Three repeats agreeing inside half a point looked like
a tight measurement and was a tight measurement *of the wrong thing* --- of how
repeatable one arm pair is on one stack, which is not the quantity a headline
needs.

### The values were re-injected; the sentences around them were not

The same pass flipped `sampling_resolvable` from false to true and
`sources_inconsistent` from true to false, because the diagnostics residual
crossed from negative to positive. Every value marker in [the diagnostics cost
document](archive/diagnostics-cost.md) rewrote itself correctly, as designed. The prose
between the markers still read "a sampling cost cannot be negative, so that is
not a small sampling share: it is the two differently-sourced measurements
disagreeing" --- immediately after a marker rendering a positive residual and a
marker rendering `false`.

So the injection mechanism keeps numbers from drifting and does nothing about
the claims built on their signs. A document explaining *why* a number means what
it means holds a second, uncheckable copy of that number's sign in its
sentences. Section 8g's rule was to read the right field; this one is narrower
and has no mechanical fix: when a value marker's sign or boolean flips, re-read
every sentence touching it, because the pipeline reports the stage as up to date
either way.

## 8i. The regression in the re-baseline is new physics, and it is attributable kernel by kernel (2026-10-31)

The pass that produced the second null also moved the baseline, and SYPD fell by
about nine percent against the previous stack. Three things had to be ruled out
before that could be read as a real slowdown, and all three are cheap:

  * **The timestep trap.** SYPD fell *and* per-step walltime rose. The
    `--config_file` failure moves both the same direction, so it is excluded by
    the sign alone --- this is the test from the benchmark-window section of
    `AGENTS.md` doing its job. Both arms and both stacks timed the same number of
    steps at the same `dt`, which is the confirmation.
  * **The arm asymmetry.** Both arms were identical in this pass, so it is a
    null test, and the regression is between *stacks* rather than between arms.
  * **A global slowdown.** The copyto mean per launch rose, which would be the
    signature of one. It is arithmetic rather than a hypothesis: the added
    launches alone, at their own mean, account for the whole rise in the mean, so
    no pre-existing launch got slower.

What is left is device kernel time, which rose by about a tenth and matches both
the SYPD fall and the per-step rise. The largest single contributor is
`copyto_by_slices`, carrying about four fifths of it in added launches rather
than slower ones; the new microphysics cache broadcasts carry most of the rest,
and the fold that landed upstream subtracts from it. ClimaCore's range held only
Buildkite-config commits, so it is cleared explicitly, and the cause is the three
ClimaAtmos physics changes that merged in the window: mass- and
energy-consistent updraft sedimentation, implicit cloud-liquid condensation, and
the KK2000 scheme.

So this is a correctness change being paid for, not a performance bug. The
figures are in `results/summary.json` and `results/top-kernels.csv` at this
commit and at the previous stack's, which is the only place they survive --- the
per-kernel comparison was made off the shared `results/nsys/*.sqlite`, and those
hold whichever experiment profiled last. If the split matters later it has to be
re-derived from the two tags, not recovered from the workspace.

One query bug is worth carrying forward, because it is what the useful finding
came out of. Taking `MAX(registersPerThread)` beside `MAX(blockSize)` over a
shared kernel short name invents a launch that cannot exist: on an A100 the two
maxima came from different launch variants and reported a register count at a
block size whose product exceeds the register file. Group by
`(shortName, registersPerThread, blockSize)` instead. Doing that is what exposed
two real populations per source line, and the expensive one was the new default
snow fall speed.

## 8j. Occupancy headroom and device share are two gates, and the record had them confounded (2026-10-31)

[The fold decision rule](archive/fold-decision-rule.md) stated an honest limit: across
the four sites it had measured, every site that paid had low occupancy *and* a
large share of the device, and every flat site had high occupancy *and* a small
one. Two predictors moving together, so the record could not say which one was
doing the work, and the document said as much rather than letting the occupancy
reading take credit for both.

[The sedimentation velocity fold](archive/sedimentation-velocity-fold.md)
separates them. Its kernels have the occupancy headroom of a flat site and a
smaller share of the device than any site on the record, and the fold crossed an
occupancy step on both and took a sixth off their time --- an order of magnitude
more than the one earlier site that crossed a step and stayed flat.

So the rule is two rules. Occupancy headroom predicts the change *in the
kernel*, and there is more than enough of it at the high-occupancy end to get a
large one. Device share predicts whether the change reaches anything at all. The
earlier flat results were flat because their kernels were small, not because
their occupancy was already adequate.

The practical consequence is an ordering, and it is the opposite of the one that
produced this experiment: screen on device share first, because it is free to
read off a profile and it rejects the most candidates, and run the const-global
probe only on what survives. This fold was worth doing as a control and is not
worth a tagged pass as a speedup --- its saving is a fifth of a point of device
time, well under the floor between two identical arms, which is what section 8h
is about.

### The wall clock priced it anyway, and agreed

Naming a CPU stage does not bound the work to the CPU: `calkit run summarize`
re-ran the stale GPU stages it depends on, so the AMIP pair this experiment had
decided not to spend was spent, and it is a test of the prediction rather than a
measurement anyone chose to take. (That trap is now in `AGENTS.md`; the way to
avoid it is `calkit dvc repro --single-item`, and the way to see it coming is the
`modified inputs` list in `calkit status`.)

The pair clears the floor between identical arms by a twentieth of the spread
between the nulls that set the floor, so `wall_clock_resolved` is false. The
stronger half of that does not depend on the pair at all: the device saving is a
fifth of a point of device time, so even a perfect conversion to wall clock
could not have cleared a floor whose own two draws disagree by more than a
point. The experiment was unresolvable end to end before it ran, which is what
made it worth running only as a control --- and it is why the per-kernel
controls, not the SYPD, are the record.

The general form, and it is the reason to write the prediction down first: a
treatment below the floor cannot be measured end to end, but it can still be
measured, against untreated kernels in the same launch block on the same stack.
Choosing the comparison is what decides whether a small effect is a result or a
rounding error.

## 8k. A one-sided sum of per-step differences is not a measurement of asymmetry (2026-10-31)

`compare-step-breakdowns.py` reported a field named `compile_penalty`: the sum,
over ordinary steps, of how much slower the mod arm was wherever it was slower.
`summarize.py` printed it as "the mod arm pays N s more compilation", and
`docs/wall-clock-conversion.md` explained that it must be first-call
compilation "rather than noise, which would be symmetric".

The statistic discards the steps where the mod arm was faster, so noise does not
cancel in it. It is positive for two identical arms by construction, and the
project had already measured how positive: the null test's own snapshot, in a
file the document loads on the line above the sentence, reports a **larger**
total over most of the run's ordinary steps than the real treatment reports over
a small fraction of them.

So the total seconds is the half of the figure that carries no information. What
separates compilation from noise is the **count** of slower steps and how early
the spikes stop -- a treatment that is genuinely faster is slower on very few
steps, all of them early, while two identical arms are slower on most steps and
keep spiking to the end of the run. The conclusion in the document was right and
its stated reason was wrong, which is the more dangerous combination, because
the number it quoted was the one that did not support it.

Two general points. A statistic that takes only one side of a signed difference
needs its null before any sentence is built on it, and `abs()` has the same
defect -- section 8f has the case where taking the magnitude of a signed
residual read a sign error as a resolved measurement. And a field name is an
assertion: `compile_penalty` named a hypothesis about the cause, and every
reader downstream, including the print in `summarize.py` and the prose in the
write-up, inherited it as though it had been measured.

### It is also why the sedimentation fold's compile cost is unknown

Folding parameters into the type creates more specializations, so it ought to
cost compile time, and that is worth knowing because compile is the large
majority of a profiling job's wall clock (section 2b). The AMIP logs do report
compile time directly, per setup phase, which is the right instrument -- but in
that pair the baseline arm additionally precompiled dependencies that the mod
arm found cached, and the phases that compiled faster in the mod arm include a
ClimaLand phase whose code is byte-identical between the arms. A treatment in
ClimaAtmos microphysics cannot speed that up, so the difference is machine
state. The fold's compile cost is not resolvable from the runs taken, and the
one-sided field is not a substitute for it; measuring it needs both arms run
back to back with the same package cache, which is what `compile-time-study`
does.

## 8l. Summed kernel time is not elapsed GPU time once kernels overlap (2026-10-31)

Every device-time figure in this project comes from `SUM(end-start)` over
`CUPTI_ACTIVITY_KIND_KERNEL`. That is elapsed GPU time only while one kernel
runs at a time, which was true of every measurement taken here until a
treatment launched concurrent kernels. It then counts a moment once per
resident kernel.

The longwave g-point split launches its groups on separate streams. Summed, its
longwave time rose by most of its own size; merged into a union of intervals, it
**fell**. The two metrics disagreed in sign, not in magnitude, and the summed
one is the one the project's own tooling reports. The arithmetic closes against
three independent checks once the union is used: the baseline arm's summed and
merged totals agree exactly, because it launches nothing concurrently; the
untouched shortwave control reads the same either way; and the merged device
total matches the unprofiled AMIP pair's change in walltime per step through the
usual conversion, which the summed total does not.

Note for anyone repeating that validation: the second of those three checks is
no longer available. The shortwave solve was split too on 2026-11-05, so it is
a treated band rather than a control, and `export-gpoint-groups.py` now resolves
each band against the untreated kernels alone. The check was sound when it was
made and the conclusion about merged intervals stands on the other two.

So any treatment that changes kernel *concurrency* has to be measured on merged
intervals, and the two figures are worth reporting side by side -- the gap
between them is the overlap, which is a quantity of interest in its own right.
`scripts/export-gpoint-groups.py` keeps both and records
`change_pct_if_summed` so the trap is visible in the snapshot.

The general shape is familiar from section 8g and section 8k: an aggregate that
was correct under an assumption nobody restated, used on the first treatment
that broke the assumption. Summed kernel time assumes serial execution; a
name-paired subtotal assumes the kernel inventory is unchanged; a one-sided
difference assumes the arms are not identical.

## 8m. Grid boundaries are not a scheduling barrier, and the bound was unreachable (2026-10-31, corrected 2026-11-02)

Section 4l established that radiation is one resident wave and that the fix is
to split the g-point loop. The split was built twice, by deliberately opposite
means, and **both returned the same saving** -- which is the finding, and which
refutes the explanation this section first gave.

The first build ran one kernel per g-point group, each on its own stream. Its
measured overlap factor was far below the group count, and that was read as the
groups failing to co-reside: the solve carries the maximum register count, and
registers alone decide how many of its threads an SM can hold -- one block per
SM, eight resident warps, a number that does not move with block size, which is
why 4l's smaller-block experiment bought so little. One thread per column is
then slightly **under** one wave, so a single grid already claims almost every
SM, and sixteen such grids plainly cannot be resident at once.

All of that is true, and the conclusion drawn from it was still wrong. The
second build put every group in ONE grid, which multiplied the block count by
the group count and took the launch from under one wave to many. Registers,
warps per SM and blocks per SM were unchanged, exactly as predicted. The
longwave saving did not move: the two arrangements agree to well inside the
noise of the untouched control.

The reason is that nothing was serializing in the first place. When blocks are
independent and occupancy pins one block per SM, N concurrent grids of M blocks
and one grid of N*M blocks present the scheduler with the same N*M independent
blocks, and it backfills an SM across a stream boundary exactly as it does
inside a grid. A low overlap factor measures how many *grids* have blocks
resident at once, which near one wave per grid can only ever be about two. It
is not a measure of utilization, and reading it as one invented a serialization
that the hardware was not doing.

So the saving both builds found is real, resolved against its control, and
reproduced by independent means -- and it is a small fraction of what section
4l's parked bound priced. The bound is the thing to distrust, not either build:
it was measured on a knowingly incorrect kernel in which the threads of a
column raced, so it never performed the serialized sweep that any correct split
must still perform per g-point. A bound measured on a kernel that skips the
work is not a bound on doing the work.

Two rules. First, an occupancy or wave argument predicts how work is *placed*,
never how long it takes; when the placement changes exactly as predicted and
the time does not, the limiter was never placement. Second, a performance bound
taken from a deliberately incorrect kernel bounds nothing until someone
establishes that the incorrectness did not remove work -- and racing threads of
a column remove precisely the dependent sweep that dominates this kernel.

The in-kernel build is the one kept, on simplicity rather than speed: no
streams, no events, one scratch allocation instead of one per group, and its
summed kernel time equals its elapsed time again, which removes the trap
section 8l is about.

## 8n. The radiation solvers' memory traffic is real waste and not the limiter (2026-11-06)

Figures live in `docs/experiments/radiation-memory.md`, injected from
`results/experiments/radiation-memory/stats.json`. Four things are worth
carrying here, because three of them are about instruments rather than about
radiation.

**A warp-averaged sectors-per-request will refute a true hypothesis.** It is the
first coalescing statistic anyone computes, `--set full` does not even collect
it, and computing it from sectors and requests understates the waste by half:
the hundreds of perfectly coalesced instructions in a large kernel dominate the
request count and pull the mean toward the ideal no matter how bad the minority
is. The figure that resolves it is the per-instruction one on ncu's `--page
source` --- actual sectors against the sectors that instruction's own bytes
would need --- which is what ncu's own `UncoalescedGlobalAccess` rule uses. The
diluted field is now named `ld_waste_x_warp_average_diluted` so it cannot be
quoted by accident.

**Stall sampling cannot price a load.** A long-scoreboard stall is charged to
the instruction that *consumes* the loaded register, not to the load, so
attributing samples to the offending loads puts nearly all of them on
instructions with no memory access at all and approximately none on the loads.
That reads as though the bad accesses were free. Sector counts are the evidence
for wasted work; stall shares are the evidence for what the warps are waiting
on; neither becomes a time attribution for one instruction.

**Which ncu rules a treatment retires says what it bought.** The g-point split
left every memory figure in both solvers identical to within a tenth of a point
and still ran measurably faster. It retired exactly `LaunchConfiguration` and
`WorkloadImbalance` and left `UncoalescedGlobalAccess`,
`MemoryCacheAccessPattern` and `TheoreticalOccupancy` at their baseline
magnitudes --- so the saving was machine fill, not locality, and the written-down
prediction that it would show up as better cache behavior is refuted. The useful
consequence is that the sector waste is unspent: it is still entirely present in
the arm that is already faster, so it is additive to the split rather than
overlapping it.

**Nothing in these kernels is saturated, which bounds what coalescing is worth.**
DRAM is at a tenth of peak and the compute pipes at a fifth. Removing excess
sectors therefore frees no bottlenecked resource and returns less time than the
sector count falls; the binding constraint is the one that was free to find,
255 registers holding the solvers to one block per multiprocessor and eight
resident warps. Coalescing is a second-order lever here, not an alternative to
occupancy.

One concrete bug came out of it: `cld_mask_lw`, `cld_mask_sw` and `aero_mask`
are allocated `(nlay, ncol)` in ClimaAtmos's `RRTMGPInterface.jl` and read
through `view(mask, :, gcol)`, so consecutive lanes sit `nlay` bytes apart and a
warp takes 32 sectors where one would do. RRTMGP's `_coalesced_2d` pass never
saw them because the allocation lives in the other repository --- which is the
general shape to watch for, since reading only the library that *uses* a buffer
cannot find a layout chosen by its caller.

## 8o. ClimaCore computes a kernel's grid from its register count, which I read backwards (2026-11-07)

`docs/experiments/occupancy-launch-model.md` and
`results/experiments/occupancy-launch-model/stats.json`.

**The reading that was wrong.** The four heaviest ClimaAtmos kernels each launch
exactly `ncol` threads, and I took that for a column decomposition: one thread
per column, work therefore the binding constraint, and the register file's
capacity at their register count merely a coincidence that left nothing to gain.
Both halves of that are false. The kernels are point loops with tens of times
more slices than threads, and the agreement between work and register capacity
is not a coincidence but a construction --- ClimaCore's launcher schedules
`max_waves = 1`, so it computes the grid *from* the register count and the two
cannot disagree. `ncol` appears because 108 multiprocessors times 512 threads is
55,296, which is also h_elem 16 times Nq 6 squared. Two unrelated quantities
with the same value, and I built a direction on it, twice.

**The general shape.** A launch geometry read off a profile looks like a fact
about the problem and is often a fact about the compiler: `ptxas` picks a
register count with nothing telling it to economize, and every thread count,
block size and grid downstream of that is derived. So the question to ask of a
suspicious thread count is not "why was it decomposed this way" but "what did
the launcher compute it from". Before theorizing about a grid, read the launcher.

**Occupancy is a step function, and the band width is the trap.** Registers are
allocated to warps in units of 256 and to schedulers in whole warps, so on an
A100 the reachable occupancy levels are few and unevenly spaced, and the band
these kernels sit in is the widest below the cap. The heaviest of them can shed most of a quarter of its registers and not
move; the document carries the count. A change that cuts a dozen registers from one of these kernels will
read as a null result rather than as a near miss, which is a reading error worth
anticipating before a profiling run is spent on one.

**A model is worth transcribing when it makes a falsifiable prediction.** The
launcher's arithmetic is about sixty lines of Julia and reproducing it in Python
costs an afternoon, which is worth it only because it then predicts, from a
register count alone, the resident thread count of every launch in a profile
where the prediction is well posed --- without exception, including the handful
whose block shape it gets wrong because they hand a slice to a sub-block rather
than a thread. It also reproduces every warps-per-multiprocessor figure that a
different script recorded in `results/sedimentation-fold.json` five weeks
earlier, which is the check that matters, being one nobody arranged.

**Pricing the lever needed a measured exponent, and the only available one is a
bound.** Occupancy is not time: more resident warps hide latency but execute the
same instructions. The sedimentation fold is the one treatment here that crossed
an occupancy step with a control population to resolve it against, and its two
kernels agree closely on an exponent near a third --- doubling occupancy buys
about a fifth of the runtime. That exponent is an upper bound in magnitude and
cannot be made better from this data, because the fold also removed work and
nothing separates the two effects. The consequence is a decision: the first
occupancy step is worth slightly less than the measured floor between two runs
of identical code, so it is not something to measure end to end, and the first
target worth a full pair is two steps further down.

**The regression and the lever are independent, which the corrected shape fields
revealed.** `scripts/export-regression-attribution.py` reproduced the §8i bug it
was written after: `MAX(registersPerThread)` beside `MAX(blockSize)` over a
shared short name, which reported the pre-fusion microphysics cache at a block
holding more than twice the register file. Grouping by launch variant and taking
one variant's register count and block size together leaves every sum in that
file identical, function by function, and corrects the shape fields of several
dozen.
What it then shows is that the 2026-11-03 fusion *raised* this kernel's
occupancy while making it much slower. So the register lever is not a recovery
of the regression; it is an independent gain, and conversely the regression
cannot be explained by the thing this document prices.

## 8p. The one register saving ClimaAtmos offers on the hot kernel costs registers instead (2026-11-07)

`docs/experiments/occupancy-launch-model.md`, last section, and
`results/quadrature-registers-baseline.toml` and
`results/quadrature-registers-mod.toml` carry the figures.

**Build a probe before building a treatment, when the band is wide.** Section
8o priced an occupancy step on a kernel sitting in the widest register band
below the hardware cap, which means a treatment can be most of the way there
and read as a null. `scripts/measure-quadrature-registers.jl` compiles the real
broadcast and reads the register count out of ClimaCore's own `RECORD_KERNELS`
launch record, so a candidate costs minutes of one GPU instead of a profiling
pair. Three directions were priced this way and two of them died before a line
of treatment was written.

**A kernel's arguments are not a register cost.** Packing the seven precomputed
scratch fields the broadcast reads into one struct field, so the kernel took one
base pointer where it had taken seven, moved neither the register count nor the
spill by a single byte. Kernel parameters live in constant parameter space, not
in registers, so counting pointers as live state is a category error --- and it
was the estimate that made a two-part treatment look like it would cross two
steps.

**Hand-rematerializing to relieve register pressure competes with the allocator
rather than helping it.** The biggest piece of live state ClimaAtmos owns in
this kernel is the eight-node conditional-moment table, held across the whole
integration and consumed one node at a time, which reads like an obvious
saving. Rebuilding each interval's nodes on demand made the kernel *worse* on
both axes, registers and spill, because the generation's own working set then
coexists with the evaluator's and the peak is what `ptxas` allocates for.
Rematerialization is something a register allocator already does, with the
whole live-range graph in front of it; source-level rematerialization only hides
the choice from it.

**A second kernel compiled in the same run is the control that makes a probe
differential.** The probe does not reproduce the profiled register count
exactly --- a standalone reconstruction cannot match every type the coupled
model builds --- so its absolute number is not the measurement. The
non-quadrature sibling, which shares the launcher, the layout and the parameter
construction and is untouched by the treatment, came out identical in both arms,
which is what licenses reading the difference on the target as the treatment's
own effect. Without it, the treatment's effect and the reconstruction's error
are the same kind of number and nothing separates them.

**Read the config's defaults before concluding which arm of a branch runs.**
`use_sgs_quadrature` is absent from every config file in this project and
defaults to `true`, so the quadrature path is the live one; the register census
was nearly abandoned on the opposite reading. ClimaCore's kernel names carry
the source line, so the profile itself settles which branch a kernel came from
--- `L1297` and `L1246` are the two quadrature calls and `L1268` is the
`foreach_column` precompute, and a `LIKE '%microphysics%'` query over the
sqlite prints all three with their register counts.

**What remains of this kernel's *registers* is a physics choice, not an
implementation one.** The registers that are left are inside CloudMicrophysics'
bulk tendency, behind a `@noinline` barrier that is already in place and
already holding, and neither arm devs that package --- reaching it rewrites the
AMIP manifest and invalidates every profiling stage. The kernel's cost is that
it evaluates the 1M microphysics at up to sixteen points per cell, so the
register lever that is left is the node count.

**This section first said that without the word "registers", and that was
wrong** --- see 8q, which found an implementation lever in the same twenty
lines of the same function, on the kernel's arithmetic rather than its live
state.

## 8q. A kernel at the edge of its occupancy band turns any change into an occupancy change (2026-11-08)

`docs/experiments/quadrature-saturation.md`,
`results/experiments/quadrature-saturation/stats.json` and
`results/quadrature-profiles.json`; the frame census is in
`docs/experiments/occupancy-launch-model.md`. The user's instruction was to try
very hard to speed the hot kernel up without decreasing accuracy, which rules
out the node count and leaves only changes that cannot move the answer.

**Measure the frames before proposing another register treatment.** Each frame
compiles on its own with no edit to the package under test, because
`sum_over_conditional_nodes` takes the node function as an argument and a stub
can be passed in its place. Doing that put CloudMicrophysics' bulk tendency
alone in the same A100 occupancy band the whole kernel already occupies, which
is a stronger closure than "the registers are in a package neither arm devs":
it says a ClimaAtmos-side treatment removing every register ClimaAtmos owns
would not move the resident warps at all. Two passes of register work on this
kernel could have been skipped for the price of three compiles.

**The rule this section first used to read the census was wrong, and the census
had already refuted it.** The claim was that an `@noinline` barrier makes a
kernel cost the largest frame on its call graph rather than the sum, so the
largest frame is the floor of every barrier arrangement. But the whole kernel
compiles well above every individual frame, which a maximum cannot do: a value
the caller holds live *across* the call cannot occupy a register the callee is
using, so the kernel pays the caller's live-across-call state on top of the
callee's frame. The eight-node rule is exactly such a value.

The occupancy conclusion survives --- the callee's frame and the profiled count
sit in the same band, so no ClimaAtmos-side treatment can move the resident
warps --- but the closure is narrower than it was written as. Real registers are
reachable, they are simply worth no occupancy on their own. What they are worth
is *headroom*, and headroom is what the next subsection shows this kernel has
none of, so it is the thing an edit that costs registers needs and cannot find.
`docs/experiments/occupancy-launch-model.md` carries the counts and asserts both
halves: that the frames add, and that recovering them crosses no band.

The general lesson is about the shape of the mistake rather than the register
model. A rule was adopted because it made a measurement decisive, and the same
measurement contradicted it in a field that was already being printed. When a
census closes a direction, check the closure against every number the census
produced, not only the one the closure is about.

**Having a sharp instrument narrowed the question rather than widening it.**
Every pass over this kernel asked how much live state it holds, because that is
what the probe measured. The answer to a different question --- how much of
this does it compute twice --- was in the same function the whole time: the
conditional node carried a total water that no production path read, a leftover
from before the temperature-point split made `_point_value` build the
evaluator's state per point, and the node function then recomputed the
saturation specific humidity `_point_value` had just evaluated at the same
temperature, density and parameters. When a lever is measured and found empty,
re-read the code for a different kind of waste before concluding the subsystem
is done.

### The finding that matters: zero register headroom

**This kernel compiles to exactly the top of its occupancy band, so its
headroom is zero registers and every change to it is an occupancy change.**
Removing arithmetic from it netted two registers the *wrong* way --- a value
handed across the `@noinline` barrier has to live across the call --- and
because ClimaCore derives the grid from the register count, two registers moved
the block from 512 threads to 384 and the kernel from 16 resident warps to 12.
It then ran slower while doing strictly less work. Nothing about the change was
wrong; the kernel simply had no room for it.

So on a stack where the grid is computed from the register count, a register is
not a resource to economize but a step function, and the first question about
any edit to a band-edge kernel is what it does to the register count --- before
anything about its arithmetic. The step table in
`docs/experiments/occupancy-launch-model.md` already said 97--128 was the
widest band below the cap and that these kernels sit at 114, 116 and 128. What
it did not say, and what should have been read off it immediately, is that 128
**is** the edge.

**A screening probe is worthless at a band edge if its register error exceeds
the headroom.** The compile-only probe reads 130 registers where the profile
reads 128. That was written down as a reason to trust it for differences
between arms rather than for an absolute count, which sounded like a modest
caveat and was not: the absolute count is what selects the band, the headroom
was zero, and the error was two. The probe compiled the same register count in
every variant, so it reported the arithmetic cleanly and could not see the
occupancy move at all --- and those are the same fact about it, not two. Check a
screening instrument's error against the margin the decision turns on, not
against the size of the effect.

**The register move came from the half meant to lower the count, which three
variants separate cleanly.** Deleting a field removes eight registers from a
table live across the whole integration and is what took the kernel 128 -> 130;
handing the saturation across the barrier --- which adds a value that lives
across a call, and was the obvious suspect --- applied on its own leaves the
count at 128 and the kernel at 16 warps. So the non-regressive variant is the
one that looked riskier, and the risky-looking one is the only one that pays.
Measure each half at its own commit and profile each: the probe cannot tell
these apart at all, since it compiles 130 for every one of them.

**The same removal moved a sibling kernel the other way, and that is where the
saving came from.** `update_implicit_1m_tendency` reaches the same node function
with `BMT.Instantaneous`, which has no substep loop and no 4x4 linearized
operator, so its frame is much smaller and the removal took it 114 -> 81
registers, up a band to 20 warps, and about 35% faster. Net over the device the
treatment gains, by roughly a point of SYPD --- entirely on the kernel that was
not the target, while the target regressed. And the sibling's band jump needs
the dead field: the register-neutral half alone moves it 3.5% and leaves it at
114 registers, so the only variant that collects the large saving is the one
that also pays the regression. A treatment aimed at one kernel
through shared code is a treatment of every kernel that shares it, so enumerate
them before reading a profile: the implicit sibling was briefly in the control
set, where it reported a 31% "control" change.

**Pair the arms within one arm when the arms differ by something else.** The mod
arm carries the sedimentation fold, which edits the same file the treated
broadcast lives in, so a cross-arm comparison both carries a standing
difference and silently fails to pair the kernels --- a kernel's name embeds the
source line of the statement that built it, and inserted lines move it. The
honest comparison is this arm before against this arm after, which needed the
pre-treatment figures to still exist: they survived only because
`results/launch-inventory.json` had snapshotted them before the profile was
overwritten. Variants of one treatment now accumulate in
`results/quadrature-profiles.json`, one entry per revision.

**Price each half at its own commit.** The dead field is worth about 8% of the
kernel's arithmetic and the duplicated call about 4.5%, measured at one commit
each. Counting removed operations predicts the opposite order --- the duplicate
is removed at up to sixteen points per cell and the field at eight --- because
the field was also eight registers of a table live across the whole
integration. Two commits and two five-minute probe runs give the split outright;
apportioning a total does not.

**The relative saving from a uniform-cloudiness probe is an upper bound.** The
probe's state is varied but almost every cell carries condensate, so it prices
the full-work path and runs about twice the profile's per-launch time. Cells
that take an early-out never pay the work the treatment removes, so the model's
figure is the profiled kernel time and the probe's percentage is a ceiling on
it, not an estimate of it.

### 8r. A register band is a wall, not a detour: block size cannot get around it (2026-11-09)

Section 8q recorded that the heaviest microphysics kernel sits exactly on the
top edge of its occupancy band, so any edit to it is an occupancy change first.
The obvious next thought --- the one this section exists to foreclose --- is that
the edge is an artifact of ClimaCore choosing one big block, and that a kernel
pushed over the edge could win its threads back as several smaller blocks whose
threads sum to more. The step table invites it, because the table lists a
different block size for every band, which reads as though the block size were
the lever.

It is not. An A100 hands its register file out per *scheduler*, in fixed
granules, and rounds a warp's allocation up to a whole granule before asking
whether a scheduler can hold it. The ceiling therefore belongs to the register
count alone, and the block size only decides whether the kernel reaches that
ceiling. `docs/experiments/occupancy-launch-model.md` now sweeps every legal
block size at every register count the device allows and asserts that none of
them ever beats the block ClimaCore derives --- `no_block_size_beats_the_band`
and `climacore_is_optimal_everywhere`, both checked in the stage rather than
argued here.

Two things follow that are worth having in hand before the next attempt.
ClimaCore's derived launch is optimal at every register count, so there is no
launch-side tuning left on these kernels at all; and the only register counts
worth asking `ptxas` for are the granule boundaries, since a cap set between two
of them spends registers and buys no warps. The document lists them.

The reason to write this down rather than just know it: the two failed register
caps on the radiation solvers and the two failed register treatments on the
quadrature kernel all sit in this file, and the shape they share is a plausible
occupancy idea that was never checked against the device's allocation rules
before it cost a measurement. This check costs nothing and runs every pass.

### 8s. `Meta.parseall` is not the parse Julia performs (2026-11-09)

`scripts/measure-radiation-phase-registers.jl` was written in an earlier pass,
parse-checked with `Meta.parseall`, and never run. It died on the GPU after
**42 minutes** --- 18 minutes building the CoupledSimulation, the rest in the
first step's JIT --- on `UndefVarError: @printf not defined in Base`. `@printf`
lives in `Printf`; `Base.@printf` has never existed. The name was wrong before
the job was ever submitted.

`Meta.parseall` accepts it because parsing does not resolve macro names, and
macro expansion happens when the enclosing definition is evaluated, which on
this script is after the model is built. So the one check that was run could
not have caught the one class of error present, and the failure arrived at the
most expensive possible moment.

`scripts/check-macro-references.jl` closes it: it scans for `Module.@macro`,
imports the modules the script itself imports (including the aliased
`import A.B as C` form these scripts use for submodules), and asserts each
macro exists in its module. It takes a second and needs no GPU. It separates a
**proven** failure --- the module resolves and the macro is absent --- from an
**unchecked** reference whose module is bound in an included file and is not
visible to a static scan; conflating those would make it unusable as a gate,
since six legitimate references across two scripts are unchecked. A negative
test confirms it reports `Base.@printf`.

**Then the fixed script died a second time, 38 minutes in, on a ParseError ---
and `Meta.parseall` still said the file was fine.** `julia file.jl` parses and
evaluates **one top-level expression at a time**, so a syntax error late in a
file surfaces only after everything before it has run; and `parseall`, which
parses the whole file as a single block, *accepts input that the incremental
parse rejects*. The construct was
`() -> CUDA.@cuda launch = false always_inline = true f(x)` passed as a call
argument, where `launch = false` reads as a keyword of the **enclosing** call.
Parenthesizing the macro call fixes it. Both failures were reproduced locally
afterwards, in a second, with no GPU.

So the check is the incremental parse, not `parseall`:

    pos = 1
    while pos <= lastindex(src)
        (ex, pos) = Meta.parse(src, pos; greedy = true, raise = true)
        ...
    end

`scripts/check-julia-script.jl` does both --- the incremental parse and the
macro resolution --- and is negative-tested against each real failure. Run it,
under the same project, before submitting any measurement script:

    julia --project=ClimaCoupler.jl-mod/experiments/AMIP \
        scripts/check-julia-script.jl scripts/<script>.jl

The lesson is not about either bug. Twice in one morning a local check passed
and the job died anyway, because the check tested a property adjacent to the
one that mattered. Before spending a reservation, ask what the local check can
actually see --- and prefer a check that does the same thing the real run does
over one that merely sounds equivalent. `parseall` sounds equivalent to parsing
the file. It is not.

### 8t. nsys does not measure spill, and the radiation cap is now priced (2026-11-09)

Two results from one compile-only job (`results/radiation-phase-registers.toml`).

**`localMemoryPerThread` from nsys is 0 for every kernel in the profile** --- a
single distinct value across the whole table --- so it is not populated and a
zero there never meant a kernel does not spill. This document asserted "they
spill nothing" about the microphysics targets on exactly that evidence, and used
it to argue `ptxas` was unconstrained. The conclusion survives on other grounds
(no cap is set and the counts sit far below the 255 ceiling); the evidence did
not, and the claim is withdrawn in
`docs/experiments/occupancy-launch-model.md`. `nsys_reports_spill` is now a
recorded field so a future nsys that populates it is noticed.

What replaces it is weaker than it looks. `CUDA.memory(k).local` at the compile
IS populated, but it covers the `@noinline` call frame and local arrays as well
as spilled registers --- the low-register cache variants in the ncu table carry
1024 B of stack with zero spill requests --- so it **bounds** spill rather than
measuring it. `ncu` separates them and `results/kernel-resources.csv` has the
fields, but those stages are frozen at a revision where the kernel compiled to
255 registers, so the table describes different code. Spill on the current
microphysics kernels is therefore unmeasured, and saying so is the honest state.

**The radiation register cap is priced for the first time.** Section 4k rejected
2 blocks/SM at 128 registers (+3.93%) and 128-thread blocks at 168 (+2.91%),
attributing both to spill without ever measuring it. Compiled:

| | registers | local B/thread | warps/SM |
|---|---|---|---|
| longwave grouped (what the mod arm runs) | 255 | 248 | 8 |
| shortwave grouped | 255 | 288 | 8 |
| longwave forced to 2 blocks/SM | 128 | **576** | 16 |
| shortwave forced to 2 blocks/SM | 128 | **600** | 16 |

So the budget roughly 2.3x the local memory --- +328 B per thread longwave,
+312 B shortwave --- on kernels whose stall is already 57-60% long-scoreboard
with nothing to hide it behind. That is the quantity the two rejections were
blamed on, and it is now a number.

**`maxregs` and launch bounds are identical here, which contradicts 8-prior
guidance.** `launch-bounds-vs-maxregs` recorded that launch bounds are preferred
because they give the allocator an occupancy goal it can also reach by
rematerializing, where a hard cap must spill. On these kernels
`maxregs = 128` and `maxthreads = 256, blocks_per_sm = 2` produce **the same
register count and the same local memory, byte for byte, in both solvers**. The
distinction is real in general and absent here, so prefer whichever is
convenient on this family and do not expect launch bounds to rescue a budget a
cap cannot meet.

**The phase-split question remains unanswered.** All seven phase compiles failed
with `InvalidIRError`. The per-case `try` is what let the controls above survive
the run and is worth keeping on any probe that compiles many variants. The run
also truncated each error to 180 characters, which discarded the `Reason` line
that says what could not be compiled --- print the whole error.

**The cause, read off the full error on 2026-11-15, was not what this section
first said.** It was attributed above to the stubs calling the per-column bodies
outside `@inbounds` while every real kernel calls them inside one. Every stub
already had its `@inbounds`. The file imports CUDA rather than using it, so the
bare `threadIdx()` each stub computed its column from was an undefined name:
seven stubs, seven unqualified intrinsics, seven failures, and the controls were
unaffected because they call RRTMGP's own kernels, where CUDA is in scope.

That shape is worth recognizing, because the error reads from the wrong end. An
`InvalidIRError`'s first `Reason` lines were `gpu_gc_pool_alloc` and a dynamic
call to the phase body --- both consequences of a name that did not resolve ---
and the line that names the cause, `unsupported use of an undefined name (use of
'threadIdx')`, sits below them. So read the whole error and look for an undefined
name before believing a diagnosis drawn from the first Reason. Note also what
did not catch it: `scripts/check-julia-script.jl` resolves qualified *macro*
references, and an unqualified *function* is a different class it does not see.

## 8u. Warp divergence is a property of the launch, not of the field (2026-11-14)

The figures are in `docs/experiments/cloud-mask-census.md` and
`docs/experiments/sgs-thread-order.md`; what follows is what transfers.

**S4b's rule needs one more step.** "Convert a fraction of points into a
per-warp probability before believing it" is right and incomplete, because the
per-warp probability is not a property of the criterion. Which cells share a
warp is set by the order the launch hands consecutive thread ranks, and
ClimaCore's pointwise loops hand them the parent layout's order, vertical
fastest --- so a warp is a run of levels in one column. The SGS closure's
clear-air criterion holds at a quarter of its cells and almost never at all 32
lanes of such a warp, because precipitation threads down a column; presented
horizontally, so that a warp is spectral elements at one height, the same
criterion fills whole warps at about one in ten. Nothing about the criterion
changed. So the question to ask of a per-point early-out is not only how often
it fires but whether the launch groups the cells it fires at --- and that is a
free variable, not a property of the physics.

Expressing it cost nothing structural. ClimaCore's `DataMask` already supplies
a loop's index set rather than filtering it, which is how `IJHMask` hands a
masked loop a compacted list, so an order is a `DataMask` that marks every
point active and permutes, and no signature changes anywhere.

**"Coalescing is irrelevant here" is a statement about one kernel.** S2a
measured the heavy SGS kernel at a few percent of DRAM peak and concluded that
layout does not matter to it, which is what makes a strided thread order
affordable. Its `Instantaneous` sibling runs the same point body at a fraction
of the cost per call, so the same bytes are charged against far less arithmetic
to hide them behind --- and the identical reorder makes it consistently slower.
The order is a per-call-site choice. A blanket default over both paths gives
back most of the gain, which is the shape of mistake to expect whenever a
launch-level knob is set once for a family of call sites.

**A documented default is not a measured one.** This experiment was designed
around the closure's clear-air guard being dead code, on the strength of a
docstring in the same package giving the displacement-truncation parameter's
default as infinite, which would make the guard's own condition unsatisfiable.
The model resolves it to a finite value set in `create_parameters.jl`, so the
guard fires at a quarter of the cells and the treatment is a launch change with
no accuracy case to make, rather than a repaired criterion with one. The census
counted the condition it was built to explain, which is the only reason the
premise was caught. Read the parameter out of the running model.

### The device drifts inside a run, and a block-per-configuration design reads the drift as the effect

This cost two reservations and is the most transferable part.

Timing configuration A in a block of repeats, then B in its own block, and
comparing the blocks' medians attributes everything that changed between the
blocks to the configuration. Here the explicit SGS call fell monotonically
across four such blocks, by more in total than the treatment is worth, with a
within-block spread several times the treatment. Two conclusions followed, both
wrong: the arm timed second looked faster whichever arm it was, and a factor
worth nothing --- whether the probe writes the precomputed field the model
writes or a fresh allocation --- appeared to be worth about a fifth of the
kernel, in opposite directions on the two paths. Opposite signs for one factor
on two arms of the same probe is the tell.

Interleave instead. One round visits every configuration, the visiting order
rotates by one each round, and the effect is the median of the per-round
differences, so a drift slow compared with a round falls on both arms of every
difference. Against a synthetic compounding drift steeper than any observed
here, the rotated paired difference recovers almost all of a known effect that
the block design loses entirely.

Then do not quote the within-block spread as an error bar, because the drift
sets it. The claim is about the differences, so test those: a two-sided sign
test over the rounds. That also survives what an all-rounds-agree criterion
does not --- one round landing while something else is on the device reverses a
single difference and says nothing about the effect, and an all-or-nothing test
reports a replicated result as unresolved.

And what that test establishes is a sign, not a size. Both of this experiment's
effects were put the same way by every one of its rounds, at a sign-test
probability of order a billion to one, and only one of them held its magnitude
across the run: the heavy call's gain was the same over the first third of the
rounds as over the last, while the light call's loss roughly doubled between
them. So a shorter pass over identical code had reported about half of it. The
interleaving removes the drift from the comparison, which is what makes the
sign trustworthy; it does not make the device stationary, so a magnitude read
off a drifting arm is worth what its own stability says and no more. Split the
rounds and report both halves of any figure a decision rests on.

### And S8s was in this file the whole time

Four measurement scripts in this pass were checked with `Meta.parseall` before
being submitted. S8s, written five days earlier, is about exactly that: the
incremental parse Julia actually performs rejects input `parseall` accepts, and
`scripts/check-julia-script.jl` exists to do both that and macro resolution in
a second with no GPU. The scripts happened to be clean. The habit this file
opens with --- grep `docs/learnings.md` for the quantity you are about to rely
on --- was applied to the warp and coalescing figures and not to the check being
used to decide a job was safe to submit. Grep it for the tool as well as for
the number.

## 8v. A register-bound kernel is bound by what it holds at once (2026-11-15)

`docs/experiments/radiation-phase-split.md` has the figures.

The two radiation 2-stream solvers were the clearest case in this project of a
kernel held by one resource: at the register cap, one block per multiprocessor,
a small fraction of the warps the device can hold, and nothing else on the card
near saturation. Two attempts to lower the budget had been measured and
rejected, both paying local memory for occupancy and both slower. The conclusion drawn then --- that these kernels sat
at their ceiling --- was a statement about the budget, and it was taken for a
statement about the computation.

### A cap and a split ask different questions

A cap tells `ptxas` to fit the same live state into fewer registers, and it has
one way to comply. Compiling each phase of the solve as its own kernel, with
the live solver's own argument types, asks instead how much state each phase
needs. Here that separated them cleanly: the phase carrying essentially all of
the time needed well under the budget and an order of magnitude less local
memory than the fused kernel carried, while the fused kernel forced to that
same budget carried more local memory than it had unforced and far more than
the phase needed at all.

So "the kernel is at its register ceiling" and "the computation needs that many
registers" are different claims and the second does not follow. The spill says
the live state exceeds the file; live state is a property of how much is fused
into one kernel, which is a choice rather than a fact about the physics.

### A phase boundary costs a launch, not a round trip, when the scratch is already there

The reason not to split was going to be traffic: the optics output would have to
be written to scratch and read back. That reason was already false, and the code
said so. The g-point grouping had widened every workspace the solve indexes by
column, so the optics and source arrays were device arrays of `ncol * ngroups`
columns and the fused kernel was already writing its optics there and reading
them back within one thread's body. The boundary carries nothing that was not
already going to memory; it adds one launch per round against solves of hundreds
of milliseconds.

The transferable form: before pricing a split's memory cost, check whether the
value crossing the boundary is in registers or already in an array. An earlier
treatment that widened scratch for its own reasons may have paid the split's
cost in advance --- and the write-up here asserted the cost in a verdict without
reading the workspace definition that refuted it.

### Check a predicted occupancy against the driver, not only against the model

ClimaCore's `max_active_blocks` is a port of NVIDIA's occupancy calculator and
is the right thing to reason with: dividing the register file by threads gets
several A100 steps wrong, which this project has now done twice. It is still a
model. The driver exposes `cuOccupancyMaxActiveBlocksPerMultiprocessor`,
reachable from CUDA.jl as `active_blocks(kernel.fun, threads)`, and it costs
nothing on a kernel already compiled for a register readout. Asking it about
every kernel a solve launches, at every block size considered, is how a
predicted step stops being a prediction.

It agreed everywhere here. The value of the check is not that it found a
discrepancy but that the experiment's central quantity no longer rests on a
port of a calculator.

### A per-kernel readout beside the timing named the next step, and it was right

The two bands first realized noticeably different fractions of what their
occupancy step bounded, and from the timings alone that is a puzzle. The
per-kernel registers and warps said why without anything further being built:
one band's post-optics half reached a second step and the other's did not,
because it was being launched at the solve's usual block size rather than one
its register count wanted. Changing a single constant took the lagging band's
solve from a sixth off to a quarter off and brought the two realized fractions
to within a few hundredths of each other.

That convergence is worth more than the extra percent. Two independently
rewritten solves landing on the same fraction of their own occupancy bound is
the evidence that occupancy was the mechanism; either band alone would have
been consistent with several explanations. Report registers, local memory and
warps for every kernel beside the times, and a prediction about the mechanism
becomes testable at no extra cost.

## 8w. A screen that declines almost nothing is not a screen (2026-11-17)

`docs/experiments/register-cap-filter.md` has the figures.

ClimaCore's automatic register cap applies its tests in order: a name-based
exemption, a residency filter that declines a kernel already holding enough
warps, a band-distance filter that declines a kernel whose next occupancy band
is too far below it, and then a spill budget, checked by compiling the kernel a
second time at the cap and comparing its local frame. The spill budget was
written as the safeguard and reads like one --- it is the only test that looks at
what capping a particular kernel actually cost, rather than at arithmetic.

Run the census with the residency filter disabled and it turns away two
candidates in over a hundred. The reason is scale, and it is obvious only
afterwards: the policy never asks for a cap more than a dozen registers below
what a kernel compiled to, and `ptxas` meets a cut that small almost entirely
without spilling. So the budget was never going to reject anything, and the
policy's whole selectivity belongs to the residency filter --- a threshold
argued from one kernel's single occupancy step.

The second-order point is the transferable one, and it inverts the comfortable
reading. A near-zero spill cost does not mean the cap was free: `ptxas` can also
meet a tighter budget by rematerializing values instead of spilling them, which
costs instructions and no local memory at all. The proxy the budget measures
therefore reads zero in precisely the case the policy most needs to detect, and
this project already had the counterexample on file --- a ClimaLand turbulent
fluxes kernel that regressed a fifth while spilling a few dozen bytes. A gate
whose rejection rate is near zero is not a conservative gate; it is either
unnecessary or blind, and the spill test is blind.

So before calling a gate a safeguard, measure what fraction of candidates it
rejects. If the answer is almost none, the gate is documentation and the real
control is whichever test does the rejecting --- which should then be held to the
standard of evidence the safeguard was being credited with.

### Take a census with the cheap gate open

The policy's filters divide into arithmetic on a register count and one
expensive test that needs a second compile. That asymmetry makes a census
re-readable: record each decision's inputs and the whole filter curve can be
replayed at other settings afterwards, without the cluster. But only for the
arithmetic --- a kernel the cheap gate rejected never paid for its compile, so a
census taken at the production setting can say which kernels a wider one would
*consider* and not which it would accept.

Taking the census with the cheap gate deliberately open fixes that for one extra
compile per candidate, against the hundreds the run performs anyway. Every
setting becomes answerable from the one job, including settings nobody thought
of when it ran, and the production setting is recovered by replay --- which also
checks the replay, since it has to reproduce a census taken at that setting in a
different process. Here it did, exactly.

The generalization: when a policy puts a cheap test in front of an expensive
measurement, census it with the cheap test open and impose it in analysis. The
cost is bounded by the number of candidates the cheap test was hiding, and what
you buy is every counterfactual at once.

## 8x. A published table is not the population (2026-11-17)

`docs/experiments/register-cap-after-cm852.md` has the figures.

The question was whether ClimaCore's automatic register cap still finds anything
once CloudMicrophysics #852 lands, and #852's pull request publishes a table of
its eight microphysics kernels with their register counts. Every filter the cap
applies before compiling is arithmetic on a register count, so the table was
enough to replay the policy's decision for each of those eight: it declines all
of them at the shipped setting. The conclusion drawn --- that the cap's measured
saving was a proxy for #852's and would be spent --- then ran ahead of what the
replay could support, and a census on the real stack showed it false for most of
the saving.

What the replay could not see is the part of the population the table omits. The
cap's saving was priced over three kernels, and the largest of the three, worth
about two thirds of it, is a ClimaAtmos microphysics *cache* kernel that #852's
table does not list. #852 lowered its register count substantially and left it
one occupancy band short, so the policy still admits it and still caps it. The
two kernels the table does name are the two that escaped.

The replay was arithmetically exact --- the census reproduced its verdict on all
eight rows --- which is what made the overreach easy. A correct answer about the
rows of a table reads as an answer about the subsystem, and the gap between them
is invisible from inside the table. An author's table lists what that author
profiled, for the comparison that author was making; it is a sample of the
population chosen by someone answering a different question.

So when a treatment's reach is the question, enumerate the population and not
the published rows. The matching is where this bites twice over: the same
experiment nearly lost one of the eight anyway, because #852 attributes its
Jacobian row to `update_jacobian!` while this stack names the launch after the
function that issues it, and a name match against the table's spelling found
nothing and said nothing. Assert that every row of a borrowed table matches
something before drawing a conclusion from the match.

## 8y. One profile of a pair can run slow (2026-12-14)

Section 2b-i's rule --- kernel times from nsys are trustworthy, the gaps between
them are not --- held for every pass until this one, and it is still right about
what a kernel time measures. What it does not promise is that the run measured
was representative. A baseline profile ran slow across nearly the whole kernel
inventory, and the newer GPU toolchain in the other arm then read as a large
uniform device saving. A forced repeat of the baseline profile on the same
commit brought it level with the toolchain arm, and the unprofiled AMIP pair
had shown no saving all along. The figures, and the check that caught it, are
in `docs/experiments/gpu-toolchain.md`.

The evidence that made the saving convincing was all consistent with a slow
run, and none of it could tell the two apart. Same-register and
changed-register kernels moving alike rules out occupancy, but a lower clock
moves them alike too. The arms running on different GPUs was read as ruling out
one device's clocks, when one device's run was exactly what differed. And an
earlier pass had shown a similar drop in `main`, which turned out to belong to
other packages. Three agreeing observations from one profile are one
observation.

The guard is to read each profile against its own arm's unprofiled run rather
than only against the other profile. Kernel span per step and the AMIP stage's
steady-state step time agree closely on every earlier pass; the slow profile was
the only one outside that band. When a treatment's device saving is not echoed
by the unprofiled steady state, suspect the profile before the wall clock.

The toolchain itself turned out to cost several times the first-step compile
time for no runtime change and bitwise-identical answers, so CUDA.jl 6.6 is not
a lever for this benchmark.
