# What the newer GPU toolchain does to the AMIP benchmark

Updating CUDA.jl, GPUCompiler and LLVM.jl in the AMIP environment, with every line of model code held fixed, makes the first time step take several times longer to compile and makes nothing run faster.
The first profile pair said otherwise: it put the newer toolchain's device time <!-- calkit value key=slow.mod_vs_slow_pct format="{:.0f}" path=results/docs/gpu-toolchain.json -->16<!-- /calkit value -->% below the baseline's, uniformly across kernels.
A repeat of the baseline profile withdrew that, and this document records both, because the way the first profile went wrong is a failure the pipeline's device-side numbers are usually trusted not to have.

It was found by accident.
On 2026-12-11 the arms for CliMA/ClimaAtmos.jl#4993 were resolved by dev'ing a ClimaAtmos whose compat required ClimaTimeSteppers 1.1, and Pkg met that by moving most of the environment's registry packages to their latest versions, CUDA.jl 6.6 among them.
Both arms took that resolution, so the #4993 comparison stayed fair, but `main` was then measured on a toolchain it had never run on, and it ran faster than it had the day before.

## Treatment

Both arms run upstream `main` of every package: ClimaAtmos `f12ce7bb7`, ClimaCore `26f8edd8f`, RRTMGP `f99a854c` and ClimaCoupler `main`.
The baseline's AMIP manifest is coupler `main`'s verbatim, apart from the three packages both arms dev from their submodules.
The mod arm differs from it in <!-- calkit value key=manifest.n_differing path=results/docs/gpu-toolchain.json -->21<!-- /calkit value --> registry packages and nothing else: CUDA.jl <!-- calkit value key=manifest.versions.CUDA.baseline path=results/docs/gpu-toolchain.json -->6.5.1<!-- /calkit value --> against <!-- calkit value key=manifest.versions.CUDA.mod path=results/docs/gpu-toolchain.json -->6.6.0<!-- /calkit value -->, GPUCompiler <!-- calkit value key=manifest.versions.GPUCompiler.baseline path=results/docs/gpu-toolchain.json -->2.26.0<!-- /calkit value --> against <!-- calkit value key=manifest.versions.GPUCompiler.mod path=results/docs/gpu-toolchain.json -->2.29.0<!-- /calkit value -->, LLVM.jl <!-- calkit value key=manifest.versions.LLVM.baseline path=results/docs/gpu-toolchain.json -->10.8.2<!-- /calkit value --> against <!-- calkit value key=manifest.versions.LLVM.mod path=results/docs/gpu-toolchain.json -->10.11.0<!-- /calkit value -->, and CUDA_Compiler_jll, which ships `ptxas`, <!-- calkit value key=manifest.versions.CUDA_Compiler_jll.baseline path=results/docs/gpu-toolchain.json -->0.6.8+0<!-- /calkit value --> against <!-- calkit value key=manifest.versions.CUDA_Compiler_jll.mod path=results/docs/gpu-toolchain.json -->0.6.9+0<!-- /calkit value -->.
The full list is in `results/docs/gpu-toolchain.json`, read from the two manifests by the stage below.

The mod arm was resolved in two steps, because Pkg holds a package at its installed version unless something forces it to move: updating CUDA.jl, GPUCompiler, LLVM.jl, GPUArrays and KernelAbstractions by name moved only GPUCompiler and LLVM.jl, and the CUDA family moved only when updated with `preserve=PRESERVE_NONE`.
`record-treatment` lists the arms as differing in ClimaCoupler.jl-mod alone, which is where the manifest lives.

## Device time

The Nsight Systems pair profiles the same 120 steps in each arm, and in the pair this document reads the baseline ran on GPU <!-- calkit value key=gpus.baseline_nsys path=results/docs/gpu-toolchain.json -->0<!-- /calkit value --> and the mod arm on GPU <!-- calkit value key=gpus.mod_nsys path=results/docs/gpu-toolchain.json -->0<!-- /calkit value -->.
Device time over the window is <!-- calkit value key=device.baseline_s format="{:.2f}" path=results/docs/gpu-toolchain.json -->22.93<!-- /calkit value --> s in the baseline and <!-- calkit value key=device.mod_s format="{:.2f}" path=results/docs/gpu-toolchain.json -->22.91<!-- /calkit value --> s on the newer toolchain, a change of <!-- calkit value key=device.change_pct format="{:+.2f}" path=results/docs/gpu-toolchain.json -->-0.07<!-- /calkit value -->%, over <!-- calkit value key=device.launches_baseline format="{:,}" path=results/docs/gpu-toolchain.json -->151,428<!-- /calkit value --> and <!-- calkit value key=device.launches_mod format="{:,}" path=results/docs/gpu-toolchain.json -->151,428<!-- /calkit value --> kernel launches.
Every kernel name pairs across the arms once the checkout path is normalized (<!-- calkit value key=device.unpaired path=results/docs/gpu-toolchain.json -->0<!-- /calkit value --> unpaired), and no kernel among the ten hottest moves by more than <!-- calkit value key=device.top10_max_abs_change_pct format="{:.1f}" path=results/docs/gpu-toolchain.json -->1.5<!-- /calkit value -->%.

## The profile that ran slow

The first baseline profile of this pass, committed at `9a5face`, ran on GPU <!-- calkit value key=slow.gpu path=results/docs/gpu-toolchain.json -->1<!-- /calkit value --> and recorded <!-- calkit value key=slow.device_s format="{:.2f}" path=results/docs/gpu-toolchain.json -->27.27<!-- /calkit value --> s of device time, <!-- calkit value key=slow.vs_repeat_pct format="{:+.1f}" path=results/docs/gpu-toolchain.json -->+18.9<!-- /calkit value -->% against the repeat of the same committed code.
The slowdown was spread across the inventory rather than located in any kernel: the median ratio over the fifty hottest kernels is <!-- calkit value key=slow.median_ratio_top50 format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.190<!-- /calkit value -->, and <!-- calkit value key=slow.share_within_3pct format="{:.0%}" path=results/docs/gpu-toolchain.json -->70%<!-- /calkit value --> of the device time sits in kernels within 3% of that ratio.
The hottest kernel, <!-- calkit value key=slow.top.0.kernel path=results/docs/gpu-toolchain.json -->`field_matrix_solve`<!-- /calkit value -->, slowed by a factor of <!-- calkit value key=slow.top.0.ratio format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.200<!-- /calkit value -->, while the plain broadcast kernel `gpu_broadcast_kernel_linear` slowed by only <!-- calkit value key=slow.broadcast_ratio format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.084<!-- /calkit value -->.
A compute-bound kernel slowing more than a memory-bound one is what a lower SM clock would produce; that is an inference, since the profile records no clocks, and the cause is not known.

Compared against that profile, the newer toolchain looked <!-- calkit value key=slow.mod_vs_slow_pct format="{:.0f}" path=results/docs/gpu-toolchain.json -->16<!-- /calkit value -->% faster, and the shape of the gap made it convincing: same-register and changed-register kernels moved alike, the two profiles had run on different GPUs, which was read as ruling out one device's clocks, and the accidental pass had shown a similar drop in `main`.
What exposed it is a check this pipeline can run on any pass: the profiled kernel span per step against the unprofiled run's steady-state step time, taken as the median over the progress intervals from step 128 to the end, so that compilation falls outside the window and the daily writes do not move the median.
For the slow profile that ratio was <!-- calkit value key=slow.span_over_steady format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.184<!-- /calkit value -->.
Across <!-- calkit value key=history.n_runs path=results/docs/gpu-toolchain.json -->18<!-- /calkit value --> other profiled runs from `0ccee41` on, the current pair included, it lies between <!-- calkit value key=history.ratio_min format="{:.3f}" path=results/docs/gpu-toolchain.json -->0.811<!-- /calkit value --> and <!-- calkit value key=history.ratio_max format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.061<!-- /calkit value -->, and the repeat brought the baseline back to <!-- calkit value key=check.baseline_span_over_steady format="{:.3f}" path=results/docs/gpu-toolchain.json -->0.997<!-- /calkit value -->.
A device-side figure is trustworthy as a measurement of the run that produced it, and that run can still be unrepresentative.

## Compile time

The first step is where Julia compiles the step's kernels, so its wall time is dominated by compilation.
On the same GPU it takes <!-- calkit value key=compile.first_step_baseline_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->807<!-- /calkit value --> s in the baseline profile and <!-- calkit value key=compile.first_step_mod_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->3273<!-- /calkit value --> s in the mod profile, <!-- calkit value key=compile.first_step_ratio format="{:.1f}" path=results/docs/gpu-toolchain.json -->4.1<!-- /calkit value -->x as long.
The unprofiled runs agree: their first coupling step takes <!-- calkit value key=compile.amip_first_step_baseline_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->750<!-- /calkit value --> s and <!-- calkit value key=compile.amip_first_step_mod_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->3426<!-- /calkit value --> s.
Setting up the coupled simulation, which compiles the initialization kernels, takes <!-- calkit value key=compile.setup_baseline_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->639<!-- /calkit value --> s and <!-- calkit value key=compile.setup_mod_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->711<!-- /calkit value --> s in the profiles, so most of the penalty falls on the step's own kernels.
In the accidental pass `main`'s first step took <!-- calkit value key=history.first_step_2026_12_11_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->816<!-- /calkit value --> s on the 2026-12-11 packages and <!-- calkit value key=history.first_step_2026_12_12_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->3760<!-- /calkit value --> s on the dragged-in resolution, and the unprofiled run timed out at two hours before printing a step.

## Wall clock

The unprofiled four-day pair runs at <!-- calkit value key=amip.sypd_baseline format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.491<!-- /calkit value --> SYPD in the baseline and <!-- calkit value key=amip.sypd_mod format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.461<!-- /calkit value --> SYPD on the newer toolchain, a change of <!-- calkit value key=amip.sypd_change_pct format="{:+.1f}" path=results/docs/gpu-toolchain.json -->-2.0<!-- /calkit value -->%, at the same dt of <!-- calkit value key=amip.dt_s format="{:.0f}" path=results/docs/gpu-toolchain.json -->120<!-- /calkit value --> s.
ClimaCoupler's figure excludes the first step but not the kernels compiled lazily later in the run, which the newer toolchain also compiles more slowly, so the steady state is the cleaner comparison: <!-- calkit value key=amip.steady_baseline_s format="{:.4f}" path=results/docs/gpu-toolchain.json -->0.1944<!-- /calkit value --> s per step against <!-- calkit value key=amip.steady_mod_s format="{:.4f}" path=results/docs/gpu-toolchain.json -->0.1979<!-- /calkit value --> s.
Either way, there is no runtime saving to recover the compile time against, so every run on the newer toolchain is slower overall, by <!-- calkit value key=amip.extra_first_step_min format="{:.0f}" path=results/docs/gpu-toolchain.json -->45<!-- /calkit value --> minutes of first-step compilation here.

The mod arm's first unprofiled run is excluded from that comparison.
It ran at <!-- calkit value key=excluded.sypd format="{:.3f}" path=results/docs/gpu-toolchain.json -->0.246<!-- /calkit value --> SYPD, <!-- calkit value key=excluded.step_s format="{:.3f}" path=results/docs/gpu-toolchain.json -->1.335<!-- /calkit value --> s per coupling step, and a forced resubmission of the same commit on the same GPU ran normally.
`results/sypd-repeats.json` keeps it in the record with the reason and leaves it out of every group statistic.

## Where the accidental pass's speedup came from

On 2026-12-11 and 2026-12-12 `main` ran with the same ClimaAtmos and ClimaCore code on two package sets, and its unprofiled steady state fell from <!-- calkit value key=history.steady_2026_12_11_s format="{:.4f}" path=results/docs/gpu-toolchain.json -->0.2313<!-- /calkit value --> s to <!-- calkit value key=history.steady_2026_12_12_s format="{:.4f}" path=results/docs/gpu-toolchain.json -->0.1964<!-- /calkit value --> s per step.
That speedup is real, unlike the profile above, but the pair here shows the GPU toolchain alone moves nothing, so it came with the other packages the resolution moved.
Coupler `main` has since taken up nearly all of them: outside the toolchain, today's baseline manifest differs from the 2026-12-12 resolution in <!-- calkit value key=history.n_nontoolchain_vs_2026_12_12 path=results/docs/gpu-toolchain.json -->20<!-- /calkit value --> packages, most of them by a patch release.
The baseline here, without the newer toolchain, steps at <!-- calkit value key=amip.steady_baseline_s format="{:.4f}" path=results/docs/gpu-toolchain.json -->0.1944<!-- /calkit value --> s; its model code is two days newer, so the match is consistent with that reading rather than a test of it.

## Answers

The answer diff compares the daily diagnostics the two arms wrote over four simulated days: <!-- calkit value key=answers.identical path=results/docs/gpu-toolchain.json -->80<!-- /calkit value --> of <!-- calkit value key=answers.compared path=results/docs/gpu-toolchain.json -->80<!-- /calkit value --> variables are identical, and the diff's bitwise verdict is <!-- calkit value key=answers.bitwise path=results/docs/gpu-toolchain.json -->true<!-- /calkit value -->.
The model's chaotic growth would amplify a single changed bit to a visible difference within days, so the two toolchains compute exactly the same floating-point results, at the same speed, from code one of them takes several times longer to produce.

## Values

```python calkit stage name=values environment=py outputs=[{path: results/docs/gpu-toolchain.json, storage: git}] inputs=[results/nsys/baseline.sqlite, results/nsys/mod.sqlite, .calkit/scheduler/logs/baseline-nsys.out, .calkit/scheduler/logs/mod-nsys.out, .calkit/scheduler/logs/amip-baseline.out, .calkit/scheduler/logs/amip-mod.out, results/amip-answer-diff.json, results/sypd-repeats.json, ClimaCoupler.jl/experiments/AMIP/Manifest-v1.13.toml, ClimaCoupler.jl-mod/experiments/AMIP/Manifest-v1.13.toml]
import datetime
import json
import os
import re
import sqlite3
import statistics
import subprocess
import tomllib

MANIFEST = "experiments/AMIP/Manifest-v1.13.toml"


def at(rev, path):
    return subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout


def versions(path):
    deps = tomllib.load(open(path, "rb"))["deps"]
    return {name: entries[0].get("version") for name, entries in deps.items() if "path" not in entries[0]}


base_v = versions(f"ClimaCoupler.jl/{MANIFEST}")
mod_v = versions(f"ClimaCoupler.jl-mod/{MANIFEST}")
differing = sorted(n for n in set(base_v) | set(mod_v) if base_v.get(n) != mod_v.get(n))
manifest = {
    "n_differing": len(differing),
    "versions": {n: {"baseline": base_v.get(n) or "absent", "mod": mod_v.get(n) or "absent"} for n in differing},
}
for name in ("CUDA", "GPUCompiler", "LLVM", "CUDA_Compiler_jll"):
    assert name in manifest["versions"], f"{name} does not differ between the arms"


# A call-site name carries the arm's checkout path, the only thing that
# differs between the arms' names.
def by_name(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    q = """select s.value, count(*), sum(k.end - k.start)
           from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName group by 1"""
    out = {}
    for name, n, ns in con.execute(q):
        key = name.replace("_jl_mod_", "_jl_")
        assert key not in out, f"two names map to {key}"
        out[key] = (n, ns / 1e9)
    con.close()
    return out


def kernel_span_s(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    lo, hi = con.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    con.close()
    return (hi - lo) / 1e9


def pct(new, old):
    return 100.0 * (new - old) / old


def short(k):
    return "`" + re.sub(r"__?FILE_.*", "", k) + "`"


base = by_name("results/nsys/baseline.sqlite")
mod = by_name("results/nsys/mod.sqlite")
paired = set(base) & set(mod)
hot = sorted(paired, key=lambda k: -base[k][1])
device = {
    "baseline_s": sum(v[1] for v in base.values()),
    "mod_s": sum(v[1] for v in mod.values()),
    "launches_baseline": sum(v[0] for v in base.values()),
    "launches_mod": sum(v[0] for v in mod.values()),
    "unpaired": len(set(base) ^ set(mod)),
    "top10_max_abs_change_pct": max(abs(pct(mod[k][1], base[k][1])) for k in hot[:10]),
}
device["change_pct"] = pct(device["mod_s"], device["baseline_s"])

# The slow profile is read back from the DVC cache by the hash its own commit
# recorded, so it cannot be confused with whatever profile is checked out.
SLOW_REV = "9a5face"
lock = at(SLOW_REV, "dvc.lock")
md5 = re.search(r"- path: results/nsys/baseline\.sqlite\n\s+hash: md5\n\s+md5: ([0-9a-f]{32})", lock).group(1)
slow_path = f".dvc/cache/files/md5/{md5[:2]}/{md5[2:]}"
assert os.path.exists(slow_path), f"{slow_path} missing; fetch it with `calkit dvc pull` at {SLOW_REV}"
slow_k = by_name(slow_path)
assert set(slow_k) == set(base), "the slow profile and the repeat ran different kernel inventories"
ratio = {k: slow_k[k][1] / base[k][1] for k in base}
median50 = statistics.median(ratio[k] for k in hot[:50])
slow_device = sum(v[1] for v in slow_k.values())
broadcast = [k for k in base if k == "gpu_broadcast_kernel_linear"]
assert len(broadcast) == 1, "no plain broadcast kernel to compare"
slow = {
    "device_s": slow_device,
    "vs_repeat_pct": pct(slow_device, device["baseline_s"]),
    "mod_vs_slow_pct": -pct(device["mod_s"], slow_device),
    "median_ratio_top50": median50,
    "share_within_3pct": sum(base[k][1] for k in base if abs(ratio[k] / median50 - 1) < 0.03) / device["baseline_s"],
    "broadcast_ratio": ratio[broadcast[0]],
    "top": [{"kernel": short(k), "ratio": ratio[k]} for k in hot[:5]],
}


def secs(s):
    return sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"([\d.]+) (h|m|s)\b", s))


# Each progress block prints the remaining time and the finish time it
# implies, so their difference is the wall clock at that step, to the second.
def steady_s(text):
    pts = []
    for m in re.finditer(r"step = (\d+) .*?\n│   walltime remaining ≈ ([^(]+)\(([^)]+)\)", text):
        now = datetime.datetime.fromisoformat(m.group(3)) - datetime.timedelta(seconds=secs(m.group(2)))
        pts.append((int(m.group(1)), now))
    rates = [
        (t1 - t0).total_seconds() / (s1 - s0)
        for (s0, t0), (s1, t1) in zip(pts, pts[1:])
        if s0 >= 128 and (t1 - t0).total_seconds() >= 20
    ]
    assert len(rates) >= 5, "too few progress intervals for a steady state"
    return statistics.median(rates)


def first_step_s(text):
    m = re.search(r"Warmup step 1 / 3\n\S*\s+wall_ms = ([0-9.e+]+)", text)
    assert m, "no first-step timing in the log"
    return float(m.group(1)) / 1e3


def timed_s(label, text):
    m = re.search(label + r" \((?:(\d+) h )?(?:(\d+) min )?([0-9.]+) s", text)
    assert m, f"no {label} timing in the log"
    return 3600 * int(m.group(1) or 0) + 60 * int(m.group(2) or 0) + float(m.group(3))


def gpu(text):
    m = re.search(r"gpu-guard: running on GPU\(s\) \[(\d+)\]", text)
    assert m, "no GPU line in the log"
    return m.group(1)


def amip(text):
    sypd = re.findall(r"\[ Info: SYPD: ([0-9.]+)", text)
    dt = re.findall(r'"dt_cpl" => "(\d+)secs"', text)
    assert sypd and dt, "the AMIP run did not finish"
    return float(sypd[-1]), float(dt[-1])


log = {s: open(f".calkit/scheduler/logs/{s}.out").read() for s in ("baseline-nsys", "mod-nsys", "amip-baseline", "amip-mod")}
compile_ = {
    "first_step_baseline_s": first_step_s(log["baseline-nsys"]),
    "first_step_mod_s": first_step_s(log["mod-nsys"]),
    "setup_baseline_s": timed_s(r"Set up CoupledSimulation", log["baseline-nsys"]),
    "setup_mod_s": timed_s(r"Set up CoupledSimulation", log["mod-nsys"]),
    "amip_first_step_baseline_s": timed_s(r"First coupling step \(includes compilation\)", log["amip-baseline"]),
    "amip_first_step_mod_s": timed_s(r"First coupling step \(includes compilation\)", log["amip-mod"]),
}
compile_["first_step_ratio"] = compile_["first_step_mod_s"] / compile_["first_step_baseline_s"]

sypd_b, dt_b = amip(log["amip-baseline"])
sypd_m, dt_m = amip(log["amip-mod"])
assert dt_b == dt_m, "the arms ran different timesteps"
amip_ = {
    "sypd_baseline": sypd_b,
    "sypd_mod": sypd_m,
    "sypd_change_pct": pct(sypd_m, sypd_b),
    "dt_s": dt_b,
    "steady_baseline_s": steady_s(log["amip-baseline"]),
    "steady_mod_s": steady_s(log["amip-mod"]),
    "extra_first_step_min": (compile_["amip_first_step_mod_s"] - compile_["amip_first_step_baseline_s"]) / 60,
}
assert compile_["amip_first_step_mod_s"] > compile_["amip_first_step_baseline_s"]

check = {
    "baseline_span_over_steady": kernel_span_s("results/nsys/baseline.sqlite") / 120 / amip_["steady_baseline_s"],
    "mod_span_over_steady": kernel_span_s("results/nsys/mod.sqlite") / 120 / amip_["steady_mod_s"],
}
slow["gpu"] = gpu(at(SLOW_REV, ".calkit/scheduler/logs/baseline-nsys.out"))
slow["span_over_steady"] = (
    json.loads(at(SLOW_REV, "results/summary.json"))["baseline"]["kernel_span_s"] / 120 / amip_["steady_baseline_s"]
)

# Every committed pass whose summary and AMIP logs carry the fields above.
# 68ba4ab is main on the 2026-12-11 packages, 9042c3f main on the resolution
# #4993 forced.
HISTORY = ["0ccee41", "622e5a6", "2dcc8b0", "d3bdd29", "ba113af", "d90ea4b", "68ba4ab", "9042c3f"]
ratios = []
steady_at = {}
for rev in HISTORY:
    summary = json.loads(at(rev, "results/summary.json"))
    for arm in ("baseline", "mod"):
        st = steady_s(at(rev, f".calkit/scheduler/logs/amip-{arm}.out"))
        steady_at[(rev, arm)] = st
        ratios.append(summary[arm]["kernel_span_s"] / 120 / st)
ratios += [check["baseline_span_over_steady"], check["mod_span_over_steady"]]
# The 2026-12-12 resolution's manifest, read through the baseline Coupler
# pointer 9042c3f recorded.
coupler_1212 = subprocess.run(["git", "ls-tree", "9042c3f", "ClimaCoupler.jl"], capture_output=True, text=True, check=True).stdout.split()[2]
v_1212 = {
    n: e[0].get("version")
    for n, e in tomllib.loads(
        subprocess.run(["git", "-C", "ClimaCoupler.jl", "show", f"{coupler_1212}:{MANIFEST}"], capture_output=True, text=True, check=True).stdout
    )["deps"].items()
    if "path" not in e[0]
}
nontoolchain = [n for n in set(v_1212) | set(base_v) if v_1212.get(n) != base_v.get(n) and n not in differing]
history = {
    "n_nontoolchain_vs_2026_12_12": len(nontoolchain),
    "n_runs": len(ratios),
    "ratio_min": min(ratios),
    "ratio_max": max(ratios),
    "steady_2026_12_11_s": steady_at[("68ba4ab", "baseline")],
    "steady_2026_12_12_s": steady_at[("9042c3f", "baseline")],
    "first_step_2026_12_11_s": first_step_s(at("68ba4ab", ".calkit/scheduler/logs/baseline-nsys.out")),
    "first_step_2026_12_12_s": first_step_s(at("9042c3f", ".calkit/scheduler/logs/baseline-nsys.out")),
}
assert slow["span_over_steady"] > history["ratio_max"], "the slow profile is no longer outside the range"

excluded = [p for p in json.load(open("results/sypd-repeats.json"))["pairs"] if p.get("excluded")]
assert excluded and excluded[-1]["diff_digest"] == json.load(open("results/sypd-repeats.json"))["latest_treatment"]["diff_digest"]
excluded = {"sypd": excluded[-1]["mod"]["sypd"], "step_s": excluded[-1]["mod"]["step_s"], "reason": excluded[-1]["excluded"]}

diff = json.load(open("results/amip-answer-diff.json"))
answers = {"compared": diff["n_variables"], "identical": diff["n_identical"], "bitwise": diff["bitwise_identical"]}

values = {
    "manifest": manifest,
    "device": device,
    "gpus": {"baseline_nsys": gpu(log["baseline-nsys"]), "mod_nsys": gpu(log["mod-nsys"])},
    "slow": slow,
    "check": check,
    "compile": compile_,
    "amip": amip_,
    "excluded": excluded,
    "history": history,
    "answers": answers,
}
json.dump(values, open("results/docs/gpu-toolchain.json", "w"), indent=2)
```
