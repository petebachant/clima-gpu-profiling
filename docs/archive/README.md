# Retired experiments

Write-ups whose stages this project no longer runs. They were retired on
2026-11-30, when the repo was narrowed to one question: what the current
bottleneck is, and what the change in front of it is worth.

Nothing here was deleted. Each document still has its committed results file,
and each is live at the `meas/*` tag that measured it, where its stages are
unfrozen and its inputs exist --- `git checkout <tag> && calkit run <stage>`
reproduces it. What was removed is the claim that this project is currently
answering the question it asked.

The g-point experiments were retired because their subject is upstream:
RRTMGP #637 landed as squash `97f93cb9`, and #644 and #646 then replace the
grouped optics, sweep and reduction kernels with one fused kernel per band. The
code these documents measure exists in neither arm any more.

A second batch arrived the same day, from the other direction: documents that
had no stage building them at all. Calkit reports that as an error for question
evidence, and these were not cited by a question, so nothing checked them
against the pipeline --- the state the whole Markdown-stage mechanism exists to
prevent. The parameter-fold trilogy (`fold-decision-rule`, `fold-compile-cost`,
`val-fold-scope`) and `sedimentation-velocity-fold` are closed: the fold is
upstream in both arms, so it is no longer any arm's advantage.
`climacore-pr2598-report` records a fault that stopped reproducing when #2598
merged. `ci-kernel-gate` says in its own first line that nothing in it was
implemented or validated. `notes.md` was an undated idea list whose live
items --- warp shuffling, fusing redundant reads and writes --- are what RRTMGP
#644 and #646 now do upstream.

Scripts were retired with their stages in the same pass, which is why a script
named in a closed section of `docs/learnings.md` may not be on `main`. The tag
is where it still runs.

`radiation-memory`'s four raw Nsight Compute CSV exports were dropped at the
same time: 11.6 MB of per-kernel rows, against the 60 KB `stats.json` that
every one of that document's value markers actually reads. That is the storage
rule in `AGENTS.md` applied to its own output --- the derived statistics are the
record, the raw export is a cache --- and the `.ncu-rep` files they came from
are still in DVC, so `ncu --csv` regenerates them.
