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
