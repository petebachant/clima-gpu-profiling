#!/usr/bin/env bash
# Diff each repo's `mod` against its base and save the diffs in `diffs`.
#
# Only packages carrying an actual treatment land at the top level, so `ls
# diffs` answers "what is under test" without a reader having to open files to
# find out. A package whose arms differ only in the AMIP Manifest's dev paths is
# wired, not treated, and goes under diffs/not-treatments; an identical package
# gets no file at all. diffs/README.md lists every package either way, so an
# absent diff is stated rather than inferred from a missing file.

set -euo pipefail

rm -rf diffs
mkdir -p diffs/not-treatments

# Where the arms' dev paths live. Julia 1.13's Pkg writes them into the AMIP
# `Project.toml`'s `[sources]` table as well as the manifest, so wiring spans two
# files now; checking only the manifest reported the Coupler as "Under test" on
# the strength of the rewiring alone.
WIRING_PATHS="experiments/AMIP/Manifest-v1.13.toml experiments/AMIP/Project.toml"
WIRING_RE="^(experiments/AMIP/Manifest-v1\\.13\\.toml|experiments/AMIP/Project\\.toml)$"

# Paths no stage reads, so an arm difference in them cannot reach a run. Upstream's
# own CI configuration is the case in hand: on 2026-10-19 a one-line bump to
# ClimaAtmos's `[perf]` pipeline turned the index line into "61 changed lines across
# 4 file(s). **Under test.**", which is three true words and two false ones.
NOT_RUN_PATHS='^\.buildkite/'
index=""

# RRTMGP is here because both arms have their own submodule at the same base,
# so the plain base-vs-mod directory comparison works. That symmetry is
# deliberate: CloudMicrophysics has a mod-only submodule against a registry
# baseline, which is why its diff needs the special handling below and why
# upstream drift rode along inside every CM experiment (docs/learnings.md 4i).
for repo in ClimaAtmos.jl ClimaCore.jl ClimaCoupler.jl RRTMGP.jl; do
    base="${repo}"
    mod="${repo}-mod"
    tmp="$(mktemp)"

    # Collect non-ignored files from both sides (tracked + untracked non-ignored)
    base_files=$(git -C "${base}" ls-files; git -C "${base}" ls-files --others --exclude-standard)
    mod_files=$(git -C "${mod}" ls-files; git -C "${mod}" ls-files --others --exclude-standard)
    all_files=$(printf '%s\n%s\n' "${base_files}" "${mod_files}" | sort -u)
    run_files=$(printf '%s\n' "${all_files}" | grep -Ev "${NOT_RUN_PATHS}" || true)
    skip_files=$(printf '%s\n' "${all_files}" | grep -E "${NOT_RUN_PATHS}" || true)

    while IFS= read -r file; do
        [ -n "${file}" ] || continue
        base_f="${base}/${file}"
        mod_f="${mod}/${file}"
        [ -f "${base_f}" ] || base_f="/dev/null"
        [ -f "${mod_f}" ] || mod_f="/dev/null"
        git diff --no-index "${base_f}" "${mod_f}" || true
    done <<< "${run_files}" > "${tmp}"

    # Counted, not diffed: the index states the difference exists rather than
    # leaving a reader to infer it from an absent file.
    tmp_skip="$(mktemp)"
    while IFS= read -r file; do
        [ -n "${file}" ] || continue
        base_f="${base}/${file}"
        mod_f="${mod}/${file}"
        [ -f "${base_f}" ] || base_f="/dev/null"
        [ -f "${mod_f}" ] || mod_f="/dev/null"
        git diff --no-index "${base_f}" "${mod_f}" || true
    done <<< "${skip_files}" > "${tmp_skip}"
    n_skip=$(grep -c '^[+-][^+-]' "${tmp_skip}" || true)
    rm -f "${tmp_skip}"
    skip_note=""
    if [ "${n_skip}" -gt 0 ]; then
        skip_note=" The arms also differ by ${n_skip} line(s) under .buildkite/, which no stage reads, so that is not in the diff."
    fi

    # Which files the diff actually touches, as paths inside the package.
    changed=$(grep '^diff --git ' "${tmp}" | sed -E "s|^diff --git a/${base}/||; s| b/.*$||" | sort -u || true)
    other=$(printf '%s\n' "${changed}" | grep -Ev "${WIRING_RE}" | grep -v '^$' || true)
    n_files=$(printf '%s\n' "${changed}" | grep -c '[^[:space:]]' || true)
    n_lines=$(grep -c '^[+-][^+-]' "${tmp}" || true)

    if [ -z "${changed}" ]; then
        rm -f "${tmp}"
        index="${index}- **${repo}** --- identical in both arms, so no diff file.${skip_note}\n"
    elif [ -z "${other}" ]; then
        mv "${tmp}" "diffs/not-treatments/${repo}.diff"
        index="${index}- **${repo}** --- not-treatments/${repo}.diff: ${n_lines} changed lines, all in ${WIRING_PATHS}. This is the dev-path rewiring that points the mod arm at the -mod submodules. It is how the arm is built, not what is under test.${skip_note}\n"
    else
        mv "${tmp}" "diffs/${repo}.diff"
        index="${index}- **${repo}** --- ${repo}.diff: ${n_lines} changed lines across ${n_files} file(s). **Under test.**${skip_note}\n"
    fi
done

# CloudMicrophysics carries no submodule: both arms take the version the Coupler
# AMIP manifest pins from the registry, so there is no arm difference to report.
# The guard is the point -- if either manifest ever devs it, a treatment is
# reaching the run with no diff beside it, which is the failure the pair of
# submodules used to make visible.
for cm_manifest in ClimaCoupler.jl ClimaCoupler.jl-mod; do
    if grep -q 'path = ".*CloudMicrophysics' \
        "${cm_manifest}/experiments/AMIP/Manifest-v1.13.toml"; then
        echo "ERROR: ${cm_manifest} devs CloudMicrophysics, but no submodule" \
             "carries it; re-add one so its diff is archived" >&2
        exit 1
    fi
done
index="${index}- **CloudMicrophysics.jl** --- not dev'd by either arm and carries no submodule here, so it does not reach the run and there is no arm difference to report. Both arms take the version the Coupler AMIP manifest pins from the registry.\n"

rmdir diffs/not-treatments 2>/dev/null || true

# What the diffs were generated from, so a stage recording a diff digest can
# assert the digest describes the submodules recorded beside it. A pointer move
# with a stale diffs/ pairs a live stack with the previous stack's digest, and
# the AMIP pair recorded from that keys to the wrong treatment permanently.
for repo in ClimaAtmos.jl ClimaAtmos.jl-mod ClimaCore.jl ClimaCore.jl-mod \
    ClimaCoupler.jl ClimaCoupler.jl-mod RRTMGP.jl RRTMGP.jl-mod; do
    [ -d "${repo}" ] || continue
    state=clean
    [ -z "$(git -C "${repo}" status --porcelain)" ] || state=dirty
    echo "${repo} $(git -C "${repo}" rev-parse HEAD) ${state}"
done > diffs/.stack

{
    echo "# What differs between the two arms"
    echo
    echo "Generated by scripts/make-diffs.sh. A package with no diff file below"
    echo "is identical in both arms; the list is complete either way, so nothing"
    echo "has to be inferred from a file's absence."
    echo
    printf '%b' "${index}"
} > diffs/README.md

echo "--- diffs/ ---"
ls diffs
echo "--- index ---"
printf '%b' "${index}"
