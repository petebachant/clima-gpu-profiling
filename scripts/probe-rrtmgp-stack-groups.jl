#!/usr/bin/env julia
# Report the g-point group count each stack point would choose at the AMIP grid.
#
# #646 rewrites `default_ngpt_groups`: it rounds the request up with `nextpow`,
# computes the affordable count more accurately by separating the band
# workspaces from the per-group cost, and rounds the result down to a power of
# two. At this grid `cld(TARGET_GPT_GROUP_COLUMNS, ncol)` is exactly 16, which
# is also MAX_NGPT_GROUPS, so both roundings are inert unless the memory bound
# binds -- and whether it binds is a property of the device, not of the source.
# A ladder whose rungs solve different numbers of groups is comparing
# configurations as well as implementations, so this says which it is.

import ClimaComms
@static pkgversion(ClimaComms) >= v"0.6" && ClimaComms.@import_required_backends
using CUDA
import RRTMGP
using Printf

function arg_value(flag, default)
    i = findfirst(==(flag), ARGS)
    isnothing(i) && return default
    value = ARGS[i + 1]
    deleteat!(ARGS, i:(i + 1))
    return value
end

const LABEL = arg_value("--label", "unknown")

function probe()
    context = ClimaComms.context()
    ClimaComms.init(context)
    device = ClimaComms.device(context)
    ncol = 16 * 16 * 6 * 4 * 4
    nlay = 79
    grid_params = RRTMGP.RRTMGPGridParams(
        Float32;
        context,
        domain_nlay = nlay,
        ncol,
        isothermal_boundary_layer = true,
    )
    rte = RRTMGP.RTE
    groups = rte.default_ngpt_groups(grid_params)
    bound = try
        rte._gpt_group_byte_bound(device)
    catch
        missing
    end
    per1 = try
        rte.gpt_group_bytes(Float32, ncol, grid_params.nlay, 1)
    catch
        missing
    end
    @printf(
        "%-7s ncol=%d nlay=%d  default_ngpt_groups=%d  MAX=%d  TARGET=%d  bound=%s  bytes_1group=%s\n",
        LABEL, ncol, grid_params.nlay, groups,
        rte.MAX_NGPT_GROUPS, rte.TARGET_GPT_GROUP_COLUMNS,
        string(bound), string(per1),
    )
    return nothing
end

probe()
