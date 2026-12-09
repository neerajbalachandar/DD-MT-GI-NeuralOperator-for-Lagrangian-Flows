# R6b: cost of FLOWVPM's fast multipole method (the solver that generated the training data), on the same
# synthetic coaxial ring pairs as scripts/paper/timing.py, so the three methods share one figure.
#
#   JULIA_NUM_THREADS=12 julia --project=~/FLOWUnsteady scripts/paper/timing_fmm.jl .experiments/paper/measurements/timing_fmm.json
#
# (a) one FLOWVPM UJ_fmm call (u and grad u at all N particles), N = 1440 * 2^k, for
#       fixed core sigma = 0.1, and overlap-preserving sigma = 0.1 (1440/N)^(1/3)
#     FMM settings exactly as in datagen_code/training_sweep.jl (p=6, ncrit=60, theta=0.3, auto-tuning on),
#     Winckelmans kernel.  Warm-up calls let the auto-tuner settle and exclude JIT compilation.
# (b) field reconstruction at N = 5760 on n^3 grids: grid nodes are added as weak probe particles and one
#     UJ_fmm call evaluates all of them, as datagen_code/utilities/utilities_fluiddomain.jl does.
# (c) accuracy of the FMM against FLOWVPM's direct summation (UJ_direct) for N <= ACC_MAX.
#
# Each point: 5 warm-up calls with auto-tuning on (also excludes JIT compilation), then the median of 5 timed
# calls with the tuned p / ncrit frozen.  A series stops after the first point above MAX_SECONDS.
import FLOWVPM
const vpm = FLOWVPM
using Random, Statistics, Printf, Dates

const OUT = length(ARGS) >= 1 ? ARGS[1] : ".experiments/paper/measurements/timing_fmm.json"
const KMAX = parse(Int, get(ENV, "KMAX", "8"))
const GRIDS = parse.(Int, split(get(ENV, "GRIDS", "32 64 96 128")))
const NFIELD = parse(Int, get(ENV, "FIELD_PARTICLES", "5760"))
const MAX_SECONDS = parse(Float64, get(ENV, "MAX_SECONDS", "60"))
const ACC_MAX = parse(Int, get(ENV, "ACC_MAX", "11520"))
const WARMUP = parse(Int, get(ENV, "WARMUP", "5"))

generation_fmm() = vpm.FMM(; p=6, ncrit=60, theta=0.3, shrink_recenter=true,
                           autotune_reg_error=false, default_rho_over_sigma=1.0)

new_field(maxp; UJ=vpm.UJ_fmm) = vpm.ParticleField(maxp; formulation=vpm.cVPM, SFS=vpm.noSFS,
    relaxation=vpm.correctedpedrizzetti, kernel=vpm.winckelmans, viscous=vpm.Inviscid(),
    transposed=true, integration=vpm.rungekutta3, UJ=UJ, fmm=generation_fmm())

"Same geometry as timing.py ring_pair: two coaxial tori (R=1, fixed core 0.1, z=0 and z=1), Gamma_ring=10."
function ring_pair!(pf, N, sigma, rng; R=1.0, sep=1.0, gamma_ring=10.0, core=0.1)
    n = N ÷ 2
    for z0 in (0.0, sep)
        for _ in 1:n
            th = 2pi * rand(rng); rho = core * sqrt(rand(rng)); ph = 2pi * rand(rng)
            rr = R + rho * cos(ph)
            X = (rr * cos(th), rr * sin(th), z0 + rho * sin(ph))
            g = gamma_ring * 2pi * R / n
            vpm.add_particle(pf, X, (-g * sin(th), g * cos(th), 0.0), sigma)
        end
    end
    return pf
end

"Warm-up calls with FLOWVPM's auto-tuning of p / ncrit on (as in a simulation), then time with the tuned
settings frozen, so the timed calls are comparable."
function bench_fmm(pf; warmup=WARMUP, reps=5)
    for _ in 1:warmup; vpm.UJ_fmm(pf); end
    ts = [(@elapsed vpm.UJ_fmm(pf; autotune=false)) for _ in 1:reps]
    return median(ts), ts
end

function UJ_of(pf)
    np = vpm.get_np(pf)
    return copy(pf.particles[vpm.U_INDEX, 1:np]), copy(pf.particles[vpm.J_INDEX, 1:np])
end

relerr(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))

function series(name, sigma_of, rows, acc)
    rng = MersenneTwister(0)
    for k in 0:KMAX
        N = 1440 * 2^k
        sig = sigma_of(N)
        pf = ring_pair!(new_field(N), N, sig, rng)
        med, ts = bench_fmm(pf)
        push!(rows, Dict("series" => name, "N" => N, "sigma" => sig, "median_s" => med, "times_s" => ts,
                         "p" => pf.fmm.p, "ncrit" => pf.fmm.ncrit))
        @printf("[R6-FMM] %-26s N=%8d  %10.2f ms  (p=%d, ncrit=%d)\n", name, N, 1e3 * med, pf.fmm.p, pf.fmm.ncrit)
        flush(stdout)
        if N <= ACC_MAX
            Uf, Jf = UJ_of(pf)
            pd = new_field(N; UJ=vpm.UJ_direct)
            pd.particles[:, 1:N] .= pf.particles[:, 1:N]; pd.np = N
            vpm.UJ_direct(pd)
            Ud, Jd = UJ_of(pd)
            e = Dict("series" => name, "N" => N, "rel_l2_u" => relerr(Uf, Ud), "rel_l2_J" => relerr(Jf, Jd))
            push!(acc, e)
            @printf("[R6-FMM]   accuracy vs direct: |du|/|u| = %.2e, |dJ|/|J| = %.2e\n", e["rel_l2_u"], e["rel_l2_J"])
        end
        med > MAX_SECONDS && (println("[R6-FMM] $name: stopping (> $(MAX_SECONDS)s per call)"); break)
    end
end

function field_series(field)
    for n in GRIDS
        M = n^3
        pf = ring_pair!(new_field(NFIELD + M), NFIELD, 0.1, MersenneTwister(1))
        # probe particles as in utilities_fluiddomain.jl (f_Gamma = 1e-2, f_sigma = 0.5)
        Gmin = minimum(sqrt(sum(abs2, pf.particles[vpm.GAMMA_INDEX, i])) for i in 1:NFIELD)
        sp = 0.5 * 0.1
        xs = range(-2.5, 2.5; length=n); zs = range(-2.0, 3.0; length=n)
        for x in xs, y in xs, z in zs
            vpm.add_particle(pf, (x, y, z), (1e-2Gmin, 1e-2Gmin, 1e-2Gmin), sp)
        end
        med, ts = bench_fmm(pf)
        push!(field, Dict("series" => "fmm", "M" => M, "n" => n, "N" => NFIELD, "median_s" => med, "times_s" => ts))
        @printf("[R6-FMM] field fmm M=%d^3  %8.3f s\n", n, med); flush(stdout)
        med > MAX_SECONDS && break
    end
end

function main()
    println("[R6-FMM] FLOWVPM FMM timing, $(Threads.nthreads()) Julia threads, CPU: $(Sys.cpu_info()[1].model)")
    rows, acc, field = Dict[], Dict[], Dict[]
    series("fmm_fixed_sigma", N -> 0.1, rows, acc)
    series("fmm_overlap_preserving", N -> 0.1 * (1440 / N)^(1 / 3), rows, acc)
    field_series(field)
    meta = Dict("solver" => "FLOWVPM UJ_fmm (FastMultipole), cVPM, Winckelmans kernel",
                "fmm" => "p=6, ncrit=60, theta=0.3, shrink_recenter, autotune p/ncrit on, rho/sigma=1",
                "threads" => Threads.nthreads(), "cpu" => strip(Sys.cpu_info()[1].model),
                "ncores" => length(Sys.cpu_info()), "julia" => string(VERSION),
                "hostname" => gethostname(), "date" => string(now()),
                "warmup" => WARMUP, "reps" => 5, "statistic" => "median")
    mkpath(dirname(OUT))
    open(OUT, "w") do io
        print(io, json(Dict("meta" => meta, "particles" => rows, "accuracy" => acc, "field" => field)))
    end
    println("[R6-FMM] wrote $OUT")
end

# minimal JSON writer (no extra package dependency)
json(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
json(x::Real) = isfinite(x) ? string(x) : "null"
json(x::Bool) = string(x)
json(x::AbstractVector) = "[" * join(json.(x), ",") * "]"
json(x::AbstractDict) = "{" * join([json(string(k)) * ":" * json(v) for (k, v) in x], ",") * "}"
json(x::Nothing) = "null"
json(x::SubString) = json(String(x))

main()
