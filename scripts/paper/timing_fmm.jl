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
# (d) HEADLINE, one saved frame = evolve over one saved interval AND reconstruct the field, exactly as the data
#     generation does it: SOLVER_STEPS (= save_every_steps = 4) calls of vpm.nextstep(pf, dt; relax=true)
#     (low-storage RK3 = 3 UJ_fmm calls + corrected-Pedrizzetti relaxation with 1 fresh UJ_fmm call each,
#     nsteps_relax = 1), then the n^3 grid evaluated through probe particles in one UJ_fmm call.
#     Swept over N at FRAME_GRID and over GRIDS at N = FIELD_PARTICLES; compared with timing.py's "frame".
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
const FRAME_GRID = parse(Int, get(ENV, "FRAME_GRID", "64"))
const SOLVER_STEPS = parse(Int, get(ENV, "SOLVER_STEPS", "4"))
const DT_FRAME = parse(Float64, get(ENV, "DT_FRAME", "0.0129"))      # saved interval (model dt_ref)
const PARTS = split(get(ENV, "PARTS", "operator field frame"))

# UJ used inside vpm.nextstep: FMM auto-tuning on during warm-up, frozen for the timed calls
const AUTOTUNE = Ref(true)
uj_frame(pf; kw...) = vpm.UJ_fmm(pf; kw..., autotune=AUTOTUNE[])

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

"Probe particles on an n^3 grid spanning the rings (utilities_fluiddomain.jl: f_Gamma = 1e-2, f_sigma = 0.5)."
function add_probes!(pf, n, N, sigma)
    Gmin = minimum(sqrt(sum(abs2, pf.particles[vpm.GAMMA_INDEX, i])) for i in 1:N)
    xs = range(-2.5, 2.5; length=n); zs = range(-2.0, 3.0; length=n)
    for x in xs, y in xs, z in zs
        vpm.add_particle(pf, (x, y, z), (1e-2Gmin, 1e-2Gmin, 1e-2Gmin), 0.5 * sigma)
    end
    return pf
end

"One saved frame: SOLVER_STEPS FLOWVPM steps with relaxation, then the field through the probe field pp
(its first N slots receive the evolved particles)."
function frame!(pf, pp, N, dt)
    for _ in 1:SOLVER_STEPS
        vpm.nextstep(pf, dt; relax=true)
    end
    pp.particles[:, 1:N] .= view(pf.particles, :, 1:N)
    vpm.UJ_fmm(pp; autotune=AUTOTUNE[])
    return nothing
end

"Frame timing from the same initial state every call (state reset outside the timed region)."
function bench_frame(pf, pp, N; warmup=2, reps=5)
    P0 = copy(pf.particles[:, 1:N]); dt = DT_FRAME / SOLVER_STEPS
    reset!() = (pf.particles[:, 1:N] .= P0; pf.t = 0.0)
    AUTOTUNE[] = true
    for _ in 1:warmup; reset!(); frame!(pf, pp, N, dt); end
    AUTOTUNE[] = false
    ts = Float64[]
    for _ in 1:reps
        reset!()
        push!(ts, @elapsed frame!(pf, pp, N, dt))
    end
    AUTOTUNE[] = true
    return median(ts), ts
end

frame_field(maxp) = vpm.ParticleField(maxp; formulation=vpm.cVPM, SFS=vpm.noSFS,
    relaxation=vpm.correctedpedrizzetti, kernel=vpm.winckelmans, viscous=vpm.Inviscid(),
    transposed=true, integration=vpm.rungekutta3, UJ=uj_frame, fmm=generation_fmm())

function frame_case(N, sig, n, rng)
    pf = ring_pair!(frame_field(N), N, sig, rng)
    pp = new_field(N + n^3)
    for i in 1:N
        vpm.add_particle(pp, Tuple(pf.particles[vpm.X_INDEX, i]), Tuple(pf.particles[vpm.GAMMA_INDEX, i]), sig)
    end
    add_probes!(pp, n, N, sig)
    return pf, pp
end

function frame_series(name, sigma_of, rows)
    rng = MersenneTwister(0)
    for k in 0:KMAX
        N = 1440 * 2^k
        sig = sigma_of(N)
        pf, pp = frame_case(N, sig, FRAME_GRID, rng)
        med, ts = bench_frame(pf, pp, N)
        push!(rows, Dict("series" => name, "N" => N, "n" => FRAME_GRID, "M" => FRAME_GRID^3, "sigma" => sig,
                         "median_s" => med, "times_s" => ts))
        @printf("[R6-FMM] frame %-20s N=%8d  grid %d^3  %10.2f ms\n", name, N, FRAME_GRID, 1e3 * med); flush(stdout)
        med > MAX_SECONDS && (println("[R6-FMM] frame $name: stopping (> $(MAX_SECONDS)s per frame)"); break)
    end
end

function frame_grid_series(rows)
    for n in GRIDS
        pf, pp = frame_case(NFIELD, 0.1, n, MersenneTwister(1))
        med, ts = bench_frame(pf, pp, NFIELD)
        push!(rows, Dict("series" => "fmm", "N" => NFIELD, "n" => n, "M" => n^3, "median_s" => med, "times_s" => ts))
        @printf("[R6-FMM] frame fmm N=%d  grid %d^3  %8.3f s\n", NFIELD, n, med); flush(stdout)
    end
end

function main()
    println("[R6-FMM] FLOWVPM FMM timing, $(Threads.nthreads()) Julia threads, CPU: $(Sys.cpu_info()[1].model)")
    rows, acc, field, frame, frame_grid = Dict[], Dict[], Dict[], Dict[], Dict[]
    if "operator" in PARTS
        series("fmm_fixed_sigma", N -> 0.1, rows, acc)
        series("fmm_overlap_preserving", N -> 0.1 * (1440 / N)^(1 / 3), rows, acc)
    end
    "field" in PARTS && field_series(field)
    if "frame" in PARTS
        frame_series("fmm_fixed_sigma", N -> 0.1, frame)
        frame_series("fmm_overlap_preserving", N -> 0.1 * (1440 / N)^(1 / 3), frame)
        frame_grid_series(frame_grid)
    end
    meta = Dict("solver" => "FLOWVPM UJ_fmm (FastMultipole), cVPM, Winckelmans kernel",
                "fmm" => "p=6, ncrit=60, theta=0.3, shrink_recenter, autotune p/ncrit on, rho/sigma=1",
                "threads" => Threads.nthreads(), "cpu" => strip(Sys.cpu_info()[1].model),
                "ncores" => length(Sys.cpu_info()), "julia" => string(VERSION),
                "hostname" => gethostname(), "date" => string(now()),
                "warmup" => WARMUP, "reps" => 5, "statistic" => "median",
                "frame" => Dict("dt" => DT_FRAME, "solver_steps" => SOLVER_STEPS, "relax_every_step" => true,
                                "UJ_fmm_calls_per_frame" => 4 * SOLVER_STEPS + 1, "frame_grid" => FRAME_GRID,
                                "warmup" => 2))
    mkpath(dirname(OUT))
    open(OUT, "w") do io
        print(io, json(Dict("meta" => meta, "particles" => rows, "accuracy" => acc, "field" => field,
                            "frame" => frame, "frame_grid" => frame_grid)))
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
