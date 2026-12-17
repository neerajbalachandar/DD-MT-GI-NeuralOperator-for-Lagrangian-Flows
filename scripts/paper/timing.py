"""R6: cost of the learned operator versus direct Winckelmans summation on one GPU.

    python scripts/paper/timing.py --checkpoint $CKPT --out $PAPER/measurements/timing.json

(a) one evaluation of (u, grad u) at all N particles of a synthetic coaxial ring pair, N = 1440 * 2^k:
      model, fixed core sigma = 0.1 (near-field cutoff 0.3 = 3 sigma; neighbours per particle grow with N)
      model, overlap-preserving refinement sigma = 0.1 (1440/N)^(1/3), cutoff 3 sigma (constant neighbours)
      direct O(N^2) summation of the exact regularised Biot-Savart u and J
(b) field reconstruction (u and grad u on an M = n^3 grid around the rings) at N = 5760: model vs direct.
(c) HEADLINE, one saved frame = evolve the particles over one saved interval dt AND reconstruct (u, grad u) on
    an n^3 grid, i.e. the work every method does per output frame:
      model : model.step (2 coupled RK4 substeps = 8 encode/decode, relaxation, residual) + grid decode from
              the step's encoding
      direct: FLOWVPM's own scheme with exact summation: 4 solver steps per saved interval (save_every_steps),
              each low-storage RK3 (3 evaluations) + corrected-Pedrizzetti relaxation (1 fresh evaluation,
              nsteps_relax = 1) = 16 evaluations at the particles, + 1 evaluation at the grid nodes
    swept over N at a fixed --frame-grid, and over the grid at N = --field-particles.
    (a) and (b) are the per-evaluation breakdown of (c).  The FMM counterpart is scripts/paper/timing_fmm.jl.

Each point: CUDA synchronisation, 2 warm-up calls, median of 5 timed calls.  The near-field neighbour
search uses the cell list (identical pairs to the default search).  A series stops after the first point
that takes longer than --max-seconds or runs out of memory (recorded as such).  The model is only timed
here; its predictions for the synthetic states are not used.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import torch  # noqa: E402

import gino.model.vortex_operator as vo  # noqa: E402
from gino.data.vortex_raw import winckelmans_velocity_jacobian  # noqa: E402


def ring_pair(N, sigma, gen, device, R=1.0, sep=1.0, gamma_ring=10.0, core=0.1):
    """N particles uniformly in two coaxial tori (radius R, FIXED physical core radius ``core``, rings at
    z = 0 and z = sep) with smoothing radius ``sigma``.  Refinement keeps the geometry: the particle
    spacing h ~ N^(-1/3) shrinks, and overlap-preserving refinement shrinks sigma with h."""
    n = N // 2
    xs, gs = [], []
    for z0 in (0.0, sep):
        th = torch.rand(n, generator=gen) * 2 * math.pi
        rho = core * torch.sqrt(torch.rand(n, generator=gen))
        ph = torch.rand(n, generator=gen) * 2 * math.pi
        rr = R + rho * torch.cos(ph)
        x = torch.stack((rr * torch.cos(th), rr * torch.sin(th), z0 + rho * torch.sin(ph)), -1)
        t = torch.stack((-torch.sin(th), torch.cos(th), torch.zeros_like(th)), -1)
        xs.append(x)
        gs.append(gamma_ring * 2 * math.pi * R / n * t)
    x = torch.cat(xs).to(device)
    g = torch.cat(gs).to(device)
    return x, g, torch.full((len(x),), float(sigma), device=device)


def bench(fn, device, warmup=2, reps=5):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for _ in range(warmup):
        fn(); sync()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


@torch.no_grad()
def plan_chunk(model, x, q, max_pairs=20_000_000, cap=131_072):
    """Query chunk that keeps the near-field pair list below ~max_pairs (planned outside the timing)."""
    if not model.use_near:
        return min(len(q), cap)
    n_probe = min(len(q), 2048)
    idx = torch.randperm(len(q), device=q.device)[:n_probe]
    qi, _ = vo.radius_pairs(q[idx], x, model.near.cutoff)
    per_q = max(1.0, len(qi) / n_probe)
    return int(max(256, min(len(q), cap, max_pairs / per_q)))


@torch.no_grad()
def model_eval(model, x, g, s, q, chunk):
    """encode once, decode u and J at q in query chunks (bounded near-field memory)."""
    enc = model.encode(x, g, s)
    for a in range(0, len(q), chunk):
        model.decode(enc, q[a:a + chunk])


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack((torch.stack((z, -v[..., 2], v[..., 1]), -1),
                        torch.stack((v[..., 2], z, -v[..., 0]), -1),
                        torch.stack((-v[..., 1], v[..., 0], z), -1)), -2)


@torch.no_grad()
def direct_uj(q, x, g, s, max_elems=50_000_000):
    """Exact Winckelmans u and J by direct summation, written as matmuls (only [Q, N] scalars in memory).

    With r = q - x_p:  sum_p f (r x G_p) = q x (f G) - f (x x G);  J = -1/(4 pi)[skew-part + 2 sum_p f' (r x G_p) r^T]
    where sum_p f' (r x G)_i r_j = (q x A) q^T - [q]_x C - B q^T + D, A = f' G, B = f' (x x G), C = f' (G x^T),
    D = f' ((x x G) x^T).  Same result as gino.data.vortex_raw.winckelmans_velocity_jacobian.
    """
    xg = torch.cross(x, g, dim=-1)
    rhs_f = torch.cat((g, xg), -1)                                          # [N, 6]
    rhs_fp = torch.cat((g, xg, (g.unsqueeze(-1) * x.unsqueeze(-2)).reshape(-1, 9),
                        (xg.unsqueeze(-1) * x.unsqueeze(-2)).reshape(-1, 9)), -1)   # [N, 24]
    s2 = (s * s).unsqueeze(0)
    x2 = (x * x).sum(-1).unsqueeze(0)
    chunk = int(max(16, min(len(q), max_elems // max(1, len(x)))))
    us, Js = [], []
    for a in range(0, len(q), chunk):
        qq = q[a:a + chunk]
        r2 = ((qq * qq).sum(-1, keepdim=True) + x2 - 2.0 * qq @ x.t()).clamp_min(0.0)
        d = r2 + s2
        f = (r2 + 2.5 * s2) * d.pow(-2.5)
        fp = d.pow(-2.5) - 2.5 * (r2 + 2.5 * s2) * d.pow(-3.5)
        F = f @ rhs_f
        P = fp @ rhs_fp
        fG, fxG = F[:, :3], F[:, 3:]
        A, B, Cm, D = P[:, :3], P[:, 3:6], P[:, 6:15].view(-1, 3, 3), P[:, 15:].view(-1, 3, 3)
        u = torch.cross(qq, fG, dim=-1) - fxG
        second = (torch.cross(qq, A, dim=-1).unsqueeze(-1) * qq.unsqueeze(-2)) - _skew(qq) @ Cm \
            - B.unsqueeze(-1) * qq.unsqueeze(-2) + D
        J = -_skew(fG) + 2.0 * second             # eps_ijl (f G)_l = -[fG]_x
        us.append(-u / (4.0 * math.pi))
        Js.append(-J / (4.0 * math.pi))
    return torch.cat(us), torch.cat(Js)


@torch.no_grad()
def direct_eval(x, g, s, q):
    direct_uj(q, x, g, s)


RK3 = ((0.0, 1.0 / 3.0), (-5.0 / 9.0, 15.0 / 16.0), (-153.0 / 128.0, 8.0 / 15.0))   # FLOWVPM rungekutta3


def chunked_decode(model, chunk):
    """Bound the near-field pair list of every decode inside model.step by decoding the particles in query
    chunks (identical results, planned outside the timing)."""
    orig = type(model).decode.__get__(model)

    def decode(enc, q, need_gradient=True, pairs=None, return_features=False):
        if pairs is not None or len(q) <= chunk:
            return orig(enc, q, need_gradient, pairs, return_features)
        outs = [orig(enc, q[a:a + chunk], need_gradient, None, return_features) for a in range(0, len(q), chunk)]
        return tuple(torch.cat(o) for o in zip(*outs))
    model.decode = decode


@torch.no_grad()
def model_frame(model, x, g, s, q, dt, chunk_p, chunk_q):
    """One saved frame: advance the particles by dt and decode (u, J) on the grid nodes q."""
    chunked_decode(model, chunk_p)
    _, _, aux = model.step(x, g, s, dt)
    model.__dict__.pop("decode", None)   # grid decode uses its own chunk_q (the particle chunk would split
    enc = aux["encoding"]                # the M grid nodes into M/N pieces and add a ~1/N overhead)
    for a in range(0, len(q), chunk_q):
        model.decode(enc, q[a:a + chunk_q])


@torch.no_grad()
def direct_frame(model, x, g, s, q, dt, solver_steps):
    """One saved frame with FLOWVPM's scheme and exact summation: ``solver_steps`` low-storage RK3 steps of
    dx/dt = u, dG/dt = J^T G, each followed by relaxation with a fresh evaluation, then the grid field."""
    h = dt / solver_steps
    for _ in range(solver_steps):
        mu = torch.zeros_like(x)
        mg = torch.zeros_like(g)
        for a, b in RK3:
            u, J = direct_uj(x, x, g, s)
            mu = a * mu + h * u
            mg = a * mg + h * torch.einsum("nji,nj->ni", J, g)
            x = x + b * mu
            g = g + b * mg
        _, J = direct_uj(x, x, g, s)
        g = model.relax(g, J, s)
    direct_uj(q, x, g, s)


def grid_nodes(n, device):
    ax = [torch.linspace(-2.5, 2.5, n, device=device)] * 2 + [torch.linspace(-2.0, 3.0, n, device=device)]
    return torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def run_series(name, sizes, make, fn, device, max_seconds, rows, key="N", extra=None):
    for N in sizes:
        try:
            args = make(N)
            med, ts = bench(lambda: fn(*args), device)
            rows.append({"series": name, key: N, "median_s": med, "times_s": ts, **(extra or {})})
            print(f"[R6] {name:24s} {key}={N:>8d}  {med * 1e3:10.2f} ms", flush=True)
            del args
        except torch.cuda.OutOfMemoryError:
            rows.append({"series": name, key: N, "median_s": None, "status": "out of memory", **(extra or {})})
            print(f"[R6] {name:24s} {key}={N:>8d}  out of memory", flush=True)
            torch.cuda.empty_cache()
            break
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if med > max_seconds:
            print(f"[R6] {name}: stopping (> {max_seconds}s per call)")
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmax", type=int, default=8, help="N = 1440 * 2^k, k = 0..kmax (8 -> 368640)")
    ap.add_argument("--grids", nargs="+", type=int, default=[32, 64, 96, 128])
    ap.add_argument("--field-particles", type=int, default=5760)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--parts", nargs="+", default=["operator", "field", "frame"],
                    choices=["operator", "field", "frame"], help="(a) operator, (b) field, (c) frame")
    ap.add_argument("--frame-grid", type=int, default=64, help="grid n (M = n^3) of the frame-vs-N sweep")
    ap.add_argument("--solver-steps", type=int, default=4,
                    help="FLOWVPM solver steps per saved interval (save_every_steps of the data)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    vo.set_pair_search("cell")
    model, ck = C.load_operator(args.checkpoint, dev, "model")
    base_cut = float(model.near.cutoff) if model.use_near else 0.3
    sizes = [1440 * 2 ** k for k in range(args.kmax + 1)]
    gen = torch.Generator().manual_seed(0)
    rows = []

    def make_fixed(N):
        x, g, s = ring_pair(N, 0.1, gen, dev)
        if model.use_near:
            model.near.cutoff = base_cut
        return x, g, s

    def make_overlap(N):
        sig = 0.1 * (1440.0 / N) ** (1.0 / 3.0)
        x, g, s = ring_pair(N, sig, gen, dev)
        if model.use_near:
            model.near.cutoff = 3.0 * sig
        return x, g, s

    def with_chunk(make):
        def f(N):
            x, g, s = make(N)
            return x, g, s, plan_chunk(model, x, x)
        return f

    if "operator" in args.parts:
        run_series("model_fixed_sigma", sizes, with_chunk(make_fixed),
                   lambda x, g, s, c: model_eval(model, x, g, s, x, c), dev, args.max_seconds, rows)
        run_series("model_overlap_preserving", sizes, with_chunk(make_overlap),
                   lambda x, g, s, c: model_eval(model, x, g, s, x, c), dev, args.max_seconds, rows)
        run_series("direct", sizes, lambda N: (*make_fixed(N), None),
                   lambda x, g, s, _: direct_eval(x, g, s, x), dev, args.max_seconds, rows)
    if model.use_near:
        model.near.cutoff = base_cut

    # (c) one saved frame: evolve over dt + field on the grid (the headline comparison)
    dt = float(model.dt_ref)
    frame, frame_grid = [], []
    if "frame" in args.parts:
        qf = grid_nodes(args.frame_grid, dev)
        fx = {"n": args.frame_grid, "M": args.frame_grid ** 3}

        def frame_make(make):
            def f(N):
                x, g, s = make(N)
                return x, g, s, plan_chunk(model, x, x), plan_chunk(model, x, qf)
            return f
        run_series("model_fixed_sigma", sizes, frame_make(make_fixed),
                   lambda x, g, s, cp, cq: model_frame(model, x, g, s, qf, dt, cp, cq),
                   dev, args.max_seconds, frame, extra=fx)
        run_series("model_overlap_preserving", sizes, frame_make(make_overlap),
                   lambda x, g, s, cp, cq: model_frame(model, x, g, s, qf, dt, cp, cq),
                   dev, args.max_seconds, frame, extra=fx)
        run_series("direct", sizes, make_fixed,
                   lambda x, g, s: direct_frame(model, x, g, s, qf, dt, args.solver_steps),
                   dev, args.max_seconds, frame, extra=fx)
        if model.use_near:
            model.near.cutoff = base_cut
        del qf
        xg, gg, sg = ring_pair(args.field_particles, 0.1, gen, dev)
        fx = {"N": args.field_particles}
        qs = {}

        def grid_make(n):
            qs["q"] = grid_nodes(n, dev)
            return (plan_chunk(model, xg, xg), plan_chunk(model, xg, qs["q"]))
        run_series("model", args.grids, grid_make,
                   lambda cp, cq: model_frame(model, xg, gg, sg, qs["q"], dt, cp, cq),
                   dev, 1e30, frame_grid, key="n", extra=fx)
        run_series("direct", args.grids, lambda n: (qs.__setitem__("q", grid_nodes(n, dev)),),
                   lambda _: direct_frame(model, xg, gg, sg, qs["q"], dt, args.solver_steps),
                   dev, 1e30, frame_grid, key="n", extra=fx)
        for r in frame_grid:
            r["M"] = r["n"] ** 3
        model.__dict__.pop("decode", None)          # restore the unchunked method

    # (b) field reconstruction at N = field_particles on n^3 grids spanning the rings
    x, g, s = ring_pair(args.field_particles, 0.1, gen, dev)
    field = []
    for n in (args.grids if "field" in args.parts else []):
        q = grid_nodes(n, dev)
        ch = plan_chunk(model, x, q)
        for name, fn in (("model", lambda: model_eval(model, x, g, s, q, ch)),
                         ("direct", lambda: direct_eval(x, g, s, q))):
            try:
                med, ts = bench(fn, dev)
                field.append({"series": name, "M": n ** 3, "n": n, "N": args.field_particles,
                              "median_s": med, "times_s": ts})
                print(f"[R6] field {name:6s} M={n}^3  {med:8.3f} s", flush=True)
            except torch.cuda.OutOfMemoryError:
                field.append({"series": name, "M": n ** 3, "n": n, "median_s": None, "status": "out of memory"})
                torch.cuda.empty_cache()
        del q
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    n_params = sum(p.numel() for p in model.parameters())
    out = Path(args.out)
    # parts not run this time are kept from an existing file measured on the same GPU and checkpoint
    if out.exists() and set(args.parts) != {"operator", "field", "frame"}:
        old = json.loads(out.read_text())
        om = old.get("meta", {})
        if om.get("gpu") == gpu and om.get("checkpoint") == str(args.checkpoint):
            if "operator" not in args.parts:
                rows = old.get("particles", [])
            if "field" not in args.parts:
                field = old.get("field", [])
            if "frame" not in args.parts:
                frame, frame_grid = old.get("frame", []), old.get("frame_grid", [])
            print(f"[R6] kept parts {sorted({'operator', 'field', 'frame'} - set(args.parts))} from {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"gpu": gpu, "torch": torch.__version__, "checkpoint": str(args.checkpoint),
                                        "n_parameters": n_params, "pair_search": "cell",
                                        "warmup": 2, "reps": 5, "statistic": "median",
                                        "frame": {"dt": dt, "model_substeps": int(model.substeps),
                                                  "direct_solver_steps": args.solver_steps,
                                                  "direct_evaluations_per_frame": 4 * args.solver_steps + 1,
                                                  "frame_grid": args.frame_grid}},
                               "particles": rows, "field": field, "frame": frame, "frame_grid": frame_grid},
                              indent=1))
    print(f"[R6] wrote {out}  (GPU {gpu}, {n_params} parameters)")


if __name__ == "__main__":
    main()
