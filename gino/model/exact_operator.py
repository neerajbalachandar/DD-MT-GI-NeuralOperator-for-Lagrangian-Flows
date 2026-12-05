"""Exact-operator baseline with the same time stepper as VortexGINO.

``ExactVortexOperator`` has the interface that ``scripts/evaluate_vortex.py`` uses (encode, decode,
step, substeps, box_half, frame_center, gamma_dynamics) but evaluates the exact regularised
(Winckelmans) Biot-Savart velocity and gradient by direct summation.  ``step`` is inherited
unchanged from :class:`VortexGINO`: the same coupled RK4 substeps, the same number and placement of
corrected-Pedrizzetti relaxations (with the same approximation), dGamma/dt = J^T Gamma (transposed
scheme) and no learned residual.  Its rollout error is therefore the time-discretisation floor of the
hybrid scheme; the difference to the learned model is the error due to learning the operator.
"""
from __future__ import annotations

import torch
from torch import nn

from gino.data.vortex_raw import winckelmans_velocity_jacobian
from gino.model.vortex_operator import VortexGINO, circulation_centroid


class ExactVortexOperator(VortexGINO):
    def __init__(self, cfg: dict, dt_ref: float, chunk: int = 2048):  # noqa: D401 - no FNO is built
        nn.Module.__init__(self)
        self.cfg = dict(cfg)
        self.box_half = [float(v) for v in cfg.get("box_half_extent", [2.8, 2.8, 3.3])]
        self.res = [int(v) for v in cfg.get("latent_resolution", [24, 24, 28])]
        self.frame = str(cfg.get("frame", "comoving"))
        self.absolute_center = [float(v) for v in cfg.get("absolute_center", [0.0, 0.0, 5.5])]
        self.substeps = int(cfg.get("substeps", 2))
        self.relaxation = dict(cfg.get("relaxation", {}) or {})
        self.conservation = dict(cfg.get("conservation", {}) or {})
        self.gamma_dynamics = "stretching"          # dGamma/dt = J^T Gamma (FLOWVPM transposed scheme)
        self.residual_enabled = False
        self.use_near = False
        self.chunk = int(chunk)
        self.register_buffer("dt_ref", torch.tensor(float(dt_ref)))

    @classmethod
    def from_model(cls, model: VortexGINO, **overrides) -> "ExactVortexOperator":
        """Exact operator with the stepper settings (substeps, relaxation, dt_ref, box) of ``model``."""
        cfg = dict(model.cfg)
        cfg.update(overrides)
        dev = model.dt_ref.device
        return cls(cfg, float(model.dt_ref)).to(dev)

    def encode(self, x, gamma, sigma):
        return {"center": self.frame_center(x, gamma), "x": x, "gamma": gamma, "sigma": sigma}

    def decode(self, enc, q, need_gradient=True, pairs=None, return_features=False):
        u, J = winckelmans_velocity_jacobian(q, enc["x"], enc["gamma"], enc["sigma"], chunk=self.chunk)
        if return_features:
            return u, J, None
        return u, J

    def gamma_rate(self, h, gamma):  # pragma: no cover - the exact operator integrates J^T Gamma
        raise RuntimeError("ExactVortexOperator has no learned circulation-rate head")

    def frame_center(self, x, gamma):
        if self.frame == "absolute":
            return torch.tensor(self.absolute_center, device=x.device, dtype=x.dtype)
        return circulation_centroid(x, gamma)
