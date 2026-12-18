"""AdamW on the genotype, with gradients back-propagated through the frozen
sampler and the (differentiable) reward models."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from ..registry import OPTIMIZERS
from .base import GradientOptimizer


@OPTIMIZERS.register("adamw", "adam")
class AdamW(GradientOptimizer):
    """Each step = one differentiable evaluation of the current point.

    ``weight_decay`` pulls the genotype towards 0, i.e. towards the original
    prompt embedding (a natural regulariser here). ``init_std`` optionally
    starts from a random perturbation of x0.
    """

    param_names = ("lr", "betas", "weight_decay", "eps", "grad_clip", "init_std")

    def __init__(self, dim, x0=None, seed=0, lr=0.05, betas=(0.9, 0.999), weight_decay=0.0, eps=1e-8,
                 grad_clip=None, init_std=0.0, **kw):
        super().__init__(dim, x0, seed, **kw)
        start = self.x0 + float(init_std) * self.rng.standard_normal(self.dim)
        self.param = torch.nn.Parameter(torch.tensor(start, dtype=torch.float32))
        self.opt = torch.optim.AdamW([self.param], lr=float(lr), betas=tuple(betas), eps=float(eps),
                                     weight_decay=float(weight_decay))
        self.grad_clip = grad_clip
        self.popsize = 1
        self.last_grad_norm = float("nan")
        self.loss_scale = 1.0

    def to(self, device) -> "AdamW":
        if self.param.device != torch.device(device):
            with torch.no_grad():
                self.param.data = self.param.data.to(device)
            for state in self.opt.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v) and k != "step":
                        state[k] = v.to(device)
        return self

    def current(self) -> torch.Tensor:
        """The point to evaluate (1, d), requires grad."""
        return self.param[None]

    def step(self, fitness: torch.Tensor, loss_scale: float = 1.0) -> None:
        """Ascend ``fitness`` (scalar tensor attached to ``current()``).

        ``loss_scale`` (a power of two, at most 1) scales the loss before the backward pass and the
        gradient back after it, so the step is the same; it only keeps a float16 backward pass from
        overflowing (the runner's gradient rescue, eigo 3.1). 1.0 is the plain step.
        """
        x = self.param.detach().cpu().numpy().astype(np.float64)[None]
        f = float(fitness.detach())
        self.opt.zero_grad(set_to_none=True)
        if loss_scale == 1.0:
            (-fitness).backward()
        else:
            (-fitness * float(loss_scale)).backward()
        if self.param.grad is None or not torch.isfinite(self.param.grad).all():
            # leave the parameter and the Adam moments untouched: the runner retries with a smaller
            # loss scale, and if none works ends this prompt's run with the best point found so far
            # (stop_reason "non_finite_gradient")
            self.last_grad_norm = float("nan")
            self.loss_scale = float("nan")
            self.opt.zero_grad(set_to_none=True)
            raise FloatingPointError("Non-finite or missing gradient; is every objective differentiable?")
        if loss_scale != 1.0:
            self.param.grad.div_(float(loss_scale))  # exact: a power of two
        self.loss_scale = float(loss_scale)
        if self.grad_clip:
            self.last_grad_norm = float(torch.nn.utils.clip_grad_norm_([self.param], float(self.grad_clip)))
        else:
            self.last_grad_norm = float(self.param.grad.norm())
        self.opt.step()
        self._track(x, np.array([f]))

    @property
    def center(self):
        return self.param.detach().cpu().numpy().astype(np.float64)

    def info(self):
        return {"grad_norm": self.last_grad_norm, "lr": self.opt.param_groups[0]["lr"], "loss_scale": self.loss_scale}

    def state_dict(self) -> Dict[str, Any]:
        state = {k: v for k, v in self.__dict__.items() if k not in ("param", "opt")}
        state = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}
        state["param"] = self.param.detach().cpu().clone()
        state["opt"] = self.opt.state_dict()
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        state = dict(state)
        param, opt = state.pop("param"), state.pop("opt")
        self.__dict__.update(state)
        device = self.param.device
        with torch.no_grad():
            self.param.data = param.to(device)
        self.opt.load_state_dict(opt)
