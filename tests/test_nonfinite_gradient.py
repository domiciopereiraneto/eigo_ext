"""A non-finite gradient is retried with a smaller loss scale (eigo 3.1); if that does not help it ends
the run of that prompt with what it found, and the batch goes on (eigo 3.0)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from eigo.config import config_from_dict
from eigo.experiment import run_batch, run_prompt
from eigo.experiment.batch import is_complete
from eigo.experiment.runner import GRADIENT_RESCUE_HALVINGS
from eigo.objectives.base import Objective
from eigo.registry import OBJECTIVES

from conftest import toy_config_dict

if "toy_nan_grad" not in OBJECTIVES:

    @OBJECTIVES.register("toy_nan_grad")
    class ToyNanGrad(Objective):
        """Brightness with a finite value but a NaN gradient: d sqrt(z)/dz is inf at z = 0, and z
        itself has a zero gradient w.r.t. the image (inf * 0)."""

        type = "toy_nan_grad"
        default_range = (0.0, 1.0)

        def _score(self, images, prompt):
            zero = (images - images.detach()).abs().sum(dim=(1, 2, 3))
            return images.mean(dim=(1, 2, 3)) + torch.sqrt(zero)

    @OBJECTIVES.register("toy_half_overflow")
    class ToyHalfOverflow(Objective):
        """Brightness x 2^20 through a float16 cast: the value is finite, but the gradient that reaches
        the float16 tensor is 2^20 x weight / seeds > 65504, so it overflows unless the loss is scaled
        down. Powers of two keep the scaled gradient exact."""

        type = "toy_half_overflow"
        default_range = (0.0, 2.0 ** 20)
        half = True

        def _score(self, images, prompt):
            z = images.mean(dim=(1, 2, 3))
            return (z.half() if self.half else z).float() * 2.0 ** 20

    @OBJECTIVES.register("toy_float_twin")
    class ToyFloatTwin(ToyHalfOverflow):
        """The same objective without the float16 cast (same gradient, no overflow)."""

        type = "toy_float_twin"
        half = False


def test_nan_gradient_ends_the_prompt_and_keeps_the_evaluated_point(tmp_path):
    data = toy_config_dict(tmp_path, optimizer="adamw", params={"lr": 0.1})
    data["objectives"]["items"] = [{"type": "toy_nan_grad", "weight": 1.0}]
    data["objectives"]["normalization"] = "none"  # no calibration: the config (and fingerprint) stays as given
    cfg = config_from_dict(data)
    out = tmp_path / "r"
    s = run_prompt(cfg, "a cat", out)
    assert s["stop_reason"] == "non_finite_gradient"
    # the point whose update failed was rendered and scored: it counts, and it is the best found
    assert s["evaluations"] == 1 and s["generations"] == 1
    assert np.isfinite(s["best"]["fitness"]) and s["best"]["evaluation"] == 1
    assert len(pd.read_csv(out / "history.csv")) == 2  # baseline + that step
    for f in ("best.png", "best_genotype.npy", "best_embeddings.pt", "summary.json", "checkpoint.pt"):
        assert (out / f).exists(), f
    assert is_complete(out, cfg)  # a re-run of the batch skips it


def test_batch_goes_on_after_a_non_finite_gradient(toy_cfg, tmp_path, monkeypatch):
    from eigo.optimizers.adamw import AdamW

    real, calls = AdamW.step, {"n": 0}

    def flaky(self, fitness, loss_scale=1.0):
        calls["n"] += 1
        if 3 <= calls["n"] <= 3 + GRADIENT_RESCUE_HALVINGS:  # third step of the first prompt, and its rescues
            raise FloatingPointError("Non-finite or missing gradient")
        return real(self, fitness, loss_scale)

    monkeypatch.setattr(AdamW, "step", flaky)
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\na dog\n")
    cfg = toy_cfg(optimizer="adamw", params={"lr": 0.1})
    cfg.budget.max_evaluations = 6
    cfg.dataset.name, cfg.dataset.path = "file", str(prompts)
    batch = tmp_path / "b"
    summaries = run_batch(cfg, batch)
    assert [s["stop_reason"] for s in summaries] == ["non_finite_gradient", "max_evaluations"]
    assert [s["evaluations"] for s in summaries] == [3, 6]
    assert np.isfinite(summaries[0]["best"]["fitness"]) and summaries[0]["best"]["evaluation"] in (1, 2, 3)
    agg = json.loads((batch / "aggregate.json").read_text())
    assert agg["stop_reasons"] == {"non_finite_gradient": 1, "max_evaluations": 1}
    assert list(pd.read_csv(batch / "per_run.csv")["stop_reason"]) == ["non_finite_gradient", "max_evaluations"]
    assert "non_finite_gradient" in (batch / "report.md").read_text()
    # where the runs were made is recorded (wall-clock times only compare on the same GPU model)
    assert all(isinstance(s["machine"]["host"], str) and s["machine"]["gpu"] is None for s in summaries)  # CPU
    assert sum(agg["machines"].values()) == 2 and "Machines:" in (batch / "report.md").read_text()
    # nothing is repeated on a second call, and the early stop is still reported
    again = run_batch(cfg, batch)
    assert [s["evaluations"] for s in again] == [3, 6] and calls["n"] == 3 + GRADIENT_RESCUE_HALVINGS + 6


def _overflow_cfg(tmp_path, objective, max_evaluations=4):
    data = toy_config_dict(tmp_path, optimizer="adamw", params={"lr": 0.1}, max_evaluations=max_evaluations)
    data["objectives"]["items"] = [{"type": objective, "weight": 1.0}]
    data["objectives"]["normalization"] = "none"
    return config_from_dict(data)


def test_float16_overflow_is_rescued_with_the_same_steps(tmp_path):
    """Every gradient overflows in float16; scaled down and back, the steps are exactly those of the
    same objective in float32, and each point is still evaluated (and counted) once."""
    s = run_prompt(_overflow_cfg(tmp_path, "toy_half_overflow"), "a cat", tmp_path / "half")
    twin = run_prompt(_overflow_cfg(tmp_path, "toy_float_twin"), "a cat", tmp_path / "float")
    assert s["stop_reason"] == twin["stop_reason"] == "max_evaluations" and s["evaluations"] == 4
    assert len(s["gradient_rescues"]) == 4 and twin["gradient_rescues"] == []
    assert all(r["loss_scale"] < 1 for r in s["gradient_rescues"])
    np.testing.assert_array_equal(np.load(tmp_path / "half" / "final_center.npy"),
                                  np.load(tmp_path / "float" / "final_center.npy"))
    h = pd.read_csv(tmp_path / "half" / "history.csv")
    assert (h.loc[1:, "opt_loss_scale"] < 1).all() and np.isfinite(h.loc[1:, "opt_grad_norm"]).all()
    assert list(pd.read_csv(tmp_path / "half" / "evaluations.csv")["evaluation"]) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("fail_at", [0, 2])  # 0: the failed point is the best found (the baseline does not count)
def test_a_run_stopped_by_a_non_finite_gradient_is_redone_from_its_checkpoint(tmp_path, monkeypatch, fail_at):
    """A run stopped by a non-finite gradient (e.g. before the rescue existed), reopened by moving its
    summary.json away, redoes the failed step from the checkpoint and ends as a run that never failed."""
    from eigo.optimizers.adamw import AdamW

    cfg = _overflow_cfg(tmp_path, "toy_float_twin", max_evaluations=6)
    real = AdamW.step

    def fails_at_third_point(self, fitness, loss_scale=1.0):
        if self.generation == fail_at:  # after fail_at steps, the next gradient fails whatever the scale
            raise FloatingPointError("Non-finite or missing gradient")
        return real(self, fitness, loss_scale)

    monkeypatch.setattr(AdamW, "step", fails_at_third_point)
    out = tmp_path / "r"
    s = run_prompt(cfg, "a cat", out)
    assert s["stop_reason"] == "non_finite_gradient" and s["evaluations"] == fail_at + 1
    monkeypatch.setattr(AdamW, "step", real)

    (out / "summary.json").rename(out / "summary.non_finite.json")
    s = run_prompt(cfg, "a cat", out)
    clean = run_prompt(cfg, "a cat", tmp_path / "clean")
    assert s["stop_reason"] == "max_evaluations" and s["evaluations"] == 6 and s["generations"] == 6
    assert s["gradient_rescues"] == []
    np.testing.assert_array_equal(np.load(out / "final_center.npy"), np.load(tmp_path / "clean" / "final_center.npy"))
    assert s["best"] == clean["best"] and s["baseline"] == clean["baseline"]
    assert list(pd.read_csv(out / "evaluations.csv")["evaluation"]) == list(range(7))
    h = pd.read_csv(out / "history.csv")
    assert list(h["generation"]) == list(range(7)) and np.isfinite(h.loc[1:, "opt_grad_norm"]).all()
    assert (h["elapsed_s"].diff().iloc[1:] >= 0).all()
