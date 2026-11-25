"""The README's penalty example must run and agree with a dense reference."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch

README = Path(__file__).resolve().parents[2] / "README.md"


def test_readme_penalty_example_runs_and_matches_a_dense_reference() -> None:
    blocks = re.findall(
        r"~~~python\n(.*?)\n~~~", README.read_text(encoding="utf-8"), flags=re.S
    )
    assert len(blocks) == 1, "expected exactly one Python example in the README"
    torch.manual_seed(0)
    namespace: dict = {}
    exec(compile(blocks[0], str(README), "exec"), namespace)
    lora_a, lora_b, penalty = (namespace[n] for n in ("lora_a", "lora_b", "penalty"))

    # Dense float64 reference from the singular values of the update itself:
    # q_i = s_i^2 / sum_j s_j^2 and -H2(q) = log(sum_i q_i^2). The entropy does
    # not depend on the scaling factor.
    update = lora_b.detach().double() @ lora_a.detach().double()
    energy = torch.linalg.svdvals(update) ** 2
    q = energy / energy.sum()
    expected = math.log(float((q**2).sum()))

    assert float(penalty) == pytest.approx(expected, rel=1e-4, abs=1e-5)
    rank = lora_a.shape[0]
    assert -math.log(rank) - 1e-6 <= float(penalty) <= 1e-6
    for factor in (lora_a, lora_b):
        assert factor.grad is not None and torch.isfinite(factor.grad).all()
