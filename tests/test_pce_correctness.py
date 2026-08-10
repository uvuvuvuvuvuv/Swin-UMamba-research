from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "swin_umamba"

sys.path.insert(0, str(PKG))

from nnunetv2.training.loss.robust_ce_loss import (
    RobustCrossEntropyLoss,
)


def main():

    torch.manual_seed(3407)

    logits1 = torch.randn(
        2, 3, 4, 5,
        dtype=torch.float64,
        requires_grad=True,
    )

    target = torch.randint(
        0,
        3,
        (2, 1, 4, 5),
        dtype=torch.long,
    )

    # Explicit ignored pixels.
    target[0, 0, 0, 0] = 255
    target[0, 0, 1, 2] = 255
    target[1, 0, 3, 4] = 255

    # ---------------------------------------
    # Implementation used by Student
    # ---------------------------------------
    ce = RobustCrossEntropyLoss(
        ignore_index=255,
    )

    loss_impl = ce(
        logits1,
        target[:, 0],
    )

    loss_impl.backward()

    grad_impl = logits1.grad.detach().clone()

    # ---------------------------------------
    # Manual valid-pixel CE
    # ---------------------------------------
    logits2 = logits1.detach().clone()
    logits2.requires_grad_(True)

    flat_logits = (
        logits2
        .permute(0, 2, 3, 1)
        .reshape(-1, logits2.shape[1])
    )

    flat_target = target[:, 0].reshape(-1)

    valid = flat_target != 255

    loss_manual = F.cross_entropy(
        flat_logits[valid],
        flat_target[valid],
        reduction="mean",
    )

    loss_manual.backward()

    grad_manual = logits2.grad.detach().clone()

    # ---------------------------------------
    # Tests
    # ---------------------------------------
    torch.testing.assert_close(
        loss_impl,
        loss_manual,
        rtol=1e-10,
        atol=1e-12,
    )

    torch.testing.assert_close(
        grad_impl,
        grad_manual,
        rtol=1e-10,
        atol=1e-12,
    )

    ignored = (target[:, 0] == 255)

    ignored_grad = (
        grad_impl
        .permute(0, 2, 3, 1)[ignored]
    )

    assert torch.count_nonzero(ignored_grad) == 0

    print("[PASS] PCE loss == manual valid-pixel CE")
    print("[PASS] PCE gradient == manual gradient")
    print("[PASS] ignored-pixel gradient == 0")
    print(f"loss={loss_impl.item():.12f}")


if __name__ == "__main__":
    main()
