import torch
from torch import nn

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
from nnunetv2.utilities.helpers import softmax_helper_dim1


IGNORE_LABEL = 255


def _dice_kwargs():
    return {
        "batch_dice": True,
        "smooth": 1e-5,
        "do_bg": False,
        "ddp": False,
    }


class MaskedDiceDenseCE(nn.Module):
    """
    Controlled CE ablation.

    Dice:
        identical valid-pixel masking to the PCE reference.

    CE:
        uncertain label 255 is mapped to background 0,
        then standard dense categorical CE is computed
        over every pixel.

    Therefore the only intended difference from the
    PCE reference is the CE treatment of label 255.
    """

    def __init__(self, ignore_label: int = 255, fill_label: int = 0):
        super().__init__()

        self.ignore_label = int(ignore_label)
        self.fill_label = int(fill_label)

        self.dc = MemoryEfficientSoftDiceLoss(
            apply_nonlin=softmax_helper_dim1,
            **_dice_kwargs(),
        )

        # No ignore_index here:
        # CE is intentionally dense.
        self.ce = RobustCrossEntropyLoss()

    def forward(
        self,
        net_output: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        if target.ndim != net_output.ndim:
            raise ValueError(
                f"Expected target with explicit channel dimension. "
                f"net_output={tuple(net_output.shape)}, "
                f"target={tuple(target.shape)}"
            )

        if target.shape[1] != 1:
            raise ValueError(
                f"Expected target shape [B,1,...], got {tuple(target.shape)}"
            )

        valid_mask = target != self.ignore_label

        # Same Dice supervision as PCE:
        # ignored pixels are removed via loss_mask.
        target_clean = torch.where(
            valid_mask,
            target,
            torch.full_like(target, self.fill_label),
        )

        dice_loss = self.dc(
            net_output,
            target_clean,
            loss_mask=valid_mask,
        )

        # Dense CE control:
        # 255 -> background, all pixels contribute to CE.
        ce_loss = self.ce(
            net_output,
            target_clean[:, 0],
        )

        return dice_loss + ce_loss


def build_loss_variant(
    mode: str,
    device: torch.device,
    loss_variant: str = "pce",
) -> nn.Module:

    loss_variant = str(loss_variant).lower()

    if mode != "baseline":
        # Upper/full supervision contains no 255.
        loss = DC_and_CE_loss(
            soft_dice_kwargs=_dice_kwargs(),
            ce_kwargs={},
            weight_ce=1.0,
            weight_dice=1.0,
            ignore_label=None,
            dice_class=MemoryEfficientSoftDiceLoss,
        )
        return loss.to(device)

    if loss_variant == "pce":

        # Exact existing Student behavior.
        loss = DC_and_CE_loss(
            soft_dice_kwargs=_dice_kwargs(),
            ce_kwargs={},
            weight_ce=1.0,
            weight_dice=1.0,
            ignore_label=IGNORE_LABEL,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

    elif loss_variant == "dense_ce_bg":

        loss = MaskedDiceDenseCE(
            ignore_label=IGNORE_LABEL,
            fill_label=0,
        )

    else:
        raise ValueError(
            f"Unknown loss_variant={loss_variant}. "
            f"Expected one of: pce, dense_ce_bg"
        )

    return loss.to(device)
