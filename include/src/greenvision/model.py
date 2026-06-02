"""EfficientNet-B0 model construction and freeze/unfreeze mechanics.

torchvision's EfficientNet-B0 is structured as:

* ``model.features``   - the backbone: an ``nn.Sequential`` of 9 blocks (0..8),
  from the conv stem (0) through progressively more class-discriminative stages
  to the final 1x1 conv head (8).
* ``model.avgpool``    - global average pool (no parameters).
* ``model.classifier`` - ``Sequential(Dropout(p=0.2), Linear(1280, num_classes))``.

(The design notes occasionally say ``model.backbone``; torchvision has no such
attribute - the backbone is ``model.features``.)

Fine-tuning strategy (W9A1 decision):

* **Phase 1** - freeze the whole backbone, train the head only.
* **Phase 2** - *partial* unfreeze: unfreeze ``features[UNFREEZE_FROM_BLOCK:]``
  (the later, more leaf-specific blocks) and keep the early edge/texture blocks
  frozen. This regularizes and generalizes better to real field photos than a
  full unfreeze, at a small cost to the val-split ceiling.

BatchNorm discipline: frozen blocks are put in ``.eval()`` every epoch (see
:func:`apply_bn_eval`) so their running stats stay on the ImageNet distribution
the frozen conv filters expect; unfrozen blocks keep training their BN so it can
adapt to leaf data.
"""

import logging

import torch.nn as nn
from torchvision import models

from greenvision.constants import FEATURE_DIM, UNFREEZE_FROM_BLOCK

logger = logging.getLogger(__name__)


def build_model(num_classes: int) -> nn.Module:
    """Load ImageNet-pretrained EfficientNet-B0 and swap the classifier head.

    Args:
        num_classes: Number of output classes (39 for this dataset).

    Returns:
        EfficientNet-B0 with ``classifier[1]`` replaced by a fresh
        ``Linear(in_features, num_classes)``; the existing ``Dropout(0.2)`` at
        ``classifier[0]`` is kept. The model outputs raw logits (no Softmax -
        ``CrossEntropyLoss`` applies log-softmax internally).
    """
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features  # read, don't hardcode 1280
    if in_features != FEATURE_DIM:
        logger.warning(
            "EfficientNet-B0 in_features=%d differs from FEATURE_DIM=%d; using the model value.",
            in_features,
            FEATURE_DIM,
        )
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def num_feature_blocks(model: nn.Module) -> int:
    """Return the number of backbone blocks in ``model.features``."""
    return len(model.features)


def freeze_backbone(model: nn.Module) -> None:
    """Phase 1: freeze every backbone parameter (head stays trainable).

    Args:
        model: The EfficientNet-B0 model to modify in place.
    """
    for param in model.features.parameters():
        param.requires_grad = False


def set_partial_unfreeze(model: nn.Module, from_block: int = UNFREEZE_FROM_BLOCK) -> None:
    """Phase 2: unfreeze ``features[from_block:]``, keep ``features[:from_block]`` frozen.

    The classifier head is unaffected (it stays trainable). Idempotent and safe
    to call after :func:`freeze_backbone`.

    Args:
        model: The EfficientNet-B0 model to modify in place.
        from_block: First backbone block index to unfreeze (inclusive).
    """
    for index, block in enumerate(model.features):
        requires = index >= from_block
        for param in block.parameters():
            param.requires_grad = requires


def apply_bn_eval(model: nn.Module, from_block: int) -> None:
    """Put frozen backbone blocks ``features[:from_block]`` into eval mode.

    Call this **after** ``model.train()`` at the top of every training epoch.
    ``model.train()`` flips all submodules (including frozen BatchNorm) back to
    train mode, where frozen BN would drift its running mean/variance away from
    the ImageNet statistics - a silent accuracy bug. For Phase 1 pass
    ``from_block = num_feature_blocks(model)`` to freeze-eval the whole backbone.

    Args:
        model: The EfficientNet-B0 model (already in train mode).
        from_block: Blocks with index < this are set to eval; the rest keep
            training (so their BN adapts to leaf data).
    """
    for index, block in enumerate(model.features):
        if index < from_block:
            block.eval()


def build_param_groups(
    model: nn.Module, head_lr: float, backbone_lr: float
) -> list[dict]:
    """Build AdamW parameter groups from the currently trainable parameters.

    Only parameters with ``requires_grad=True`` are included, so the result
    adapts to the phase: in Phase 1 the backbone group is empty (head only); in
    Phase 2 the unfrozen backbone blocks form a separate, gentler-LR group.

    Args:
        model: The model, with freezing already configured for the phase.
        head_lr: Learning rate for the classifier head.
        backbone_lr: Learning rate for unfrozen backbone parameters.

    Returns:
        A list of parameter-group dicts suitable for ``torch.optim.AdamW``.
    """
    backbone = [p for p in model.features.parameters() if p.requires_grad]
    head = [p for p in model.classifier.parameters() if p.requires_grad]
    groups: list[dict] = []
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    groups.append({"params": head, "lr": head_lr})
    return groups


def count_trainable_params(module: nn.Module) -> int:
    """Return the number of trainable (``requires_grad``) parameters in ``module``."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
