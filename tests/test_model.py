"""Tests for model construction and the freeze / partial-unfreeze / BN mechanics."""

import torch
import torch.nn as nn

from greenvision import constants as c
from greenvision.model import (
    apply_bn_eval,
    build_model,
    build_param_groups,
    count_trainable_params,
    freeze_backbone,
    num_feature_blocks,
    set_partial_unfreeze,
)


def test_forward_shape():
    model = build_model(c.EXPECTED_NUM_CLASSES).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, c.IMAGE_SIZE, c.IMAGE_SIZE))
    assert out.shape == (2, c.EXPECTED_NUM_CLASSES)


def test_head_is_logits_only():
    # No Softmax layer: classifier ends in a Linear (CE applies log-softmax).
    model = build_model(c.EXPECTED_NUM_CLASSES)
    assert isinstance(model.classifier[-1], nn.Linear)
    assert model.classifier[-1].out_features == c.EXPECTED_NUM_CLASSES


def test_phase1_freeze_zero_trainable_backbone():
    model = build_model(c.EXPECTED_NUM_CLASSES)
    freeze_backbone(model)
    assert count_trainable_params(model.features) == 0
    assert count_trainable_params(model.classifier) > 0


def test_partial_unfreeze_only_late_blocks():
    model = build_model(c.EXPECTED_NUM_CLASSES)
    freeze_backbone(model)
    set_partial_unfreeze(model, c.UNFREEZE_FROM_BLOCK)
    n = num_feature_blocks(model)
    early = sum(count_trainable_params(model.features[i]) for i in range(c.UNFREEZE_FROM_BLOCK))
    late = sum(count_trainable_params(model.features[i]) for i in range(c.UNFREEZE_FROM_BLOCK, n))
    assert early == 0
    assert late > 0


def test_param_groups_phase1_head_only():
    model = build_model(c.EXPECTED_NUM_CLASSES)
    freeze_backbone(model)
    groups = build_param_groups(model, head_lr=1e-3, backbone_lr=1e-5)
    assert len(groups) == 1


def test_param_groups_phase2_backbone_then_head():
    model = build_model(c.EXPECTED_NUM_CLASSES)
    freeze_backbone(model)
    set_partial_unfreeze(model, c.UNFREEZE_FROM_BLOCK)
    groups = build_param_groups(model, head_lr=1e-4, backbone_lr=1e-5)
    assert len(groups) == 2
    assert groups[0]["lr"] == 1e-5  # backbone group first, gentler LR
    assert groups[1]["lr"] == 1e-4


def test_bn_eval_discipline_freezes_backbone_bn():
    model = build_model(c.EXPECTED_NUM_CLASSES)
    freeze_backbone(model)
    model.train()
    apply_bn_eval(model, num_feature_blocks(model))  # Phase 1: whole backbone -> eval
    backbone_bns = [
        m for m in model.features.modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    assert backbone_bns
    assert all(not bn.training for bn in backbone_bns)
