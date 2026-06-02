"""Regression tests pinning the critical constants (silent-failure guardrails)."""

from greenvision import constants as c


def test_imagenet_normalization_exact():
    assert c.IMAGENET_MEAN == [0.485, 0.456, 0.406]
    assert c.IMAGENET_STD == [0.229, 0.224, 0.225]


def test_core_constants():
    assert c.IMAGE_SIZE == 224
    assert c.RESIZE_SIZE == 256
    assert c.EXPECTED_NUM_CLASSES == 39
    assert c.FEATURE_DIM == 1280
    assert c.SEED == 42


def test_split_fractions_sum_to_one():
    assert abs(c.TRAIN_FRACTION + c.VAL_FRACTION + c.TEST_FRACTION - 1.0) < 1e-9


def test_data_root_is_without_augmentation_variant():
    # Using the pre-augmented variant would leak augmented copies across splits.
    assert c.DATA_ROOT.name == "Plant_leave_diseases_dataset_without_augmentation"


def test_class_weight_temper_in_range():
    assert 0.0 <= c.CLASS_WEIGHT_TEMPER <= 1.0
