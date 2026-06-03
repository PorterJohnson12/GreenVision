"""Image transforms for GreenVision.

Two pipelines:

* ``train_tf`` - label-preserving augmentation + ImageNet normalization.
* ``val_tf``   - deterministic resize/crop + normalization. This is the **one**
  preprocessing function reused at inference time; W10P1's ``greenvision.serve``
  imports it directly and must never re-define its own. Any drift between
  validation preprocessing and serving preprocessing is silent and corrupts
  every prediction.

Augmentation is deliberately mild and color-careful: disease diagnosis depends
on color, so only small geometric flips/rotation and gentle brightness/contrast
jitter are applied - no hue/saturation shifts that could fabricate or erase a
symptom and break the label.
"""

from torchvision import transforms

from greenvision.constants import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, RESIZE_SIZE

train_tf = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

val_tf = transforms.Compose(
    [
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)
