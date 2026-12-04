try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    A = None
    ToTensorV2 = None
    HAS_ALBUMENTATIONS = False

import numpy as np


class SimpleFallbackAugmentation:
    """Lightweight fallback augmentation when albumentations is not available."""
    def __init__(self, image_size: int = 640, is_train: bool = True):
        self.image_size = image_size
        self.is_train = is_train

    def __call__(self, image: np.ndarray, **kwargs):
        # Resize to target dimension
        from PIL import Image
        h, w = image.shape[:2]
        if (h, w) != (self.image_size, self.image_size):
            pil_img = Image.fromarray(image).resize((self.image_size, self.image_size))
            img_arr = np.array(pil_img)
        else:
            img_arr = image.copy()

        # Random horizontal flip if training
        if self.is_train and np.random.rand() > 0.5:
            img_arr = np.fliplr(img_arr)

        return {"image": img_arr}


def get_advanced_training_augmentations(image_size: int = 640):
    """
    Returns an Albumentations composition for advanced robust training.
    Falls back gracefully if albumentations is not installed.
    """
    if not HAS_ALBUMENTATIONS:
        return SimpleFallbackAugmentation(image_size=image_size, is_train=True)

    return A.Compose([
        A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.8, 1.0), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0)
        ], p=0.7),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=0.01, intensity=(0.1, 0.5), p=1.0),
            A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0)
        ], p=0.4),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0)
        ], p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))


def get_validation_augmentations(image_size: int = 640):
    """
    Returns an Albumentations composition for validation (no destructive transforms).
    Falls back gracefully if albumentations is not installed.
    """
    if not HAS_ALBUMENTATIONS:
        return SimpleFallbackAugmentation(image_size=image_size, is_train=False)

    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

