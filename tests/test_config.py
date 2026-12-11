from src.config import IMAGE_SIZE, CLASS_NAMES, TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO

def test_image_size():
    assert IMAGE_SIZE == (224, 224)

def test_classes():
    assert CLASS_NAMES == ["damaged", "intact"]

def test_split_ratios():
    assert abs(TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO - 1) < 1e-9
