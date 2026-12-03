from pathlib import Path

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from model import ROOT


WEIGHTS = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
CHECKPOINT = ROOT / ".torch" / "checkpoints" / Path(WEIGHTS.url).name
PREPROCESS = WEIGHTS.transforms()
CATEGORIES = WEIGHTS.meta["categories"]
CAT_ID, DOG_ID = CATEGORIES.index("cat"), CATEGORIES.index("dog")
MIN_SCORE = 0.5


def load_detector():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None, weights_backbone=None, num_classes=len(CATEGORIES)
    )
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def contains_pet(detector, image):
    result = detector([PREPROCESS(image)])[0]
    labels, scores = result["labels"], result["scores"]
    pet_labels = (labels == CAT_ID) | (labels == DOG_ID)
    return bool((pet_labels & (scores >= MIN_SCORE)).any())


if __name__ == "__main__":
    torch.hub.load_state_dict_from_url(
        WEIGHTS.url, model_dir=str(CHECKPOINT.parent), check_hash=True, map_location="cpu", weights_only=True
    )
