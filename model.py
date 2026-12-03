from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CHECKPOINT = ROOT / "artifacts" / "classifier-37.pt"
BREEDS = (
    "Abyssinian",
    "American Bulldog",
    "American Pit Bull Terrier",
    "Basset Hound",
    "Beagle",
    "Bengal",
    "Birman",
    "Bombay",
    "Boxer",
    "British Shorthair",
    "Chihuahua",
    "Egyptian Mau",
    "English Cocker Spaniel",
    "English Setter",
    "German Shorthaired",
    "Great Pyrenees",
    "Havanese",
    "Japanese Chin",
    "Keeshond",
    "Leonberger",
    "Maine Coon",
    "Miniature Pinscher",
    "Newfoundland",
    "Persian",
    "Pomeranian",
    "Pug",
    "Ragdoll",
    "Russian Blue",
    "Saint Bernard",
    "Samoyed",
    "Scottish Terrier",
    "Shiba Inu",
    "Siamese",
    "Sphynx",
    "Staffordshire Bull Terrier",
    "Wheaten Terrier",
    "Yorkshire Terrier",
)
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
PREPROCESS = WEIGHTS.transforms()


def open_photo(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def make_model(*, pretrained=False):
    model = resnet18(weights=WEIGHTS if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(BREEDS))
    return model.eval()


def load_classifier(path=CHECKPOINT):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["breeds"] != list(BREEDS):
        raise ValueError("Checkpoint breed labels do not match this demo.")
    model = make_model()
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint["evaluation"]


@torch.inference_mode()
def predict(model, image):
    scores = model(PREPROCESS(image).unsqueeze(0))[0].softmax(dim=0)
    values, indices = scores.topk(3)
    return [(BREEDS[index], value) for index, value in zip(indices.tolist(), values.tolist())]
