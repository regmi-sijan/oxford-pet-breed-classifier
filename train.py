import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from model import BREEDS, CHECKPOINT, DATA, PREPROCESS, ROOT, make_model, open_photo


IMAGE_MIRROR = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/10b688881011725fa2fa3d856a47536c9a7e6968/data"
ANNOTATION_MIRROR = (
    "https://huggingface.co/datasets/Shiym/ViT-FineTune/resolve/1cc46adc2014ae0f8d67cc55a84d2022886b0364/"
    "oxford-iiit-pet/annotations"
)
IMAGE_HASHES = {
    "train": "b9ff432b33c77f4b50014684f25686a1cd523090686571743a6b7a257af27422",
    "test": "0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754",
}
ANNOTATION_HASHES = {
    "trainval": "408f3f609481b939c94634169e6413414b733a3faeba440cbdcc5c02142eebdc",
    "test": "a5454003774ffe01f4f322756d3ba5495bae21cb30bb217ab285dbfa2bef245c",
}
BREED_IDS = {name.lower().replace(" ", "_"): index for index, name in enumerate(BREEDS)}
SEED = 42


def ensure_download(url, path, checksum):
    if path.is_file():
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() == checksum:
                return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}…", flush=True)
    torch.hub.download_url_to_file(url, str(path), hash_prefix=checksum, progress=False)


def download_data():
    for split, checksum in ANNOTATION_HASHES.items():
        filename = f"{split}.txt"
        ensure_download(f"{ANNOTATION_MIRROR}/{filename}", DATA / "annotations" / filename, checksum)
    trainval, test = read_split("trainval"), read_split("test")
    prepare_images("train", trainval)
    prepare_images("test", test)
    return trainval, test


def prepare_images(split, rows):
    images = DATA / "images"
    expected = {filename for filename, _ in rows}
    missing = {filename for filename in expected if not (images / filename).is_file()}
    if not missing:
        return
    images.mkdir(parents=True, exist_ok=True)
    archive = DATA / f"{split}.parquet"
    url = f"{IMAGE_MIRROR}/{split}-00000-of-00001.parquet?download=true"
    ensure_download(url, archive, IMAGE_HASHES[split])

    parquet = pq.ParquetFile(archive)
    mirror_names = {f"{image_id}.jpg" for image_id in parquet.read(columns=["image_id"])["image_id"].to_pylist()}
    if mirror_names != expected or parquet.metadata.num_rows != len(rows):
        raise ValueError(f"The mirrored {split} images do not match the Oxford split.")
    print(f"Preparing {len(missing)} {split} photos…", flush=True)
    for batch in parquet.iter_batches(batch_size=64, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            filename = f"{row['image_id']}.jpg"
            if filename in missing:
                (images / filename).write_bytes(row["image"]["bytes"])


def read_split(split):
    rows = []
    for line in (DATA / "annotations" / f"{split}.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        image_id = line.split()[0]
        breed = image_id.rsplit("_", 1)[0].lower()
        rows.append((f"{image_id}.jpg", BREED_IDS[breed]))
    if {label for _, label in rows} != set(range(len(BREEDS))):
        raise ValueError(f"The {split} split does not contain all {len(BREEDS)} breeds.")
    return rows


def split_trainval(rows):
    generator = torch.Generator().manual_seed(SEED)
    training, validation = [], []
    for label in range(len(BREEDS)):
        group = [row for row in rows if row[1] == label]
        if len(group) < 2:
            raise ValueError(f"Too few images for {BREEDS[label]}.")
        shuffled = [group[i] for i in torch.randperm(len(group), generator=generator).tolist()]
        cutoff = max(1, len(group) // 5)
        validation.extend(shuffled[:cutoff])
        training.extend(shuffled[cutoff:])
    return training, validation


class PetPhotos(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        filename, label = self.rows[index]
        return PREPROCESS(open_photo(DATA / "images" / filename)), label


@torch.no_grad()
def extract_features(model, rows, device):
    features, labels = [], []
    for images, targets in DataLoader(PetPhotos(rows), batch_size=32):
        features.append(model(images.to(device)).cpu())
        labels.append(targets)
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def evaluate(head, features, targets, rows):
    top_three = head(features).topk(3, dim=1).indices
    predictions = top_three[:, 0]
    confusion = torch.bincount(targets * len(BREEDS) + predictions, minlength=len(BREEDS) ** 2)
    confusion = confusion.reshape(len(BREEDS), len(BREEDS))
    mistakes = [
        {"image": filename, "actual": BREEDS[actual], "predicted": BREEDS[predicted]}
        for (filename, actual), predicted in zip(rows, predictions.tolist())
        if actual != predicted
    ]
    return {
        "correct": int(confusion.diag().sum()),
        "top_three_correct": int(top_three.eq(targets[:, None]).any(dim=1).sum()),
        "total": len(rows),
        "confusion_matrix": confusion.tolist(),
        "mistakes": mistakes,
    }


def main(epochs):
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.hub.set_dir(str(ROOT / ".torch"))
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    print(f"Preparing Oxford-IIIT Pet data for {device.upper()} training…", flush=True)
    trainval, test = download_data()
    training, validation = split_trainval(trainval)
    if {name for name, _ in training + validation} & {name for name, _ in test}:
        raise ValueError("The training and official test splits overlap.")
    print(f"Images · {len(training)} training · {len(validation)} validation · {len(test)} test", flush=True)

    model = make_model(pretrained=True)
    head = model.fc
    model.fc = nn.Identity()
    model.to(device)
    print("Extracting ResNet-18 features for the training and validation photos…", flush=True)
    train_data = TensorDataset(*extract_features(model, training, device))
    validation_features, validation_targets = extract_features(model, validation, device)
    batches = DataLoader(train_data, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    best_correct = -1

    for epoch in range(1, epochs + 1):
        for features, targets in batches:
            optimizer.zero_grad()
            loss_fn(head(features), targets).backward()
            optimizer.step()
        with torch.no_grad():
            correct = int((head(validation_features).argmax(dim=1) == validation_targets).sum())
        if correct > best_correct:
            best_correct = correct
            best_state = {key: value.clone() for key, value in head.state_dict().items()}
        print(f"Epoch {epoch:02d} · validation accuracy {correct / len(validation):.1%}", flush=True)

    print("Evaluating the best checkpoint on the official test split…", flush=True)
    head.load_state_dict(best_state)
    test_features, test_targets = extract_features(model, test, device)
    evaluation = evaluate(head, test_features, test_targets, test)
    model = model.cpu()
    model.fc = head
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"breeds": list(BREEDS), "state_dict": model.state_dict(), "evaluation": evaluation}
    temporary = NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            torch.save(checkpoint, temporary)
        temporary_path.replace(CHECKPOINT)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Test accuracy · {evaluation['correct'] / evaluation['total']:.1%} "
          f"({evaluation['correct']}/{evaluation['total']})")
    print(f"Top-three test accuracy · {evaluation['top_three_correct'] / evaluation['total']:.1%} "
          f"({evaluation['top_three_correct']}/{evaluation['total']})")
    print("Confusion matrix · rows are actual breeds and columns are predicted breeds")
    print("Breed order · " + ", ".join(BREEDS))
    for breed, counts in zip(BREEDS, evaluation["confusion_matrix"]):
        print(f"{breed:10} {counts}")
    print(f"Saved {CHECKPOINT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Train and evaluate the {len(BREEDS)}-breed classifier.")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    main(args.epochs)
