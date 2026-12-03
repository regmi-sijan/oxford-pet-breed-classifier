# Oxford-IIIT Pet breed classifier

Upload a photo to the local Streamlit demo. It checks for a cat or dog first, then shows up to three breed predictions across the 37 Oxford-IIIT Pet breeds. If the detector finds neither animal, the demo displays “No cat or dog detected.”

## Get started

Use Python 3.13. Run the following from the repository root on macOS or Linux.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m pet_detector
python -m streamlit run app.py --server.address 127.0.0.1
```

The setup downloads roughly 800 MB of public images and annotations, 45 MB of ResNet-18 weights, and 74 MB of detector weights. Allow about 2 GB for the data, extracted files, and models, plus space for the Python environment. Training uses CUDA or Apple MPS when available, with CPU as a fallback. It writes the trained checkpoint and evaluation to `artifacts/classifier-37.pt` and prints top-1 and top-3 test accuracy and a confusion matrix. The `data/`, `artifacts/`, and `.torch/` directories are generated locally and excluded from Git.

Open the URL printed by Streamlit. Upload a JPG, PNG, or WebP, or choose a misclassified test photo to compare the prediction with the dataset label. The demo also shows the supported breeds and the official test results.

For uploads, a COCO-trained Faster R-CNN detector checks for a cat or dog before the breed classifier runs. The app skips breed prediction when neither animal reaches a detection score of 0.5. Small, obscured, or blurry animals can be missed. For detected pets, the ResNet-18 classification layer ranks the supported breeds. A pet outside the dataset’s 37 breeds can still receive a high breed score. [Torchvision detector documentation](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)

## Evaluation

The script reserves about 20% of each breed’s `trainval` photos for validation and keeps the official `test` split for final evaluation. It extracts each image’s features once, trains the new classification layer, and selects the epoch with the highest validation accuracy. Use `python train.py --epochs 20` to change the number of epochs.

The verified run used 2,946 training photos and 734 validation photos. On the 3,669 official test photos, the correct breed ranked first for 3,234 images (88.1%) and appeared in the top three for 3,599 images (98.1%).

The loader verifies checksums for the downloaded files and matches the mirrored image IDs against Oxford’s split files. [Oxford-IIIT Pet mirror](https://huggingface.co/datasets/timm/oxford-iiit-pet)

## Cloud deployment

For Streamlit Community Cloud, use `main`, the `hosted/streamlit_app.py` entry point, and Python 3.13. The hosted app uses CPU-only PyTorch. On first startup it downloads the trained classifier from the GitHub release and the pet detector from PyTorch. Visitors can upload photos without installing Python or downloading the training dataset.

## License and data

The project code uses the [MIT License](LICENSE). Oxford makes the dataset and annotations available under CC BY-SA 4.0. Copyright for the images remains with their original owners. [Oxford-IIIT Pet Dataset and license](https://www.robots.ox.ac.uk/~vgg/data/pets/)
