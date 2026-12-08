import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v3_large

from grapeguard_dataset import CLASS_NAMES, eval_transform


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "best_grapeguard.pth"


def load_model(checkpoint_path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # This project checkpoint was saved by the local DirectML training script.
    # Load only trusted checkpoints produced by this project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a mapping of model data.")

    state_dict = checkpoint.get("model_state_dict")
    checkpoint_classes = checkpoint.get("class_names")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing model_state_dict.")
    if checkpoint_classes != CLASS_NAMES:
        raise ValueError(
            "Checkpoint class names do not match grapeguard_dataset.CLASS_NAMES."
        )

    model = mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(checkpoint_classes))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint_classes


def predict_image(model, image_path, class_names, device, top_k):
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not 1 <= top_k <= len(class_names):
        raise ValueError(
            f"top_k must be between 1 and {len(class_names)}."
        )

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image_tensor = eval_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]

    scores, indices = torch.topk(probabilities, k=top_k)
    return [
        (class_names[index], score)
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist())
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classify one grape-leaf image with GrapeGuard."
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to an image file to classify.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"Trusted GrapeGuard checkpoint (default: {DEFAULT_CHECKPOINT}).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "directml"),
        default="cpu",
        help="Inference device (default: cpu).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of highest-probability classes to display (default: 3).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu")
    if args.device == "directml":
        import torch_directml

        device = torch_directml.device(0)

    model, class_names = load_model(args.checkpoint, device)
    predictions = predict_image(
        model=model,
        image_path=args.image,
        class_names=class_names,
        device=device,
        top_k=args.top_k,
    )

    print(f"Image: {args.image.resolve()}")
    print(f"Device: {args.device}")
    print(f"Prediction: {predictions[0][0]}")
    print(f"Confidence: {predictions[0][1]:.4f}")
    if len(predictions) > 1:
        print("Top predictions:")
        for class_name, score in predictions:
            print(f"  {class_name}: {score:.4f}")


if __name__ == "__main__":
    main()
