import sys
import io
import json

from pathlib import Path
from contextlib import redirect_stdout


def extract_embedding(image_bytes):

    import torch

    from PIL import Image
    from torchvision import transforms

    PROJECT_DIR = Path("/mnt/c/ML_Projects")

    sys.path.insert(
        0,
        str(PROJECT_DIR / "PanDerm/classification/models")
    )

    from modeling_finetune import panderm_base_patch16_224

    checkpoint_path = (
        PROJECT_DIR / "PanDerm/weights/"
        "panderm_bb_data6_checkpoint-499.pth"
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable.")

    # Chargement de PanDerm
    model = panderm_base_patch16_224()

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False
    )

    assert not [
        key for key in missing
        if not key.startswith("head.")
    ]

    assert not unexpected

    model.head = torch.nn.Identity()
    model.requires_grad_(False)
    model = model.to("cuda").eval()

    # Prétraitement identique au notebook
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.228, 0.224, 0.225]
        )
    ])

    with Image.open(io.BytesIO(image_bytes)) as img:

        x = transform(img.convert("RGB"))

    x = x.unsqueeze(0).to("cuda")

    # Extraction des caractéristiques
    with torch.inference_mode():

        embedding = model.forward_features(
            x,
            is_train=False
        )

    assert embedding.shape == (1, 768)
    assert torch.isfinite(embedding).all()

    return {
        "embedding": embedding[0].cpu().tolist(),
        "device": torch.cuda.get_device_name(0)
    }


if __name__ == "__main__":

    image_bytes = sys.stdin.buffer.read()

    with redirect_stdout(sys.stderr):

        result = extract_embedding(image_bytes)

    print(json.dumps(result))