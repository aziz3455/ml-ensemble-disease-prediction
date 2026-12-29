"""Frozen PanDerm extractor. Also runs in a separate WSL environment if requested."""
import hashlib
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(os.getenv("PANDERM_DIR", Path(__file__).resolve().parents[1] / "panderm"))
SOURCE = ROOT / "classification/models/modeling_finetune.py"
WEIGHTS = ROOT / "weights/panderm_bb_data6_checkpoint-499.pth"
REV = "fd7a80748ba7fc3e203fed88f909f4689d0d6f24"
SOURCE_SHA = "63fbb03283bb5d61ebd24e4790b66f3495996cc37f000f7003eec0a277bd1ab1"
WEIGHTS_SHA = "be1e0fb108b3bc58721cb5195f136c948160799438f222acf1fd142230ac1ff1"
DRIVE_ID = "17J4MjsZu3gdBP6xAQi_NMDVvH65a00HB"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Checksum mismatch: {path.name}")


def provision(path, expected, url):
    if path.exists():
        verify(path, expected)
        return
    if os.getenv("PANDERM_DOWNLOAD") != "1":
        raise RuntimeError(f"Missing {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        if path == WEIGHTS:
            import gdown
            if not gdown.download(id=DRIVE_ID, output=str(staging), quiet=True, use_cookies=False):
                raise RuntimeError("Checkpoint download failed")
        else:
            with urlopen(url, timeout=60) as response:
                staging.write_bytes(response.read(1_000_000))
        verify(staging, expected)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def select_device(torch):
    mode = os.getenv("PANDERM_DEVICE", "auto")
    if mode not in ("auto", "cpu", "cuda"):
        raise RuntimeError("Expected auto, cpu or cuda")
    if mode != "cpu" and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            if "5070" in torch.cuda.get_device_name(i):
                return f"cuda:{i}"
        return "cuda:0"
    if mode == "cuda":
        raise RuntimeError("CUDA required but unavailable")
    return "cpu"


@cache
def load_extractor():
    import torch
    from torchvision import transforms

    device = select_device(torch)
    provision(SOURCE, SOURCE_SHA,
              f"https://raw.githubusercontent.com/SiyuanYan1/PanDerm/{REV}/classification/models/modeling_finetune.py")
    provision(WEIGHTS, WEIGHTS_SHA, None)
    # Load only the verified upstream file, without adding the cache to sys.path.
    from types import ModuleType
    module = ModuleType("modeling_finetune")
    sys.modules[module.__name__] = module
    code = SOURCE.read_bytes()
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
        raise RuntimeError("PanDerm source changed")
    exec(compile(code, str(SOURCE), "exec"), module.__dict__)
    model = module.panderm_base_patch16_224()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith("head.") for k in missing):
        raise RuntimeError("Incompatible PanDerm checkpoint")
    model.head = torch.nn.Identity()
    model.requires_grad_(False)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.228, 0.224, 0.225])
    ])
    return model.to(device).eval(), transform, device


def extract_embedding(image_bytes):
    import torch
    from PIL import Image

    model, transform, device = load_extractor()
    with Image.open(io.BytesIO(image_bytes)) as img:
        x = transform(img.convert("RGB"))
    with torch.inference_mode():
        values = model.forward_features(x.unsqueeze(0).to(device), is_train=False)
    if values.shape != (1, 768) or not torch.isfinite(values).all():
        raise RuntimeError("Unexpected PanDerm embedding")
    return {"embedding": values[0].cpu().tolist(),
            "device": "CPU" if device == "cpu" else torch.cuda.get_device_name(device)}


if __name__ == "__main__":
    stream = sys.stdin.buffer
    while header := stream.readline():
        data = stream.read(int(header))
        try:
            with redirect_stdout(sys.stderr):
                result = extract_embedding(data)
        except Exception:
            traceback.print_exc()
            result = {"error": True}
        print(json.dumps(result), flush=True)
