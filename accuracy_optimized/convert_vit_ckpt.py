"""Write the bare model state dict of a CIFAR_TIMM.py checkpoint (dict with 'model_state')."""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
sd = {k.replace("_module.", ""): v for k, v in sd.items()}
torch.save(sd, dst)
print(f"{src} -> {dst}: {len(sd)} tensors")
