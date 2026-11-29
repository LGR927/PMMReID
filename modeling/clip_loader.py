import torch

from .clip.model import build_model


def load_clip_to_cpu(model_path, h_resolution, w_resolution, vision_stride_size):
    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    return build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)
