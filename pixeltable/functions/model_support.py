import PIL.Image

from pixeltable.config import Config
from pixeltable.env import Env


def resolve_torch_device(device: str, allow_mps: bool = True) -> str:
    Env.get().require_package('torch')
    return detect_torch_device(allow_mps=allow_mps) if device == 'auto' else device


def detect_torch_device(allow_mps: bool = True) -> str:
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    if allow_mps and Config.get().get_bool_value('enable_mps') is not False and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def normalize_image_mode(image: PIL.Image.Image) -> PIL.Image.Image:
    """
    Converts grayscale images to 3-channel for compatibility with models that only work with
    multichannel input.
    """
    if image.mode in ('1', 'L'):
        return image.convert('RGB')
    if image.mode == 'LA':
        return image.convert('RGBA')
    return image
