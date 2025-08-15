import torch

def get_device() -> torch.device:
    """
    Get the device to use for training.
    If MPS is available, use it.
    If CUDA is available, use it.
    Otherwise, use CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")