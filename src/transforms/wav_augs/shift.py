import torch_audiomentations
from torch import Tensor, nn


class Shift(nn.Module):
    """Randomly shift audio in time (circular or with zeros depending on backend).

    Minimal-risk if small shift fraction is used.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self._aug = torch_audiomentations.Shift(*args, **kwargs)

    def __call__(self, data: Tensor):
        x = data.unsqueeze(1)
        return self._aug(x).squeeze(1)
