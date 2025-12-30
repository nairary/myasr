import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    """
    Add Gaussian noise to spectrogram.
    Fast GPU-based augmentation.
    
    Args:
        std (float): standard deviation of Gaussian noise
        p (float): probability of applying noise
    """
    def __init__(self, std=0.01, p=0.5):
        super().__init__()
        self.std = std
        self.p = p
    
    def forward(self, spectrogram):
        """
        Args:
            spectrogram (Tensor): [batch, freq, time]
        Returns:
            noisy spectrogram (Tensor): [batch, freq, time]
        """
        if not self.training:
            return spectrogram
        
        # Apply noise with probability p for each sample in batch
        batch_size = spectrogram.shape[0]
        apply_mask = torch.rand(batch_size, device=spectrogram.device) < self.p
        
        if apply_mask.any():
            noise = torch.randn_like(spectrogram) * self.std
            # Apply noise only to samples where mask is True
            # Broadcasting: [batch, 1, 1] * [batch, freq, time]
            noise = noise * apply_mask.view(-1, 1, 1).float()
            spectrogram = spectrogram + noise
        
        return spectrogram
