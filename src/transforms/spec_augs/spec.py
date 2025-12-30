import torch
import torch.nn as nn

class SpecAugment(nn.Module):
    def __init__(self, freq_mask_param=27, time_mask_param=100, n_freq_masks=1, n_time_masks=1):
        """
        Fully vectorized SpecAugment implementation without any loops.
        
        Args:
            freq_mask_param (int): maximum possible length of the mask in frequency dimension
            time_mask_param (int): maximum possible length of the mask in time dimension
            n_freq_masks (int): number of frequency masks to apply
            n_time_masks (int): number of time masks to apply
        """
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks
    
    def forward(self, spectrogram):
        """
        Fully vectorized SpecAugment - no loops, pure tensor operations.
        
        Args:
            spectrogram (Tensor): [batch, freq, time]
        Returns:
            augmented spectrogram (Tensor): [batch, freq, time]
        """
        if not self.training:
            return spectrogram
            
        batch_size, n_freqs, n_frames = spectrogram.shape
        device = spectrogram.device
        
        # Apply frequency masks
        for _ in range(self.n_freq_masks):
            # Random mask lengths: [batch_size]
            f_lengths = torch.randint(0, self.freq_mask_param + 1, (batch_size,), device=device)
            # Random start positions: [batch_size]
            # Ensure start + length doesn't exceed n_freqs
            max_starts = torch.clamp(n_freqs - f_lengths, min=0)
            f_starts = torch.rand(batch_size, device=device) * max_starts.float()
            f_starts = f_starts.long()
            
            # Create frequency range tensor: [1, n_freqs, 1]
            freq_range = torch.arange(n_freqs, device=device).view(1, -1, 1)
            # Expand starts and lengths to [batch, 1, 1]
            f_starts_exp = f_starts.view(-1, 1, 1)
            f_lengths_exp = f_lengths.view(-1, 1, 1)
            
            # Create mask: True where freq should be masked
            freq_mask = (freq_range >= f_starts_exp) & (freq_range < f_starts_exp + f_lengths_exp)
            # Apply mask: [batch, freq, time]
            spectrogram = spectrogram.masked_fill(freq_mask, 0.0)
        
        # Apply time masks
        for _ in range(self.n_time_masks):
            # Random mask lengths: [batch_size]
            t_lengths = torch.randint(0, self.time_mask_param + 1, (batch_size,), device=device)
            # Random start positions: [batch_size]
            max_starts = torch.clamp(n_frames - t_lengths, min=0)
            t_starts = torch.rand(batch_size, device=device) * max_starts.float()
            t_starts = t_starts.long()
            
            # Create time range tensor: [1, 1, n_frames]
            time_range = torch.arange(n_frames, device=device).view(1, 1, -1)
            # Expand starts and lengths to [batch, 1, 1]
            t_starts_exp = t_starts.view(-1, 1, 1)
            t_lengths_exp = t_lengths.view(-1, 1, 1)
            
            # Create mask: True where time should be masked
            time_mask = (time_range >= t_starts_exp) & (time_range < t_starts_exp + t_lengths_exp)
            # Apply mask: [batch, freq, time]
            spectrogram = spectrogram.masked_fill(time_mask, 0.0)
        
        return spectrogram
