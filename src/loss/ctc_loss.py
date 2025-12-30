import torch
from torch import Tensor
from torch.nn import CTCLoss


class CTCLossWrapper(CTCLoss):
    """CTC Loss wrapper with proper handling of invalid alignments.
    
    zero_infinity=True ensures that when an alignment is impossible,
    the loss becomes 0 instead of infinity. This prevents NaN gradients
    and allows the model to learn from all samples.
    """
    
    def __init__(self, blank=0, zero_infinity=True, **kwargs):
        """
        Args:
            blank (int): index of blank token. Default is 0.
            zero_infinity (bool): if True, zero out infinite losses.
                Default is True (changed from PyTorch default False).
        """
        super().__init__(blank=blank, zero_infinity=zero_infinity, **kwargs)
    
    def forward(
        self, log_probs, log_probs_length, text_encoded, text_encoded_length, **batch
    ) -> Tensor:
        """Forward pass for CTC loss computation.
        
        Args:
            log_probs (Tensor): [B, T, V] log probabilities from model
            log_probs_length (Tensor): [B] lengths of log_probs sequences
            text_encoded (Tensor): [B, S] encoded target sequences
            text_encoded_length (Tensor): [B] lengths of target sequences
            **batch: additional batch data (unused)
            
        Returns:
            dict: containing 'loss' key with CTC loss value
        """
        # CTC expects input shape [T, B, V] (time first)
        log_probs_t = torch.transpose(log_probs, 0, 1)

        loss = super().forward(
            log_probs=log_probs_t,
            targets=text_encoded,
            input_lengths=log_probs_length,
            target_lengths=text_encoded_length,
        )

        return {"loss": loss}
