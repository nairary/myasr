import torch
import torch.nn as nn


class ConvSubsampling(nn.Module):
    """
    Convolutional subsampling with 4x downsampling.
    Used in the original Conformer paper.
    
    Two conv2d layers with stride=2 each -> 4x total downsampling in time dimension.
    This significantly reduces sequence length and improves training efficiency.
    """
    def __init__(self, n_feats, d_model, dropout=0.1):
        super().__init__()
        
        # Two conv layers with stride=2 each -> 4x total downsampling
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        
        # Calculate output feature dimension after convolutions
        # After stride=2 twice: n_feats -> n_feats//2 -> n_feats//4
        self.out_channels = d_model * (n_feats // 4)
        self.linear = nn.Linear(self.out_channels, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, lengths):
        """
        Args:
            x: [B, n_feats, T] - input spectrogram
            lengths: [B] - sequence lengths
        Returns:
            x: [B, T//4, d_model] - subsampled features
            lengths: [B] - new sequence lengths after 4x subsampling
        """
        # [B, n_feats, T] -> [B, 1, n_feats, T]
        x = x.unsqueeze(1)
        
        # Conv1: [B, 1, n_feats, T] -> [B, d_model, n_feats//2, T//2]
        x = torch.relu(self.conv1(x))
        
        # Conv2: [B, d_model, n_feats//2, T//2] -> [B, d_model, n_feats//4, T//4]
        x = torch.relu(self.conv2(x))
        
        # Reshape: [B, d_model, H, T//4] -> [B, T//4, d_model*H]
        batch, channels, height, time = x.size()
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, T//4, d_model, H]
        x = x.view(batch, time, channels * height)  # [B, T//4, d_model*H]
        
        # Project to d_model: [B, T//4, d_model*H] -> [B, T//4, d_model]
        x = self.linear(x)
        x = self.dropout(x)
        
        # Update lengths: 4x subsampling
        lengths = ((lengths + 1) // 2 + 1) // 2  # Account for padding in convolutions
        
        return x, lengths


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: [B, T, D]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FeedForwardModule(nn.Module):
    """Feed-Forward Module with Swish activation."""
    
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * expansion_factor)
        self.swish = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * expansion_factor, d_model)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.swish(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class MultiHeadSelfAttentionModule(nn.Module):
    """Multi-Head Self-Attention Module."""
    
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, 
            n_heads, 
            dropout=dropout,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.layer_norm(x)
        attn_out, _ = self.attention(x, x, x)
        return self.dropout(attn_out)


class ConvolutionModule(nn.Module):
    """Convolution Module with GLU and depthwise separable convolution."""
    
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super().__init__()
        
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Pointwise expansion
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        
        # Depthwise convolution
        self.depthwise_conv = nn.Conv1d(
            d_model, 
            d_model, 
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.swish = nn.SiLU()
        
        # Pointwise projection
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: [B, T, D]
        x = self.layer_norm(x)
        
        # [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)
        
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.swish(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        
        # [B, D, T] -> [B, T, D]
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    """Single Conformer Block with Macaron-style FFN."""
    
    def __init__(self, d_model, n_heads, conv_kernel_size=31, dropout=0.1, ff_expansion_factor=4):
        super().__init__()
        
        # First Feed-Forward (Macaron style - half step)
        self.ff1 = FeedForwardModule(d_model, ff_expansion_factor, dropout)
        
        # Multi-Head Self-Attention
        self.mhsa = MultiHeadSelfAttentionModule(d_model, n_heads, dropout)
        
        # Convolution Module
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        
        # Second Feed-Forward (Macaron style - half step)
        self.ff2 = FeedForwardModule(d_model, ff_expansion_factor, dropout)
        
        # Final layer norm
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # Macaron-style: half-step residual
        x = x + 0.5 * self.ff1(x)
        
        # MHSA with residual
        x = x + self.mhsa(x)
        
        # Convolution with residual
        x = x + self.conv(x)
        
        # Macaron-style: half-step residual
        x = x + 0.5 * self.ff2(x)
        
        # Final layer norm
        x = self.layer_norm(x)
        
        return x


class ConformerSmall(nn.Module):
    def __init__(
        self, 
        n_feats,
        n_tokens,
        d_model=256,  # Increased from 144 to 256 for better capacity
        n_layers=12,  # Reduced from 16 to 12 for better efficiency
        n_heads=4,
        conv_kernel_size=31,
        dropout=0.1,
        ff_expansion_factor=4
    ):
        """
        Improved Conformer Small model with:
        - 4x convolutional subsampling for efficiency
        - Increased d_model from 144 to 256 for better capacity
        - Reduced n_layers from 16 to 12 for better efficiency
        
        Args:
            n_feats: number of input features (mel bins)
            n_tokens: vocabulary size
            d_model: model dimension (256 for improved small)
            n_layers: number of conformer blocks (12 for improved small)
            n_heads: number of attention heads (4 for small)
            conv_kernel_size: convolution kernel size
            dropout: dropout probability
            ff_expansion_factor: feed-forward expansion factor
        """
        super().__init__()
        
        # Convolutional subsampling: 4x downsampling in time
        # This significantly reduces sequence length and speeds up training
        self.subsampling = ConvSubsampling(
            n_feats=n_feats,
            d_model=d_model,
            dropout=dropout
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        
        # Conformer encoder blocks
        self.conformer_blocks = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
                ff_expansion_factor=ff_expansion_factor
            )
            for _ in range(n_layers)
        ])
        
        # Output projection: d_model -> n_tokens
        self.output_projection = nn.Linear(d_model, n_tokens)
        
        # Initialize weights properly
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize model weights properly for deep networks."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier для линейных слоев
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            
            elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
                # Kaiming для конволюций (лучше для ReLU/SiLU)
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            
            elif isinstance(module, nn.BatchNorm1d):
                # BatchNorm: weight=1, bias=0
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            
            elif isinstance(module, nn.LayerNorm):
                # LayerNorm: weight=1, bias=0
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        
        # Standard Xavier initialization for output layer
        nn.init.xavier_uniform_(self.output_projection.weight, gain=1.0)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)
    
    def forward(self, spectrogram, spectrogram_length, **batch):
        """
        Forward pass.
        
        Args:
            spectrogram: [B, n_feats, T] - input mel spectrogram
            spectrogram_length: [B] - lengths of spectrograms
        
        Returns:
            dict with:
                - log_probs: [B, T//4, n_tokens]
                - log_probs_length: [B]
        """
        # Convolutional subsampling: [B, n_feats, T] -> [B, T//4, d_model]
        x, lengths = self.subsampling(spectrogram, spectrogram_length)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Apply conformer blocks
        for block in self.conformer_blocks:
            x = block(x)
        
        # Output projection: [B, T//4, d_model] -> [B, T//4, n_tokens]
        logits = self.output_projection(x)
        
        # Log softmax for CTC
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        
        return {
            "log_probs": log_probs,
            "log_probs_length": lengths
        }
    
    def transform_input_lengths(self, input_lengths):
        """
        Calculate output sequence lengths after 4x subsampling.
        
        Args:
            input_lengths: [B] - input sequence lengths
        Returns:
            output_lengths: [B] - output sequence lengths (4x downsampled)
        """
        return ((input_lengths + 1) // 2 + 1) // 2
    
    def __str__(self):
        """Print model with parameter count."""
        all_parameters = sum(p.numel() for p in self.parameters())
        trainable_parameters = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        
        result_info = super().__str__()
        result_info += f"\n{'=' * 60}"
        result_info += f"\nAll parameters: {all_parameters:,}"
        result_info += f"\nTrainable parameters: {trainable_parameters:,}"
        result_info += f"\n{'=' * 60}"
        
        return result_info
