"""BPE (SentencePiece) based text encoder for CTC models."""

import re
from pathlib import Path

import torch


class BPETokenTextEncoder:
    """
    SentencePiece BPE encoder for CTC.

    Notes:
    - Blank token is id=0
    """

    EMPTY_TOK = ""  # CTC blank

    def __init__(self, model_path: str, **kwargs):
        """
        Args:
            model_path: path to .model SentencePiece model.
        """
        try:
            import sentencepiece as spm
        except ImportError as e:
            raise ImportError(
                "sentencepiece is required for BPETokenTextEncoder. "
                "Install it with: pip install sentencepiece"
            ) from e

        model_path = str(model_path)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"SentencePiece model file not found: {model_path}. "
                "Train it first and point text_encoder.model_path to it."
            )

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

        # Build shifted vocab: [blank] + sentencepiece pieces
        self.vocab = [self.EMPTY_TOK] + [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
        self.ind2token = dict(enumerate(self.vocab))
        self.token2ind = {v: k for k, v in self.ind2token.items()}
        
        # for compability with CTCTextEncoder
        self.ind2char = self.ind2token
        self.char2ind = self.token2ind

    def __len__(self):
        return len(self.vocab)
    
    def __getitem__(self, item: int):
        """Get token by index (for CTCTextEncoder compatibility)."""
        assert type(item) is int
        return self.ind2token[item]

    def encode(self, text) -> torch.Tensor:
        text = self.normalize_text(text)
        sp_ids = self.sp.encode(text, out_type=int)  # sentencepiece ids: [0..V-1]
        # shift by +1 to keep blank at 0
        ids = [i + 1 for i in sp_ids]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def decode(self, inds) -> str:
        # raw decode (no CTC): convert shifted ids back to sentencepiece ids
        sp_ids = [int(i) - 1 for i in inds if int(i) != 0]
        if not sp_ids:
            return ""
        text = self.sp.decode(sp_ids)
        return text.strip()

    def ctc_decode(self, inds) -> str:
        """CTC greedy decode for BPE ids.

        Removes blanks (0) and collapses repeats; then decodes SentencePiece ids.
        """
        filtered = []
        prev = None
        for ind in inds:
            ind = int(ind)
            if ind == 0:
                continue
            if ind != prev:
                filtered.append(ind)
            prev = ind
        # filtered are shifted ids -> decode handles shifting
        return self.decode(filtered)

    @staticmethod
    def normalize_text(text: str):
        text = text.lower()
        text = re.sub(r"[^a-z ]", "", text)
        return text
