"""Pitch shift augmentation for audio data."""

import random
import torch
import torchaudio


class PitchShift:
    """
    Shift the pitch of audio by a random number of semitones.
    
    Uses librosa-style pitch shifting via torchaudio.
    """
    
    def __init__(self, min_semitones=-2, max_semitones=2, p=0.3, sample_rate=16000):
        """
        Args:
            min_semitones: minimum pitch shift in semitones (negative = lower)
            max_semitones: maximum pitch shift in semitones (positive = higher)
            p: probability of applying the transform
            sample_rate: sample rate of audio
        """
        self.min_semitones = min_semitones
        self.max_semitones = max_semitones
        self.p = p
        self.sample_rate = sample_rate
    
    def __call__(self, audio):
        """
        Args:
            audio: [1, T] audio tensor
        
        Returns:
            [1, T] pitch-shifted audio tensor
        """
        if random.random() > self.p:
            return audio
        
        # Random semitones in range
        semitones = random.uniform(self.min_semitones, self.max_semitones)
        
        # Convert semitones to pitch shift factor
        # pitch_shift_factor = 2^(semitones/12)
        
        try:
            # Use torchaudio's pitch shift if available (>= 0.13.0)
            shifted = torchaudio.functional.pitch_shift(
                audio,
                sample_rate=self.sample_rate,
                n_steps=int(semitones)
            )
            return shifted
        except Exception:
            return audio
