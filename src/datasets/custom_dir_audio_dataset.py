import logging
from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset

logger = logging.getLogger(__name__)


class CustomDirAudioDataset(BaseDataset):
    def __init__(self, audio_dir, transcription_dir=None, *args, **kwargs):
        data = []
        for path in Path(audio_dir).iterdir():
            entry = {}
            if path.suffix in [".mp3", ".wav", ".flac", ".m4a"]:
                entry["path"] = str(path)
                
                # Try to load text from transcription dir or use empty string
                text = ""
                if transcription_dir and Path(transcription_dir).exists():
                    transc_path = Path(transcription_dir) / (path.stem + ".txt")
                    if transc_path.exists():
                        with transc_path.open() as f:
                            text = f.read().strip()
                
                entry["text"] = text
                
                # Calculate audio length for BaseDataset assertions/sorting
                try:
                    t_info = torchaudio.info(str(path))
                    entry["audio_len"] = t_info.num_frames / t_info.sample_rate
                except Exception as e:
                    logger.warning(f"Could not load audio info for {path}: {e}")
                    continue

            if len(entry) > 0:
                data.append(entry)
        
        super().__init__(data, *args, **kwargs)
