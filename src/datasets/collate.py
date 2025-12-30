import torch
import torch.nn.functional as F

def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    max_spec_len = max(item["spectrogram"].shape[-1] for item in dataset_items)
    max_text_encoded_len = max(item["text_encoded"].shape[-1] for item in dataset_items)

    original_spec_lens = []
    original_texts_encoded_lens = []
    padded_specs = []
    padded_specs_original = []
    padded_texts_encoded = []

    for item in dataset_items:
        # Processing augmented specs
        spec = item["spectrogram"].squeeze(0)
        spec_len = spec.shape[-1]
        original_spec_lens.append(spec_len)

        pad_spec_amount = max_spec_len - spec_len
        if pad_spec_amount > 0:
            padded_spec = F.pad(spec, (0, pad_spec_amount))
        else:
            padded_spec = spec
        padded_specs.append(padded_spec)
        
        # Processing original specs (before augmentations)
        spec_orig = item["spectrogram_original"].squeeze(0)
        pad_spec_amount_orig = max_spec_len - spec_orig.shape[-1]
        if pad_spec_amount_orig > 0:
            padded_spec_orig = F.pad(spec_orig, (0, pad_spec_amount_orig))
        else:
            padded_spec_orig = spec_orig
        padded_specs_original.append(padded_spec_orig)
        
        # Processing texts
        text_encoded = item["text_encoded"].squeeze(0)
        text_encoded_len = text_encoded.shape[-1]

        original_texts_encoded_lens.append(text_encoded_len)
        
        pad_text_amount = max_text_encoded_len - text_encoded_len
        if pad_text_amount > 0:
            padded_text = F.pad(text_encoded, (0, pad_text_amount))
        else:
            padded_text = text_encoded
        padded_texts_encoded.append(padded_text)

    result_batch = {
        "spectrogram": torch.stack(padded_specs),
        "spectrogram_original": torch.stack(padded_specs_original),
        "spectrogram_length": torch.tensor(original_spec_lens),
        "text_encoded": torch.stack(padded_texts_encoded).long(),
        "text_encoded_length": torch.tensor(original_texts_encoded_lens),
        "text": [item["text"] for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
    }

    return result_batch
