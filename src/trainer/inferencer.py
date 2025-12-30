import torch
from pathlib import Path
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        text_encoder,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        self.text_encoder = text_encoder

        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}
        self.save_path = save_path

        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            for met in self.metrics["inference"]:
                metrics.update(met.name, met(**batch))

        batch_size = batch["log_probs"].shape[0]

        argmax_inds = batch["log_probs"].cpu().argmax(-1)
        preds = [self.text_encoder.ctc_decode(inds) for inds in argmax_inds]

        targets = batch.get("text", [""] * batch_size)
        audio_paths = batch.get("audio_path", [])

        for i in range(batch_size):
            prediction = preds[i]
            target = targets[i]

            # Use full audio filename (without extension) as utterance_id
            if i < len(audio_paths):
                utterance_id = Path(audio_paths[i]).stem
            else:
                utterance_id = f"{batch_idx}_{i}"

            print(f"ID: {utterance_id}")
            print(f"  Target: {target}")
            print(f"  Pred:   {prediction}")
            print("-" * 30)

            if self.save_path is not None:
                pred_file = self.save_path / part / f"{utterance_id}.txt"
                with open(pred_file, "w", encoding="utf-8") as f:
                    f.write(prediction)

        return batch

    def _inference_part(self, part, dataloader):
        self.is_train = False
        self.model.eval()

        self.evaluation_metrics.reset()

        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        return self.evaluation_metrics.result()
