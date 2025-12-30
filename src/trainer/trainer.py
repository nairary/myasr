from pathlib import Path
import random

import pandas as pd
import torch


from src.logger.utils import plot_spectrogram
from src.metrics.tracker import MetricTracker
from src.metrics.utils import calc_cer, calc_wer
from src.trainer.base_trainer import BaseTrainer



class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """
    def process_batch(self, batch, metrics: MetricTracker, skip_beam_search=False):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
            skip_beam_search (bool): if True, skip beam search metrics computation.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        if self.use_amp:
            with torch.cuda.amp.autocast():
                outputs = self.model(**batch)
                batch.update(outputs)
                
                all_losses = self.criterion(**batch)
                batch.update(all_losses)
            
            if self.is_train:
                self.scaler.scale(batch["loss"]).backward()
                # Unscale gradients before clipping to avoid clipping scaled fp16 values
                self.scaler.unscale_(self.optimizer)
                self._clip_grad_norm()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
        else:
            outputs = self.model(**batch)
            batch.update(outputs)
            
            all_losses = self.criterion(**batch)
            batch.update(all_losses)
            
            if self.is_train:
                batch["loss"].backward()
                self._clip_grad_norm()
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            # Skip beam search metrics if requested
            if skip_beam_search and "BeamSearch" in met.name:
                continue
            metrics.update(met.name, met(**batch))
        
        return batch


    def _log_batch(self, batch_idx, batch, mode="train", log_predictions=True):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.


        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train/val/test. Defines which logging rules to apply.
            log_predictions (bool): whether to accumulate predictions for table.
        """
        if batch_idx == 0:
            self.log_spectrograms(**batch)
        
        if log_predictions:
            self.accumulate_predictions(mode, **batch)


    def log_spectrograms(self, spectrogram, spectrogram_original=None, **batch):
        """
        Log both original and augmented spectrograms for comparison.
        
        Args:
            spectrogram (Tensor): augmented spectrogram [batch, freq, time]
            spectrogram_original (Tensor): original spectrogram [batch, freq, time]
            **batch: other batch items
        """
        # Log augmented spectrogram
        spectrogram_for_plot = spectrogram[0].detach().cpu()
        image_augmented = plot_spectrogram(spectrogram_for_plot)
        self.writer.add_image("spectrogram_augmented", image_augmented)
        
        # Log original spectrogram if available
        if spectrogram_original is not None:
            spectrogram_orig_for_plot = spectrogram_original[0].detach().cpu()
            image_original = plot_spectrogram(spectrogram_orig_for_plot)
            self.writer.add_image("spectrogram_original", image_original)
        
        self.logger.info(
            f"✅ Logged spectrograms: "
            f"original shape {spectrogram_original.shape if spectrogram_original is not None else 'N/A'}, "
            f"augmented shape {spectrogram.shape}"
        )


    def accumulate_predictions(
        self, mode, text, log_probs, log_probs_length, audio_path, **batch
    ):
        """
        Накапливает предикты используя reservoir sampling для равномерной случайной выборки.
        Вызывается на каждом батче во время train/val/test.
        
        Args:
            mode (str): 'train', 'val', or 'test'
            text (list): ground truth тексты
            log_probs (Tensor): логиты модели [B, T, vocab_size]
            log_probs_length (Tensor): длины последовательностей [B]
            audio_path (list): пути к аудио файлам
        """
        if not hasattr(self, '_accumulated_predictions'):
            self._accumulated_predictions = {'train': [], 'val': [], 'test': []}
            self._prediction_counts = {'train': 0, 'val': 0, 'test': 0}
        
        examples_to_log = self.config.trainer.get('examples_to_log', 10)
        
        argmax_inds = log_probs.cpu().argmax(-1).numpy()
        argmax_inds = [
            inds[: int(ind_len)]
            for inds, ind_len in zip(argmax_inds, log_probs_length.cpu().numpy())
        ]
        
        argmax_texts_raw = [self.text_encoder.decode(inds) for inds in argmax_inds]
        argmax_texts = [self.text_encoder.ctc_decode(inds) for inds in argmax_inds]
        
        # Reservoir sampling: для каждого примера в батче
        for pred, target, raw_pred, audio_path_item in zip(
            argmax_texts, 
            text, 
            argmax_texts_raw, 
            audio_path
        ):
            target_normalized = self.text_encoder.normalize_text(target)
            wer = calc_wer(target_normalized, pred)
            cer = calc_cer(target_normalized, pred)
            
            pred_data = {
                'audio': Path(audio_path_item).name,
                'target': target_normalized,
                'prediction': pred,
                'raw_prediction': raw_pred,
                'wer': wer,
                'cer': cer,
            }
            
            # Reservoir sampling algorithm
            self._prediction_counts[mode] += 1
            k = examples_to_log
            n = self._prediction_counts[mode]
            
            if len(self._accumulated_predictions[mode]) < k:
                # Заполняем резервуар до k элементов
                self._accumulated_predictions[mode].append(pred_data)
            else:
                # С вероятностью k/n заменяем случайный элемент
                j = random.randint(1, n)
                if j <= k:
                    self._accumulated_predictions[mode][j - 1] = pred_data
    
    def log_predictions(self, mode, epoch):
        """
        Логирует накопленные предикты в WandB таблицу.
        Также выводит примеры target/prediction в консоль.
        
        Вызывается ОДИН РАЗ в конце эпохи для каждой фазы (train/val/test).
        
        Args:
            mode (str): 'train', 'val', or 'test'
            epoch (int): номер текущей эпохи
        """
        if not hasattr(self, '_accumulated_predictions'):
            return
        
        predictions = self._accumulated_predictions.get(mode, [])
        if not predictions:
            self.logger.warning(f"No predictions accumulated for {mode} at epoch {epoch}!")
            return
        
        df_data = []
        for pred_data in predictions:
            df_data.append({
                'epoch': epoch,
                'audio': pred_data['audio'],
                'target': pred_data['target'],
                'prediction': pred_data['prediction'],
                'raw_prediction': pred_data['raw_prediction'],
                'wer': round(pred_data['wer'] * 100, 2),
                'cer': round(pred_data['cer'] * 100, 2),
            })
        
        df = pd.DataFrame(df_data)
        
        self.writer.add_table(f"predictions_{mode}_epoch_{epoch}", df)
        
        avg_wer = sum(p['wer'] for p in predictions) / len(predictions) * 100
        avg_cer = sum(p['cer'] for p in predictions) / len(predictions) * 100
        
        total_seen = self._prediction_counts.get(mode, len(predictions))
        
        self.logger.info(
            f"\n{'='*80}\n"
            f"[{mode.upper()}] Epoch {epoch}: Logged {len(predictions)} predictions "
            f"(sampled from {total_seen} total) | "
            f"Avg WER: {avg_wer:.2f}% | Avg CER: {avg_cer:.2f}%"
        )
        
        self.logger.info(f"\nPrediction Examples for {mode.upper()} (Epoch {epoch}):\n")
        
        # Выбираем 3 случайных примера для вывода в консоль
        num_examples_to_show = min(3, len(predictions))
        random_examples = random.sample(predictions, num_examples_to_show)
        
        for i, pred_data in enumerate(random_examples, 1):
            self.logger.info(
                f"Example {i}:\n"
                f"  Audio:       {pred_data['audio']}\n"
                f"  Target:      '{pred_data['target']}'\n"
                f"  Prediction:  '{pred_data['prediction']}'\n"
                f"  WER: {pred_data['wer']*100:.2f}% | CER: {pred_data['cer']*100:.2f}%\n"
            )
        
        self.logger.info(f"--\n{'='*80}\n")
        
        # Сбрасываем счетчики и накопленные предикты для следующей эпохи
        self._accumulated_predictions[mode] = []
        self._prediction_counts[mode] = 0
