from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from keras import Model, ops
from keras.utils import set_random_seed

from xreport_shared.common.utils.logger import logger
from xreport_shared.models.training.dataloader import XRAYDataLoader
from xreport_shared.models.training.processing import TokenizerHandler


###############################################################################
def normalize_beam_score(
    candidate: tuple[list[int], float],
    length_penalty: float,
) -> float:
    sequence, cumulative_score = candidate
    return cumulative_score / (len(sequence) ** length_penalty)


###############################################################################
class TextGenerator:
    # -------------------------------------------------------------------------
    def __init__(
        self,
        model: Model,
        configuration: dict[str, Any],
        max_report_size: int = 200,
    ) -> None:
        set_random_seed(42)
        self.model = model
        self.configuration = configuration
        self.max_report_size = max_report_size
        self.generator_image_methods = {
            "greedy_search": self.generate_with_greedy_search_from_image,
            "beam_search": self.generate_with_beam_search_from_image,
        }

    # -------------------------------------------------------------------------
    def load_tokenizer_and_configuration(self) -> dict[str, Any] | None:
        tokenization = TokenizerHandler(self.configuration)
        if tokenization.tokenizer is None:
            return None

        # The special-token ids recorded when the dataset was processed are mandatory.
        return {
            "start_token_idx": self._recorded_id("start_token_id"),
            "end_token_idx": self._recorded_id("end_token_id"),
            "pad_token_idx": self._recorded_id("pad_token_id"),
            "tokenizer": tokenization.tokenizer,
        }

    # -------------------------------------------------------------------------
    def _recorded_id(self, key: str) -> int:
        value = self.configuration.get(key)
        if value is None:
            raise ValueError(f"The checkpoint metadata does not record '{key}'.")
        return int(value)

    # -------------------------------------------------------------------------
    def translate_tokens_to_text(
        self,
        sequence: Any | np.ndarray,
        tokenizer_config: dict[str, Any],
    ) -> str:
        """Decode generated ids with the tokenizer, dropping start/end/pad ids."""
        special_ids = {
            tokenizer_config["start_token_idx"],
            tokenizer_config["end_token_idx"],
            tokenizer_config["pad_token_idx"],
        }
        token_ids = [int(idx) for idx in sequence[0, :] if int(idx) not in special_ids]
        text = tokenizer_config["tokenizer"].decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )

        return str(text).strip()

    # -------------------------------------------------------------------------
    def _build_sequence_input(
        self, sequence: list[int], pad_token_idx: int = 0
    ) -> np.ndarray:
        seq_input = np.full((1, self.max_report_size), pad_token_idx, dtype=np.int32)
        for index, token in enumerate(sequence):
            seq_input[0, index] = token

        return seq_input

    # -------------------------------------------------------------------------
    def _predict_token_logits(
        self,
        image: np.ndarray,
        seq_input: np.ndarray,
        token_position: int,
    ) -> np.ndarray:
        predictions = self.model([image, seq_input], training=False)
        token_logits = ops.convert_to_numpy(predictions[0, token_position, :])
        return np.asarray(token_logits)

    # -------------------------------------------------------------------------
    def _expand_beam_candidates(
        self,
        image: np.ndarray,
        sequence: list[int],
        score: float,
        beam_width: int,
        end_token_idx: int,
        pad_token_idx: int,
    ) -> list[tuple[list[int], float]]:
        if sequence[-1] == end_token_idx:
            return [(sequence, score)]

        seq_input = self._build_sequence_input(sequence, pad_token_idx)
        next_token_logits = self._predict_token_logits(
            image,
            seq_input,
            token_position=len(sequence) - 1,
        )

        log_probs = np.log(np.clip(next_token_logits, 1e-12, 1.0))
        top_indices = np.argsort(log_probs)[-beam_width:][::-1]

        return [
            (sequence + [int(token_idx)], score + float(log_probs[token_idx]))
            for token_idx in top_indices
        ]

    # -------------------------------------------------------------------------
    def _select_top_beams(
        self,
        all_candidates: list[tuple[list[int], float]],
        beam_width: int,
        length_penalty: float,
    ) -> list[tuple[list[int], float]]:
        return sorted(
            all_candidates,
            key=lambda candidate: normalize_beam_score(candidate, length_penalty),
            reverse=True,
        )[:beam_width]

    # -------------------------------------------------------------------------
    def _all_beams_ended(
        self,
        beams: list[tuple[list[int], float]],
        end_token_idx: int,
    ) -> bool:
        return all(seq[-1] == end_token_idx for seq, _ in beams)

    # -------------------------------------------------------------------------
    def generate_with_greedy_search_from_image(
        self,
        tokenizer_config: dict[str, Any],
        image: np.ndarray,
    ) -> str:
        start_token_idx = tokenizer_config["start_token_idx"]
        end_token_idx = tokenizer_config["end_token_idx"]

        # Use numpy for expand_dims to keep data on CPU
        image = np.expand_dims(image, axis=0)

        # Create sequence input as numpy array (stays on CPU)
        seq_input = np.full(
            (1, self.max_report_size), tokenizer_config["pad_token_idx"], dtype=np.int32
        )
        seq_input[0, 0] = start_token_idx

        for i in range(1, self.max_report_size):
            predictions = self.model([image, seq_input], training=False)
            # Convert predictions to numpy to handle CUDA tensors
            pred_numpy = ops.convert_to_numpy(predictions[0, i - 1, :])
            next_token_idx = int(np.argmax(pred_numpy))

            if next_token_idx == end_token_idx:
                break

            seq_input[0, i] = next_token_idx

        report = self.translate_tokens_to_text(seq_input, tokenizer_config)
        logger.info(f"Generated report: {report[:100]}...")

        return report

    # -------------------------------------------------------------------------
    def generate_with_greedy_search(
        self,
        tokenizer_config: dict[str, Any],
        image_path: str,
    ) -> str:
        logger.info(f"Generating report for image {Path(image_path).name}")
        dataloader = XRAYDataLoader(self.configuration, shuffle=False)
        image = dataloader.prepare_inference_image(image_path)

        return self.generate_with_greedy_search_from_image(tokenizer_config, image)

    # -------------------------------------------------------------------------
    def generate_with_beam_search_from_image(
        self,
        tokenizer_config: dict[str, Any],
        image: np.ndarray,
        beam_width: int = 3,
        length_penalty: float = 0.6,
    ) -> str:
        start_token_idx = tokenizer_config["start_token_idx"]
        end_token_idx = tokenizer_config["end_token_idx"]
        pad_token_idx = tokenizer_config["pad_token_idx"]

        # Use numpy for expand_dims to keep data on CPU
        image = np.expand_dims(image, axis=0)

        # Initialize beam: (sequence, cumulative_log_prob)
        beams: list[tuple[list[int], float]] = [([start_token_idx], 0.0)]

        for _ in range(1, self.max_report_size):
            all_candidates: list[tuple[list[int], float]] = []

            for seq, score in beams:
                all_candidates.extend(
                    self._expand_beam_candidates(
                        image=image,
                        sequence=seq,
                        score=score,
                        beam_width=beam_width,
                        end_token_idx=end_token_idx,
                        pad_token_idx=pad_token_idx,
                    )
                )

            beams = self._select_top_beams(all_candidates, beam_width, length_penalty)
            if self._all_beams_ended(beams, end_token_idx):
                break

        best_seq, _ = beams[0]
        seq_output = self._build_sequence_input(best_seq, pad_token_idx)

        report = self.translate_tokens_to_text(seq_output, tokenizer_config)
        logger.info(f"Generated report: {report[:100]}...")

        return report

    # -------------------------------------------------------------------------
    def _ensure_numpy_batch(self, batch: Any) -> np.ndarray:
        if isinstance(batch, np.ndarray):
            return batch

        return np.asarray(batch.detach().cpu().numpy())

    # -------------------------------------------------------------------------
    def _generate_reports_from_batches(
        self,
        images_path: list[str],
        tokenizer_config: dict[str, Any],
    ) -> dict[str, str]:
        reports: dict[str, str] = {}
        data = pd.DataFrame({"path": images_path})
        dataloader = XRAYDataLoader(self.configuration, shuffle=False)
        inference_loader = dataloader.build_inference_dataloader(data)

        image_index = 0
        total_images = len(images_path)

        for batch in inference_loader:
            if image_index >= total_images:
                break

            numpy_batch = self._ensure_numpy_batch(batch)
            for item in numpy_batch:
                if image_index >= total_images:
                    break

                report = self.generate_with_greedy_search_from_image(
                    tokenizer_config, item
                )
                reports[images_path[image_index]] = report
                image_index += 1

        return reports

    # -------------------------------------------------------------------------
    def generate_radiological_reports(
        self,
        images_path: list[str],
    ) -> dict[str, str] | None:
        """Greedy-decode a report for each image path."""
        tokenizer_config = self.load_tokenizer_and_configuration()
        if tokenizer_config is None:
            logger.error("Failed to load tokenizer")
            return None

        if len(images_path) > 1:
            return self._generate_reports_from_batches(images_path, tokenizer_config)

        return {
            path: self.generate_with_greedy_search(tokenizer_config, path)
            for path in images_path
        }
