import numpy as np
import pandas as pd

from path_engine.engines.base import PathEngine
from path_engine.features import build_feature_frame, feature_matrix

DEFAULT_TEMPORAL_EXCLUSION = 24


class BootstrapEngine(PathEngine):
    """k-NN similarity search with historical return resampling."""

    def __init__(
        self,
        neighbor_count: int = 25,
        temporal_exclusion: int = DEFAULT_TEMPORAL_EXCLUSION,
        weight_temperature: float | None = None,
        random_seed: int | None = None,
    ):
        self.neighbor_count = neighbor_count
        self.temporal_exclusion = temporal_exclusion
        self.weight_temperature = weight_temperature
        self.random_seed = random_seed
        self.last_neighbor_weights: np.ndarray | None = None
        self.last_neighbor_cumulative_returns: np.ndarray | None = None

    def generate(
        self,
        candles: pd.DataFrame,
        num_paths: int,
        horizon: int,
        lookback: int,
    ) -> np.ndarray:
        if num_paths < 100 or num_paths > 1000:
            raise ValueError("num_paths must be between 100 and 1000.")
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")

        feature_frame = build_feature_frame(candles)
        close = pd.to_numeric(feature_frame["close"], errors="coerce")
        returns = close.pct_change().to_numpy(dtype=float)

        matrix, valid_indices = feature_matrix(feature_frame)
        if len(matrix) <= horizon + lookback:
            raise ValueError("Not enough valid history to generate paths.")

        candidate_mask = valid_indices < (len(feature_frame) - lookback - horizon)
        candidate_indices = valid_indices[candidate_mask]
        candidate_matrix = matrix[candidate_mask]

        if len(candidate_matrix) < self.neighbor_count:
            raise ValueError("Not enough historical regimes for similarity search.")

        current_index = int(valid_indices[-1])
        current_vector = matrix[-1].reshape(1, -1)
        normalized_candidates, normalized_current = self._normalize(candidate_matrix, current_vector)

        neighbor_positions, neighbor_distances = self._select_temporally_separated_neighbors(
            candidate_indices=candidate_indices,
            candidate_matrix=normalized_candidates,
            current_index=current_index,
            current_vector=normalized_current[0],
            neighbor_count=self.neighbor_count,
            temporal_exclusion=self.temporal_exclusion,
        )

        historical_paths = []
        for position in neighbor_positions:
            start_index = candidate_indices[position]
            forward_returns = returns[start_index + 1 : start_index + 1 + horizon]
            if len(forward_returns) == horizon and np.isfinite(forward_returns).all():
                historical_paths.append(forward_returns)

        if not historical_paths:
            raise ValueError("No valid forward return sequences found for matched regimes.")

        historical_paths = np.asarray(historical_paths)
        neighbor_distances = np.asarray(neighbor_distances, dtype=float)
        weights = self._neighbor_weights(neighbor_distances)

        self.last_neighbor_weights = weights
        self.last_neighbor_cumulative_returns = historical_paths.sum(axis=1)

        rng = np.random.default_rng(self.random_seed)
        sampled_indices = rng.choice(len(historical_paths), size=num_paths, p=weights)
        return historical_paths[sampled_indices]

    def _neighbor_weights(self, distances: np.ndarray) -> np.ndarray:
        temperature = self.weight_temperature
        if temperature is None:
            temperature = float(np.median(distances)) or 1.0
        if temperature <= 0:
            raise ValueError("weight_temperature must be positive.")
        weights = np.exp(-distances / temperature)
        total = weights.sum()
        if total <= 0:
            return np.full(len(distances), 1.0 / len(distances))
        return weights / total

    @staticmethod
    def _is_within_exclusion(candle_index: int, reference_index: int, exclusion_window: int) -> bool:
        return abs(candle_index - reference_index) < exclusion_window

    @classmethod
    def _select_temporally_separated_neighbors(
        cls,
        candidate_indices: np.ndarray,
        candidate_matrix: np.ndarray,
        current_index: int,
        current_vector: np.ndarray,
        neighbor_count: int,
        temporal_exclusion: int,
    ) -> tuple[list[int], list[float]]:
        distances = np.linalg.norm(candidate_matrix - current_vector, axis=1)
        ranked_positions = np.argsort(distances)

        selected_positions: list[int] = []
        selected_distances: list[float] = []
        selected_indices: list[int] = []

        for position in ranked_positions:
            candle_index = int(candidate_indices[position])
            if cls._is_within_exclusion(candle_index, current_index, temporal_exclusion):
                continue
            if any(
                cls._is_within_exclusion(candle_index, chosen_index, temporal_exclusion)
                for chosen_index in selected_indices
            ):
                continue
            selected_positions.append(int(position))
            selected_distances.append(float(distances[position]))
            selected_indices.append(candle_index)
            if len(selected_positions) >= neighbor_count:
                break

        if not selected_positions:
            raise ValueError("No temporally separated neighbors found for similarity search.")

        return selected_positions, selected_distances

    @staticmethod
    def _normalize(
        candidate_matrix: np.ndarray,
        current_vector: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean = candidate_matrix.mean(axis=0)
        std = candidate_matrix.std(axis=0)
        std[std == 0] = 1.0
        return (candidate_matrix - mean) / std, (current_vector - mean) / std
