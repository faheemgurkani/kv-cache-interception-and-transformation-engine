"""TurboQuant KV compression: WHT → Lloyd-Max → QJL residual."""

from __future__ import annotations

import torch

from compressors.base import KVCompressor, OfflineCostMetadata
from quantizers.turboquant_pipeline import TurboQuantPipeline, TurboQuantStage, TurboQuantTensorPayload


class TurboQuantCompressor(KVCompressor):
    """TurboQuant plug-in for the KV compression layer."""

    name = "turboquant"
    pure_decompress = True  # decompress_kv depends only on the stored payload (engine memo)

    def __init__(
        self,
        bitwidth: int = 4,
        stage: TurboQuantStage | str = TurboQuantStage.FULL,
        seed: int = 42,
    ) -> None:
        self.bitwidth = bitwidth
        if isinstance(stage, str):
            stage = TurboQuantStage(stage)
        self.stage = stage
        self.pipeline = TurboQuantPipeline(bitwidth=bitwidth, stage=stage, seed=seed)

    def split_seq_payload(self, payload: object) -> list[object]:
        if not isinstance(payload, TurboQuantTensorPayload):
            raise TypeError(f"Expected TurboQuantTensorPayload, got {type(payload)}")
        return list(self.pipeline.split_seq_payload(payload))

    def compress_kv(
        self,
        tensor: torch.Tensor,
        layer: int = 0,
        mode: str = "key",
    ) -> TurboQuantTensorPayload:
        use_qjl = self.stage == TurboQuantStage.FULL and mode == "value"
        return self.pipeline.compress_tensor(tensor, use_qjl=use_qjl)

    def decompress_kv(self, payload: object, mode: str = "key") -> torch.Tensor:
        if not isinstance(payload, TurboQuantTensorPayload):
            raise TypeError(f"Expected TurboQuantTensorPayload, got {type(payload)}")
        return self.pipeline.decompress_tensor(payload)

    def shared_storage_bytes(self) -> int:
        """Shared Lloyd-Max centroid table (one copy per compressor, not per layer)."""
        centroids = self.pipeline.centroids
        return centroids.numel() * centroids.element_size()

    def theoretical_compression_ratio(self, *, context_length: int | None = None) -> float | None:
        if self.stage.value == "wht_only":
            return 1.0
        if self.stage.value == "full":
            # K at bitwidth + V with Lloyd-Max + QJL residual (approximate lower bound).
            return max(16.0 / float(self.bitwidth), 2.0)
        return 16.0 / float(self.bitwidth)

    def offline_cost_metadata(self) -> OfflineCostMetadata:
        from quantizers.lloyd_max import last_centroid_calibration

        if self.stage.value == "wht_only":
            return OfflineCostMetadata(calibration_required=False)

        stats = last_centroid_calibration()
        if stats is None or stats.num_bits != self.bitwidth:
            return OfflineCostMetadata(
                calibration_required=True,
                calibration_dataset="gaussian_synthetic",
                calibration_tokens=1_000_000,
            )
        return OfflineCostMetadata(
            calibration_required=True,
            calibration_dataset=stats.dataset,
            calibration_tokens=stats.calibration_tokens,
            calibration_time_ms=stats.calibration_time_ms,
            calibration_memory_bytes=stats.calibration_memory_bytes,
        )

    def reconstruction_error(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer: int = 0,
    ) -> dict[str, float]:
        _ = layer
        return {
            "key_rmse": self.pipeline.reconstruction_error(key, use_qjl=False),
            "value_rmse": self.pipeline.reconstruction_error(
                value,
                use_qjl=self.stage == TurboQuantStage.FULL,
            ),
        }
