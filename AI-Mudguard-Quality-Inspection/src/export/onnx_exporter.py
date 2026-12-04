"""ONNX Model Exporter with batch verification and edge latency benchmarking."""

import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    ort = None
    HAS_ORT = False


@dataclass
class ONNXExportResult:
    exported: bool
    onnx_path: str
    model_size_mb: float = 0.0
    dynamic_batch: bool = True
    static_batch_verified: bool = False
    dynamic_batch_verified: bool = False
    ort_avg_latency_ms: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ONNXExporter:
    """Exports PyTorch vision models to ONNX and verifies static/dynamic batch inference."""

    def __init__(self, opset_version: int = 17):
        self.opset_version = opset_version

    def export(
        self,
        model: Any,
        output_path: str,
        input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
        dynamic_batch: bool = True,
        verify_runs: int = 5,
    ) -> ONNXExportResult:
        if not HAS_TORCH:
            return ONNXExportResult(
                exported=False,
                onnx_path=output_path,
                dynamic_batch=dynamic_batch,
                error="PyTorch is not installed.",
            )

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            model.eval()
            dummy_input = torch.randn(*input_shape)
            dynamic_axes = (
                {"input": {0: "batch_size"}, "output": {0: "batch_size"}}
                if dynamic_batch
                else None
            )

            torch.onnx.export(
                model,
                dummy_input,
                str(out_file),
                export_params=True,
                opset_version=self.opset_version,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes=dynamic_axes,
            )
            size_mb = out_file.stat().st_size / (1024 * 1024)

            static_ok = False
            dynamic_ok = False
            ort_latency = None

            if HAS_ORT:
                sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
                input_name = sess.get_inputs()[0].name

                # Static batch=1 verification & latency
                x1 = np.random.randn(*input_shape).astype(np.float32)
                t0 = time.perf_counter()
                for _ in range(max(1, verify_runs)):
                    out1 = sess.run(None, {input_name: x1})
                ort_latency = ((time.perf_counter() - t0) / max(1, verify_runs)) * 1000.0
                static_ok = len(out1) > 0 and out1[0].shape[0] == input_shape[0]

                # Dynamic batch=2 verification
                if dynamic_batch:
                    dyn_shape = (2,) + input_shape[1:]
                    x2 = np.random.randn(*dyn_shape).astype(np.float32)
                    out2 = sess.run(None, {input_name: x2})
                    dynamic_ok = len(out2) > 0 and out2[0].shape[0] == 2

            return ONNXExportResult(
                exported=True,
                onnx_path=str(out_file),
                model_size_mb=round(size_mb, 3),
                dynamic_batch=dynamic_batch,
                static_batch_verified=static_ok,
                dynamic_batch_verified=dynamic_ok,
                ort_avg_latency_ms=round(ort_latency, 3) if ort_latency is not None else None,
            )
        except Exception as exc:
            return ONNXExportResult(
                exported=False,
                onnx_path=str(out_file),
                dynamic_batch=dynamic_batch,
                error=str(exc),
            )

