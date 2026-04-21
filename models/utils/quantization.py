import torch
import torch.nn as nn
import torch.quantization as quantization
from typing import Dict, List, Union, Optional, Any
from dataclasses import dataclass
import logging
import os

logger = logging.getLogger(__name__)


@dataclass
class QuantizationConfig:
    """Configuration for model quantization."""
    dtype: torch.dtype = torch.qint8  # Quantization data type
    backend: str = 'fbgemm'  # Quantization backend (fbgemm for x86, qnnpack for ARM)
    calibration_method: str = 'histogram'  # Calibration method (histogram, min_max)
    per_channel: bool = True  # Whether to use per-channel quantization
    symmetric: bool = False  # Whether to use symmetric quantization
    optimizers: bool = False  # Whether to optimize during the quantization process (e.g., using pruning)


def prepare_model_for_quantization(model: nn.Module, config: QuantizationConfig) -> nn.Module:
    """
    Prepare a model for quantization by adding observers.

    Args:
        model: PyTorch model to prepare
        config: Quantization configuration

    Returns:
        Prepared model with quantization observers
    """
    # Fuse operations like Conv+BN+ReLU for better quantization
    model = torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=False)

    # Prepare model (add observers)
    model.qconfig = quantization.get_default_qconfig(config.backend)
    model_prepared = quantization.prepare(model)

    logger.info("Model prepared for quantization with configuration: %s", config)

    return model_prepared


def quantize_model(model: nn.Module,
                   config: QuantizationConfig = None,
                   calibration_data: Optional[torch.Tensor] = None,
                   eval_fn: Optional[callable] = None) -> nn.Module:
    """
    Quantize a PyTorch model for efficient inference.

    Args:
        model: PyTorch model to quantize
        config: Quantization configuration
        calibration_data: Data for calibrating quantization (optional)
        eval_fn: Function to evaluate model during calibration (optional)

    Returns:
        Quantized model
    """
    if config is None:
        config = QuantizationConfig()

    # Set quantization backend
    torch.backends.quantized.engine = config.backend

    # Clone model to avoid modifying the original
    model_to_quantize = model

    # Set quantization config
    if config.per_channel:
        if config.dtype == torch.qint8:
            qconfig = torch.quantization.QConfig(
                activation=torch.quantization.HistogramObserver.with_args(
                    dtype=config.dtype,
                    qscheme=torch.per_tensor_symmetric if config.symmetric else torch.per_tensor_affine
                ),
                weight=torch.quantization.PerChannelMinMaxObserver.with_args(
                    dtype=config.dtype,
                    qscheme=torch.per_channel_symmetric if config.symmetric else torch.per_channel_affine
                )
            )
        else:
            qconfig = torch.quantization.get_default_qconfig(config.backend)
    else:
        qconfig = torch.quantization.QConfig(
            activation=torch.quantization.HistogramObserver.with_args(
                dtype=config.dtype,
                qscheme=torch.per_tensor_symmetric if config.symmetric else torch.per_tensor_affine
            ),
            weight=torch.quantization.MinMaxObserver.with_args(
                dtype=config.dtype,
                qscheme=torch.per_tensor_symmetric if config.symmetric else torch.per_tensor_affine
            )
        )

    model_to_quantize.qconfig = qconfig

    # Fuse modules where applicable
    model_fused = torch.quantization.fuse_modules(
        model_to_quantize,
        [["conv1d", "bn1d", "relu"],
         ["conv2d", "bn2d", "relu"],
         ["conv3d", "bn3d", "relu"],
         ["linear", "relu"]],
        inplace=False
    )

    # Prepare model for quantization
    model_prepared = quantization.prepare(model_fused)

    # Calibrate with data if provided
    if calibration_data is not None:
        model_prepared.eval()
        with torch.no_grad():
            for batch in calibration_data:
                model_prepared(batch)

    # Quantize the model
    quantized_model = quantization.convert(model_prepared)

    # Evaluate if evaluation function provided
    if eval_fn is not None:
        eval_fn(quantized_model)

    logger.info("Model quantized successfully with config: %s", config)

    return quantized_model


def get_model_size(model: nn.Module, as_mb: bool = True) -> float:
    """
    Calculate the size of a PyTorch model in bytes or megabytes.

    Args:
        model: PyTorch model
        as_mb: Return size in MB if True, bytes if False

    Returns:
        Model size in MB or bytes
    """
    torch.save(model.state_dict(), "temp_model.pt")
    model_size_bytes = os.path.getsize("temp_model.pt")
    os.remove("temp_model.pt")

    if as_mb:
        return model_size_bytes / (1024 * 1024)
    return model_size_bytes


def compare_model_performance(original_model: nn.Module,
                              quantized_model: nn.Module,
                              test_data: torch.Tensor,
                              test_labels: torch.Tensor) -> Dict[str, Any]:
    """
    Compare performance between original and quantized models.

    Args:
        original_model: Original PyTorch model
        quantized_model: Quantized PyTorch model
        test_data: Test data tensor
        test_labels: Test labels tensor

    Returns:
        Dictionary with performance metrics
    """
    import time

    original_model.eval()
    quantized_model.eval()

    # Size comparison
    original_size = get_model_size(original_model)
    quantized_size = get_model_size(quantized_model)

    # Accuracy comparison
    criterion = nn.CrossEntropyLoss()

    # Original model
    start_time = time.time()
    with torch.no_grad():
        original_output = original_model(test_data)
        original_loss = criterion(original_output, test_labels)
        original_pred = original_output.argmax(dim=1)
        original_correct = (original_pred == test_labels).sum().item()
    original_time = time.time() - start_time

    # Quantized model
    start_time = time.time()
    with torch.no_grad():
        quantized_output = quantized_model(test_data)
        quantized_loss = criterion(quantized_output, test_labels)
        quantized_pred = quantized_output.argmax(dim=1)
        quantized_correct = (quantized_pred == test_labels).sum().item()
    quantized_time = time.time() - start_time

    return {
        "original_size_mb": original_size,
        "quantized_size_mb": quantized_size,
        "size_reduction": 1 - (quantized_size / original_size),
        "original_accuracy": original_correct / len(test_labels),
        "quantized_accuracy": quantized_correct / len(test_labels),
        "accuracy_difference": (original_correct - quantized_correct) / len(test_labels),
        "original_loss": original_loss.item(),
        "quantized_loss": quantized_loss.item(),
        "original_inference_time": original_time,
        "quantized_inference_time": quantized_time,
        "speedup_factor": original_time / quantized_time
    }


def export_quantized_model(model: nn.Module, path: str, format: str = 'torchscript') -> None:
    """
    Export a quantized model to a file for deployment.

    Args:
        model: Quantized PyTorch model
        path: Path to save the exported model
        format: Export format ('torchscript' or 'onnx')
    """
    model.eval()

    if format.lower() == 'torchscript':
        # Export to TorchScript
        scripted_model = torch.jit.script(model)
        torch.jit.save(scripted_model, path)
        logger.info(f"Exported model to TorchScript format at {path}")

    elif format.lower() == 'onnx':
        # For ONNX export, we need a sample input
        # This is a placeholder - replace with appropriate input shape for your model
        dummy_input = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            model,
            dummy_input,
            path,
            export_params=True,
            opset_version=12,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'},
                          'output': {0: 'batch_size'}}
        )
        logger.info(f"Exported model to ONNX format at {path}")
    else:
        raise ValueError(f"Unsupported export format: {format}")


def optimize_for_mobile(model: nn.Module, input_shape: List[int], path: str) -> None:
    """
    Optimize a quantized model for mobile deployment.

    Args:
        model: Quantized PyTorch model
        input_shape: Input tensor shape for the model
        path: Path to save the optimized model
    """
    model.eval()

    # Create example input
    example_input = torch.randn(*input_shape)

    # Trace the model with example input
    traced_model = torch.jit.trace(model, example_input)

    # Optimize for mobile
    optimized_model = torch.utils.mobile_optimizer.optimize_for_mobile(traced_model)

    # Save the optimized model
    torch.jit.save(optimized_model, path)
    logger.info(f"Optimized and saved the model for mobile at {path}")
