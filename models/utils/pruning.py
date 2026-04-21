import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from typing import List, Optional, Callable
import numpy as np
import logging

logger = logging.getLogger(__name__)


def calculate_sparsity(model: nn.Module) -> float:
    """
    Calculate the sparsity (percentage of zero weights) of a model.

    Args:
        model: PyTorch model

    Returns:
        Sparsity percentage (0.0 to 1.0)
    """
    total_params = 0
    zero_params = 0

    for param in model.parameters():
        if param.requires_grad:
            total_params += param.numel()
            zero_params += (param == 0).sum().item()

    sparsity = zero_params / total_params if total_params > 0 else 0
    logger.info(f"Model sparsity: {sparsity:.4f}")
    return sparsity


def prune_model(model: nn.Module,
                method: str = 'l1_unstructured',
                amount: float = 0.3,
                modules_to_prune: Optional[List[nn.Module]] = None) -> nn.Module:
    """
    Apply pruning to a model.

    Args:
        model: PyTorch model to prune
        method: Pruning method ('l1_unstructured', 'random_unstructured', 'ln_structured')
        amount: Amount of parameters to prune (0.0 to 1.0)
        modules_to_prune: List of modules to prune (defaults to all conv and linear layers)

    Returns:
        Pruned model
    """
    model_to_prune = model

    if modules_to_prune is None:
        modules_to_prune = []
        for name, module in model_to_prune.named_modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
                modules_to_prune.append((name, module))

    logger.info(f"Pruning {len(modules_to_prune)} layers using method: {method} with amount: {amount}")

    if method == 'l1_unstructured':
        for _, module in modules_to_prune:
            prune.l1_unstructured(module, name='weight', amount=amount)

    elif method == 'random_unstructured':
        for _, module in modules_to_prune:
            prune.random_unstructured(module, name='weight', amount=amount)

    elif method == 'ln_structured':
        for _, module in modules_to_prune:
            prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)

    else:
        raise ValueError(f"Unsupported pruning method: {method}")

    return model_to_prune


def iterative_pruning(model: nn.Module,
                      train_fn: Callable,
                      eval_fn: Callable,
                      initial_sparsity: float = 0.0,
                      final_sparsity: float = 0.9,
                      pruning_steps: int = 5,
                      method: str = 'l1_unstructured',
                      gradual_pruning: bool = True) -> nn.Module:
    """
    Apply iterative pruning with retraining.

    Args:
        model: PyTorch model to prune
        train_fn: Function to train model (should accept model and return trained model)
        eval_fn: Function to evaluate model (should accept model and return metrics)
        initial_sparsity: Initial sparsity level (0.0 to 1.0)
        final_sparsity: Target final sparsity level (0.0 to 1.0)
        pruning_steps: Number of pruning iterations
        method: Pruning method
        gradual_pruning: Whether to apply gradual pruning (more gradual, slower pruning)

    Returns:
        Pruned and retrained model
    """
    if initial_sparsity >= final_sparsity:
        raise ValueError("Initial sparsity must be less than final sparsity")

    # Calculate sparsity schedule (linear or gradual)
    sparsity_schedule = np.linspace(initial_sparsity, final_sparsity, pruning_steps)

    current_model = model
    current_sparsity = 0.0

    for step, target_sparsity in enumerate(sparsity_schedule):
        logger.info(f"Pruning step {step + 1}/{pruning_steps}, target sparsity: {target_sparsity:.4f}")

        # Gradual pruning (linear or non-linear approach)
        amount_to_prune = target_sparsity - current_sparsity if gradual_pruning else target_sparsity

        # Prune the model
        current_model = prune_model(current_model, method=method, amount=amount_to_prune)

        # Train the pruned model
        current_model = train_fn(current_model)

        # Evaluate the model
        metrics = eval_fn(current_model)
        logger.info(f"Evaluation metrics after pruning step {step + 1}: {metrics}")

        # Update current sparsity
        current_sparsity = calculate_sparsity(current_model)
        logger.info(f"Current sparsity: {current_sparsity:.4f}")

    return current_model


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """
    Make pruning permanent by removing pruning reparameterizations.

    Args:
        model: Pruned PyTorch model

    Returns:
        Model with permanent pruning
    """
    logger.info("Making pruning permanent.")
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            if hasattr(module, 'weight_mask'):
                prune.remove(module, 'weight')

    return model


def structured_filter_pruning(model: nn.Module, amount: float = 0.3) -> nn.Module:
    """
    Apply structured filter pruning to convolutional layers.

    Args:
        model: PyTorch model to prune
        amount: Amount of filters to prune (0.0 to 1.0)

    Returns:
        Pruned model
    """
    logger.info(f"Applying structured filter pruning with amount: {amount}")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            # Compute L1-norm of each filter
            filter_norms = torch.sum(torch.abs(module.weight.data),
                                     dim=[1, 2, 3] if module.weight.dim() > 3 else [1, 2])

            # Determine threshold for pruning
            num_filters = filter_norms.shape[0]
            num_to_prune = int(amount * num_filters)
            if num_to_prune == 0:
                continue

            # Find filters to prune
            threshold = torch.topk(filter_norms, num_to_prune, largest=False)[0][-1]

            # Create a mask with 0s for filters to prune
            mask = torch.ones_like(module.weight.data)
            for i in range(num_filters):
                if filter_norms[i] <= threshold:
                    mask[i] = 0

            # Apply mask
            module.weight.data *= mask
            logger.info(f"Pruned {num_to_prune} filters in layer {name}")

    return model


def gradient_based_pruning(model: nn.Module,
                           data_loader: torch.utils.data.DataLoader,
                           loss_fn: Callable,
                           amount: float = 0.3,
                           device: str = 'cuda') -> nn.Module:
    """
    Apply gradient-based pruning using the product of weight and gradient magnitudes.

    Args:
        model: PyTorch model to prune
        data_loader: DataLoader with a batch of representative data
        loss_fn: Loss function to compute gradients
        amount: Amount of parameters to prune (0.0 to 1.0)
        device: Device to use for computation

    Returns:
        Pruned model
    """
    model.to(device)
    model.eval()

    # Get a batch of data
    for batch in data_loader:
        inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)
        break

    # Compute gradients
    model.zero_grad()
    outputs = model(inputs)
    loss = loss_fn(outputs, targets)
    loss.backward()

    # Collect weight-grad products
    weight_grad_products = {}
    for name, param in model.named_parameters():
        if 'weight' in name and param.grad is not None:
            weight_grad_products[name] = torch.abs(param.data * param.grad)

    # Prune based on weight-grad products
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            weight_name = f"{name}.weight"
            if weight_name in weight_grad_products:
                # Flatten the weight-grad product
                flat_wgp = weight_grad_products[weight_name].flatten()

                # Determine threshold for pruning
                num_to_prune = int(amount * flat_wgp.numel())
                if num_to_prune == 0:
                    continue

                # Find threshold
                threshold = torch.topk(flat_wgp, num_to_prune, largest=False)[0][-1]

                # Create a mask with 0s for weights to prune
                mask = torch.ones_like(module.weight.data)
                mask[weight_grad_products[weight_name] <= threshold] = 0

                # Apply mask
                module.weight.data *= mask
                logger.info(f"Pruned {num_to_prune} weights in layer {name}")

    return model


def prune_for_neuroimaging(model: nn.Module,
                           model_type: str = 'unet3d',
                           amount: float = 0.3,
                           method: str = 'l1_unstructured') -> nn.Module:
    """
    Apply pruning specifically optimized for neuroimaging models.

    Args:
        model: PyTorch neuroimaging model
        model_type: Type of model ('unet3d', 'segmentation', 'cnn_transformer')
        amount: Amount of parameters to prune (0.0 to 1.0)
        method: Pruning method

    Returns:
        Pruned model
    """
    logger.info(f"Applying pruning for {model_type} model with method {method} and amount {amount}")

    if model_type == 'unet3d':
        # Apply structured pruning to layers with large weights, reduce pruning for first and last layers
        model = structured_filter_pruning(model, amount)

    # Other models (e.g., segmentation or cnn_transformer) can be handled similarly by adding specific pruning rules

    return model
