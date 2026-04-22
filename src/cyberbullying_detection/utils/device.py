"""Device management utilities for PyTorch models."""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def get_device(device: Optional[str] = None) -> torch.device:
    """Get the best available device for PyTorch operations.
    
    Priority: CUDA -> MPS (Apple Silicon) -> CPU
    
    Args:
        device: Optional device specification ("cuda", "mps", "cpu")
        
    Returns:
        PyTorch device object
    """
    if device is not None:
        return torch.device(device)
    
    # Check CUDA availability
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
        return device
    
    # Check MPS availability (Apple Silicon)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device (Apple Silicon)")
        return device
    
    # Fallback to CPU
    device = torch.device("cpu")
    logger.info("Using CPU device")
    return device
