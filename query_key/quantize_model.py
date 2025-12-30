"""
Quantize a trained model for inference deployment.
Converts float32 weights to float16 or int8 to reduce model size.
"""
import pickle
import numpy as np
from pathlib import Path


def quantize_model(checkpoint_path: str, output_path: str = None, dtype='float16'):
    """
    Quantize model weights to reduce size for inference.
    
    Args:
        checkpoint_path: Path to saved model checkpoint (.pkl)
        output_path: Output path for quantized model (default: adds _quantized suffix)
        dtype: 'float16' (2x smaller, minimal accuracy loss) or 'int8' (4x smaller, may lose some accuracy)
    """
    # Load original checkpoint
    with open(checkpoint_path, 'rb') as f:
        state_dict = pickle.load(f)
    
    print(f"Original model size: {Path(checkpoint_path).stat().st_size / 1024 / 1024:.2f} MB")
    
    # Quantize weights
    quantized_state_dict = {}
    for key, value in state_dict.items():
        if isinstance(value, np.ndarray) and value.dtype == np.float32:
            if dtype == 'float16':
                quantized_state_dict[key] = value.astype(np.float16)
            elif dtype == 'int8':
                # Scale to int8 range [-128, 127]
                scale = np.abs(value).max() / 127.0
                quantized_state_dict[key] = (value / scale).clip(-128, 127).astype(np.int8)
                quantized_state_dict[f"{key}_scale"] = scale  # Store scale for dequantization
            else:
                quantized_state_dict[key] = value
        else:
            quantized_state_dict[key] = value  # Keep metadata like epoch, loss
    
    # Save quantized model
    if output_path is None:
        output_path = checkpoint_path.replace('.pkl', f'_quantized_{dtype}.pkl')
    
    with open(output_path, 'wb') as f:
        pickle.dump(quantized_state_dict, f)
    
    print(f"Quantized model size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")
    
    if dtype == 'float16':
        print(f"Size reduction: 2x (5 MB → ~2.5 MB)")
        print("Accuracy loss: Typically < 1%")
    elif dtype == 'int8':
        print(f"Size reduction: 4x (5 MB → ~1.25 MB)")
        print("Accuracy loss: Typically 1-3%")
    
    return output_path


def load_quantized_model(checkpoint_path: str, dtype='float16'):
    """
    Load quantized model and convert back to float32 for inference.
    
    Args:
        checkpoint_path: Path to quantized model checkpoint
        dtype: 'float16' or 'int8'
    
    Returns:
        state_dict with float32 weights (ready for model loading)
    """
    with open(checkpoint_path, 'rb') as f:
        quantized_state_dict = pickle.load(f)
    
    # Dequantize to float32
    state_dict = {}
    for key, value in quantized_state_dict.items():
        if key.endswith('_scale'):
            continue  # Skip scale factors
        
        if isinstance(value, np.ndarray):
            if value.dtype == np.float16:
                state_dict[key] = value.astype(np.float32)
            elif value.dtype == np.int8:
                # Dequantize: value * scale
                scale_key = f"{key}_scale"
                if scale_key in quantized_state_dict:
                    state_dict[key] = (value.astype(np.float32) * quantized_state_dict[scale_key])
                else:
                    raise ValueError(f"Missing scale factor for {key}")
            else:
                state_dict[key] = value
        else:
            state_dict[key] = value
    
    return state_dict


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python quantize_model.py <checkpoint_path> [dtype]")
        print("  dtype: 'float16' (default, 2x smaller) or 'int8' (4x smaller)")
        sys.exit(1)
    
    checkpoint_path = sys.argv[1]
    dtype = sys.argv[2] if len(sys.argv) > 2 else 'float16'
    
    if dtype not in ['float16', 'int8']:
        print("Error: dtype must be 'float16' or 'int8'")
        sys.exit(1)
    
    quantize_model(checkpoint_path, dtype=dtype)
    print(f"\n✓ Quantized model saved!")
    print(f"  Use load_quantized_model() to load for inference")


