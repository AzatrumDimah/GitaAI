"""
Helper to load trained model for inference (supports quantized models).
"""
import pickle
import numpy as np
from pathlib import Path
from query_key.bi_encoder_verse import KeyQueryModel
from tinygrad import Tensor


def load_model(checkpoint_path: str):
    """
    Load a model from checkpoint (handles both regular and quantized models).
    
    Args:
        checkpoint_path: Path to model checkpoint (.pkl)
    
    Returns:
        model: Loaded and initialized model
        metadata: Dictionary with epoch, loss, etc.
    """
    with open(checkpoint_path, 'rb') as f:
        state_dict = pickle.load(f)
    
    # Check if quantized (int8 models have scale factors)
    is_quantized_int8 = any(k.endswith('_scale') for k in state_dict.keys())
    
    if is_quantized_int8:
        # Dequantize int8 model
        dequantized = {}
        for key, value in state_dict.items():
            if key.endswith('_scale'):
                continue
            if isinstance(value, np.ndarray) and value.dtype == np.int8:
                scale_key = f"{key}_scale"
                dequantized[key] = (value.astype(np.float32) * state_dict[scale_key])
            elif isinstance(value, np.ndarray) and value.dtype == np.float16:
                dequantized[key] = value.astype(np.float32)
            else:
                dequantized[key] = value
        state_dict = dequantized
    
    # Extract metadata
    metadata = {k: v for k, v in state_dict.items() if k not in [
        'query_proj.weight', 'key_fc1.weight', 'key_fc1.bias',
        'key_fc2.weight', 'key_fc2.bias'
    ]}
    
    # Initialize model
    model = KeyQueryModel(input_dim=1536, proj_dim=256, hidden_dim=32)
    
    # Load weights (tinygrad Linear layers store weights directly)
    model.query_proj.weight.data = Tensor(state_dict['query_proj.weight'])
    
    model.key_fc1.weight.data = Tensor(state_dict['key_fc1.weight'])
    if state_dict.get('key_fc1.bias') is not None:
        model.key_fc1.bias.data = Tensor(state_dict['key_fc1.bias'])
    
    model.key_fc2.weight.data = Tensor(state_dict['key_fc2.weight'])
    if state_dict.get('key_fc2.bias') is not None:
        model.key_fc2.bias.data = Tensor(state_dict['key_fc2.bias'])
    
    print(f"✓ Loaded model from {checkpoint_path}")
    if metadata:
        print(f"  Epoch: {metadata.get('epoch', 'N/A')}, Loss: {metadata.get('loss', 'N/A'):.4f}")
    
    return model, metadata


def model_inference_example():
    """Example of using loaded model for inference."""
    # Load model
    checkpoint_path = "query_key/verse_model_epoch_1_loss_0.8234.pkl"
    if not Path(checkpoint_path).exists():
        print(f"Model not found: {checkpoint_path}")
        return
    
    model, metadata = load_model(checkpoint_path)
    
    # Example: encode a query
    from query_key.utils import get_phrase_embedding
    phrase = "I am feeling lost and need guidance"
    phrase_emb = get_phrase_embedding(phrase)
    
    # Encode query
    query_tensor = Tensor(np.array([phrase_emb], dtype=np.float32))
    query_encoded = model.encode_query(query_tensor)
    
    print(f"\n✓ Query encoded to shape: {query_encoded.shape}")
    print(f"  You can now compute similarity with verse embeddings using model.score()")


if __name__ == "__main__":
    model_inference_example()

