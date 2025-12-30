"""
Training script for story bi-encoder model.
"""
import json
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import pickle
import os

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from tinygrad import Tensor
from tinygrad.nn import optim

# Enable training mode for optimizer
Tensor.training = True
from query_key.bi_encoder_story import KeyQueryModel
from query_key.utils import (
    load_combined_dataset,
    load_story_embeddings,
    load_phrase_embeddings,
    project_story_embeddings,
    get_phrase_embedding,
    create_training_pairs,
    split_train_val,
    contrastive_loss
)

# Training hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EPOCHS = 100
TEMPERATURE = 0.07  # Typical range: 0.05-0.2 for better contrastive learning
NUM_SAMPLES_PER_EPOCH = 2000  # Number of training samples per epoch

def prepare_batch(pairs_batch, phrase_embeddings_cache, story_embeddings_1536):
    """Prepare a batch for training."""
    query_embs = []
    positive_keys = []
    negative_keys_list = []
    
    for phrase_emb, pos_key, neg_keys in pairs_batch:
        query_embs.append(phrase_emb)
        positive_keys.append(pos_key)
        negative_keys_list.append(neg_keys)
    
    # Convert to numpy arrays
    query_embs = np.array(query_embs, dtype=np.float32)
    
    # Get embeddings for positive and negative keys (already 1536-dim)
    positive_embs = np.array([story_embeddings_1536[k] for k in positive_keys], dtype=np.float32)
    negative_embs_1 = np.array([story_embeddings_1536[k] for k in [n[0] for n in negative_keys_list]], dtype=np.float32)
    negative_embs_2 = np.array([story_embeddings_1536[k] for k in [n[1] for n in negative_keys_list]], dtype=np.float32)
    negative_embs_3 = np.array([story_embeddings_1536[k] for k in [n[2] for n in negative_keys_list]], dtype=np.float32)
    
    return query_embs, positive_embs, negative_embs_1, negative_embs_2, negative_embs_3


def compute_loss(model, query_embs, pos_embs, neg_embs_1, neg_embs_2, neg_embs_3, temperature=TEMPERATURE):
    """Compute contrastive loss for a batch."""
    # Convert to Tensor
    queries = Tensor(query_embs)
    pos_keys = Tensor(pos_embs)
    neg_keys_1 = Tensor(neg_embs_1)
    neg_keys_2 = Tensor(neg_embs_2)
    neg_keys_3 = Tensor(neg_embs_3)
    
    # Encode
    q_encoded = model.encode_query(queries)
    pos_encoded = model.encode_key(pos_keys)
    neg_encoded_1 = model.encode_key(neg_keys_1)
    neg_encoded_2 = model.encode_key(neg_keys_2)
    neg_encoded_3 = model.encode_key(neg_keys_3)
    
    # Compute similarities (dot product)
    sim_pos = (q_encoded * pos_encoded).sum(axis=-1)
    sim_neg_1 = (q_encoded * neg_encoded_1).sum(axis=-1)
    sim_neg_2 = (q_encoded * neg_encoded_2).sum(axis=-1)
    sim_neg_3 = (q_encoded * neg_encoded_3).sum(axis=-1)
    
    # Scale by temperature
    sim_pos_scaled = sim_pos / temperature
    sim_neg_1_scaled = sim_neg_1 / temperature
    sim_neg_2_scaled = sim_neg_2 / temperature
    sim_neg_3_scaled = sim_neg_3 / temperature
    
    # InfoNCE loss: -log(exp(s_pos/t) / (exp(s_pos/t) + sum(exp(s_neg/t))))
    # Computed as: -(s_pos/t - log(exp(s_pos/t) + sum(exp(s_neg/t))))
    exp_pos = sim_pos_scaled.exp()
    exp_negs = sim_neg_1_scaled.exp() + sim_neg_2_scaled.exp() + sim_neg_3_scaled.exp()
    denom = exp_pos + exp_negs + 1e-10
    loss = -(sim_pos_scaled - denom.log()).mean()
    
    return loss


def train_epoch(model, optimizer, train_pairs, phrase_embeddings_cache, story_embeddings_1536):
    """Train for one epoch."""
    total_loss = 0.0
    num_batches = 0
    
    # Shuffle training pairs
    random.shuffle(train_pairs)
    
    # Process in batches
    for i in tqdm(range(0, len(train_pairs), BATCH_SIZE), desc="Training batches"):
        batch_pairs = train_pairs[i:i+BATCH_SIZE]
        
        if len(batch_pairs) < BATCH_SIZE:
            break  # Use remaining samples next epoch instead of discarding
        
        # Prepare batch
        query_embs, pos_embs, neg_embs_1, neg_embs_2, neg_embs_3 = prepare_batch(
            batch_pairs, phrase_embeddings_cache, story_embeddings_1536
        )
        
        # Forward pass and compute loss
        optimizer.zero_grad()
        loss = compute_loss(model, query_embs, pos_embs, neg_embs_1, neg_embs_2, neg_embs_3)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.numpy().item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def main():
    print("Loading data...")
    phrases = load_combined_dataset()
    story_embeddings_3072 = load_story_embeddings()
    
    print(f"Loaded {len(phrases)} phrases")
    print(f"Loaded {len(story_embeddings_3072)} story embeddings (3072-dim)")
    
    # Project story embeddings from 3072-dim to 1536-dim
    print("Projecting story embeddings from 3072-dim to 1536-dim...")
    story_embeddings_1536 = project_story_embeddings(story_embeddings_3072)
    print(f"Projected to {len(story_embeddings_1536)} story embeddings (1536-dim)")
    
    # Load or generate phrase embeddings cache
    print("Loading phrase embeddings...")
    try:
        phrase_embeddings_cache = load_phrase_embeddings()
        print(f"Loaded {len(phrase_embeddings_cache)} phrase embeddings from file")
        # Verify embedding dimension
        sample_emb = next(iter(phrase_embeddings_cache.values()))
        assert len(sample_emb) == 1536, f"Expected 1536-dim embeddings, got {len(sample_emb)}-dim"
        print("✓ Embedding dimension verified: 1536")
    except FileNotFoundError:
        print("Phrase embeddings file not found. Generating embeddings...")
        phrase_embeddings_cache = {}
        all_phrases_set = set()
        for phrase_entry in phrases:
            all_phrases_set.add(phrase_entry['phrase'])
        
        print(f"Generating embeddings for {len(all_phrases_set)} unique phrases...")
        for phrase in tqdm(all_phrases_set, desc="Embedding phrases"):
            get_phrase_embedding(phrase, phrase_embeddings_cache)
    
    # Use all phrases for training (no validation split)
    train_phrases = phrases
    print(f"Training with all {len(train_phrases)} phrases")
    
    # Initialize model (now uses input_dim=1536)
    print("Initializing model...")
    model = KeyQueryModel(input_dim=1536, proj_dim=256, hidden_dim=32)
    params = model.parameters()
    print(f"Model has {len(params)} parameter tensors")
    if len(params) == 0:
        raise RuntimeError("Model has no parameters! Check model definition.")
    optimizer = optim.Adam(params, lr=LEARNING_RATE)
    
    # Create models directory
    models_dir = Path("query_key/models/story_model")
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models will be saved to: {models_dir}")
    
    # Training loop
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        
        # Create training pairs for this epoch
        # create_training_pairs only uses the keys, not the embeddings themselves
        train_pairs = create_training_pairs(
            train_phrases,
            'stories',
            phrase_embeddings_cache,
            story_embeddings_1536,  # Pass as-is (dict of numpy arrays)
            num_samples=NUM_SAMPLES_PER_EPOCH,
            balanced=True
        )
        
        # Train
        avg_loss = train_epoch(model, optimizer, train_pairs, phrase_embeddings_cache, story_embeddings_1536)
        print(f"Train loss: {avg_loss:.4f}")
        
        # Save last model (after each epoch)
        last_model_path = models_dir / "last_model.pkl"
        state_dict = {
            'query_proj.weight': model.query_proj.weight.numpy(),
            'key_fc1.weight': model.key_fc1.weight.numpy(),
            'key_fc1.bias': model.key_fc1.bias.numpy() if model.key_fc1.bias is not None else None,
            'key_fc2.weight': model.key_fc2.weight.numpy(),
            'key_fc2.bias': model.key_fc2.bias.numpy() if model.key_fc2.bias is not None else None,
            'epoch': epoch + 1,
            'train_loss': avg_loss,
        }
        with open(last_model_path, 'wb') as f:
            pickle.dump(state_dict, f)
        print(f"Saved last model: {last_model_path}")
    
    print("\nTraining completed!")
    print(f"Last model saved: {last_model_path}")


if __name__ == "__main__":
    main()

