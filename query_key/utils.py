"""
Shared utilities for bi-encoder training.
"""
import json
import random
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
from openai import OpenAI
from dotenv import load_dotenv
import os
import time
from pathlib import Path

# Get project root directory (parent of query_key)
PROJECT_ROOT = Path(__file__).parent.parent

load_dotenv()

# Embedding model for phrases
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

# Initialize OpenAI client
API_KEY = os.getenv('OPENAI_API_KEY')
client = OpenAI(api_key=API_KEY) if API_KEY else None


def load_combined_dataset(filepath: str = "combined_dataset_curated.json") -> List[Dict]:
    """Load the curated dataset with phrases, verses, and stories.
    
    The curated dataset contains only main phrases (no alternate phrases).
    Each entry has: phrase, verses (list of verse IDs), stories (list of story keys).
    """
    # Resolve path relative to project root
    full_path = PROJECT_ROOT / filepath if not Path(filepath).is_absolute() else Path(filepath)
    with open(full_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    phrases = data.get('phrases', [])
    
    # Filter to only use main phrases (skip any alternate phrases if they exist)
    # The curated dataset should already only have main phrases, but just in case
    filtered_phrases = []
    for entry in phrases:
        # Only include entries that have a 'phrase' field (main phrases)
        if 'phrase' in entry and 'verses' in entry:
            filtered_phrases.append(entry)
    
    return filtered_phrases


def load_verse_embeddings(filepath: str = "verse_embeddings_dict.json") -> Dict[str, List[float]]:
    """Load verse embeddings."""
    # Resolve path relative to project root
    full_path = PROJECT_ROOT / filepath if not Path(filepath).is_absolute() else Path(filepath)
    with open(full_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('embeddings', {})


def load_story_embeddings(filepath: str = "story_embeddings_dict.json") -> Dict[str, List[float]]:
    """Load story embeddings (3072-dim)."""
    # Resolve path relative to project root
    full_path = PROJECT_ROOT / filepath if not Path(filepath).is_absolute() else Path(filepath)
    with open(full_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('embeddings', {})


def load_phrase_embeddings(filepath: str = "phrase_embeddings_dict.json") -> Dict[str, List[float]]:
    """Load phrase embeddings (1536-dim)."""
    # Resolve path relative to project root
    full_path = PROJECT_ROOT / filepath if not Path(filepath).is_absolute() else Path(filepath)
    with open(full_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('embeddings', {})


def get_phrase_embedding(phrase: str, cache: Dict[str, List[float]] = None) -> List[float]:
    """
    Get embedding for a phrase using text-embedding-3-small.
    Uses cache if provided.
    """
    if cache is not None and phrase in cache:
        return cache[phrase]
    
    if client is None:
        raise ValueError("OPENAI_API_KEY not set. Cannot generate embeddings.")
    
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=phrase
    )
    embedding = response.data[0].embedding
    
    if cache is not None:
        cache[phrase] = embedding
    
    return embedding


def project_story_embeddings(story_embeddings_3072: Dict[str, List[float]]) -> Dict[str, np.ndarray]:
    """
    Project 3072-dim story embeddings to 1536-dim using PCA or simple averaging.
    For simplicity, we'll use the first 1536 dimensions (or average pairs).
    """
    # Simple approach: take first 1536 dimensions
    # Alternative could be learned projection, but for now this is simpler
    projected = {}
    for key, emb in story_embeddings_3072.items():
        # Option: Just take first 1536 dims (fastest)
        # Or average pairs: np.mean(emb.reshape(-1, 2), axis=1)
        if len(emb) == 3072:
            # Take every other dimension and average with neighbor (better than just slicing)
            emb_array = np.array(emb)
            # Average pairs: [0,1], [2,3], ... -> gives 1536 values
            projected[key] = (emb_array[::2] + emb_array[1::2]) / 2.0
        else:
            projected[key] = np.array(emb[:EMBEDDING_DIM])
    
    return projected


def count_key_occurrences(phrases: List[Dict], key_type: str) -> Counter:
    """
    Count how many times each verse/story appears across all phrases.
    key_type: 'verses' or 'stories'
    """
    counter = Counter()
    for phrase_entry in phrases:
        keys = phrase_entry.get(key_type, [])
        counter.update(keys)
    return counter


def calculate_balanced_weights(phrases: List[Dict], key_type: str, epsilon: float = 1e-6) -> Dict[str, float]:
    """
    Calculate inverse frequency weights for balanced sampling.
    Returns dict mapping phrase index to weight.
    """
    key_counts = count_key_occurrences(phrases, key_type)
    
    # Calculate inverse frequency weights for each key
    key_weights = {key: 1.0 / (count + epsilon) for key, count in key_counts.items()}
    
    # For each phrase, use the minimum weight among its associated keys
    phrase_weights = {}
    for i, phrase_entry in enumerate(phrases):
        keys = phrase_entry.get(key_type, [])
        if keys:
            # Use minimum weight (favors phrases with rare keys)
            phrase_weights[i] = min(key_weights.get(k, 1.0) for k in keys)
        else:
            phrase_weights[i] = 0.0
    
    return phrase_weights


def sample_phrase_randomly(phrase_entry: Dict) -> str:
    """
    Randomly select either the main phrase or one of its alternate phrases.
    """
    main_phrase = phrase_entry.get('phrase', '')
    alternates = phrase_entry.get('alternate phrases', [])
    
    all_phrases = [main_phrase] + alternates
    return random.choice(all_phrases)


def sample_negatives(
    positive_key: str,
    all_keys: List[str],
    num_negatives: int = 3
) -> List[str]:
    """
    Sample negative keys (verses/stories) that are not the positive key.
    """
    available_negatives = [k for k in all_keys if k != positive_key]
    if len(available_negatives) < num_negatives:
        # If not enough negatives, repeat some
        return random.choices(available_negatives, k=num_negatives)
    return random.sample(available_negatives, num_negatives)


def create_training_pairs(
    phrases: List[Dict],
    key_type: str,
    phrase_embeddings_cache: Dict[str, List[float]],
    key_embeddings: Dict,
    num_samples: int = None,
    balanced: bool = True
) -> List[Tuple]:
    """
    Create training pairs with balanced sampling.
    Returns list of (phrase_embedding, positive_key, negative_keys) tuples.
    
    key_type: 'verses' or 'stories'
    key_embeddings: Dict with keys as verse/story IDs and values as embeddings (list or numpy array)
    """
    all_keys = list(key_embeddings.keys())
    
    # Calculate weights for balanced sampling
    if balanced:
        phrase_weights = calculate_balanced_weights(phrases, key_type)
        indices = list(range(len(phrases)))
        weights = [phrase_weights[i] for i in indices]
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            probs = [w / total_weight for w in weights]
        else:
            probs = None
    else:
        indices = list(range(len(phrases)))
        probs = None
    
    # Determine number of samples
    if num_samples is None:
        num_samples = len(phrases) * 5  # Default: 5 samples per phrase on average
    
    training_pairs = []
    
    for _ in range(num_samples):
        # Sample phrase index
        if probs:
            phrase_idx = np.random.choice(indices, p=probs)
        else:
            phrase_idx = random.choice(indices)
        
        phrase_entry = phrases[phrase_idx]
        keys = phrase_entry.get(key_type, [])
        
        if not keys:
            continue
        
        # Use only the main phrase (skip alternate phrases)
        selected_phrase = phrase_entry['phrase']
        
        # Get phrase embedding
        phrase_emb = get_phrase_embedding(selected_phrase, phrase_embeddings_cache)
        
        # Sample a positive key (ensure it exists in key_embeddings)
        valid_keys = [k for k in keys if k in key_embeddings]
        if not valid_keys:
            continue
        positive_key = random.choice(valid_keys)
        
        # Sample negative keys
        negative_keys = sample_negatives(positive_key, all_keys, num_negatives=3)
        
        training_pairs.append((phrase_emb, positive_key, negative_keys))
    
    return training_pairs


def contrastive_loss(
    query_emb: np.ndarray,
    positive_key_emb: np.ndarray,
    negative_key_embs: List[np.ndarray],
    temperature: float = 1.0
) -> float:
    """
    Compute contrastive loss (softmax cross-entropy).
    
    Loss = -log(exp(sim_pos / temp) / (exp(sim_pos / temp) + sum(exp(sim_neg_i / temp))))
    """
    # Compute similarities (dot product for normalized embeddings)
    sim_pos = np.dot(query_emb, positive_key_emb)
    sim_negs = [np.dot(query_emb, neg_emb) for neg_emb in negative_key_embs]
    
    # Scale by temperature
    sim_pos_scaled = sim_pos / temperature
    sim_negs_scaled = [s / temperature for s in sim_negs]
    
    # Compute softmax
    exp_pos = np.exp(sim_pos_scaled)
    exp_negs = [np.exp(s) for s in sim_negs_scaled]
    denominator = exp_pos + sum(exp_negs)
    
    # Negative log likelihood
    loss = -np.log(exp_pos / (denominator + 1e-10))
    
    return loss


def split_train_val(phrases: List[Dict], val_ratio: float = 0.1) -> Tuple[List[Dict], List[Dict]]:
    """
    Split phrases into train and validation sets.
    If a phrase entry goes to validation, ALL its alternate phrases also go to validation.
    Ensures no data leakage between train/val.
    Splits at phrase entry level (each entry = main phrase + alternates + verses/stories).
    """
    # Shuffle phrase entries (each entry = main phrase + alternates + verses/stories)
    phrases_copy = phrases.copy()
    random.shuffle(phrases_copy)
    
    # Split at phrase entry level (not individual phrase text level)
    split_idx = int(len(phrases_copy) * (1 - val_ratio))
    train_phrases = phrases_copy[:split_idx]
    val_phrases = phrases_copy[split_idx:]
    
    return train_phrases, val_phrases

