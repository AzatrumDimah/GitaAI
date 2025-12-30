# Training Guide for Bi-Encoder Models

## Prerequisites

Make sure you have all required files:
- ✅ `combined_dataset_with_alternates.json` - Dataset with phrases, verses, and stories
- ✅ `verse_embeddings_dict.json` - Verse embeddings (1536-dim)
- ✅ `story_embeddings_dict.json` - Story embeddings (3072-dim)
- ✅ `phrase_embeddings_dict.json` - Phrase embeddings (1536-dim, optional but recommended)

## Setup

1. **Ensure you have all dependencies installed:**
   ```bash
   pip install tinygrad numpy tqdm openai python-dotenv
   ```

2. **Set up your OpenAI API key** (if phrase embeddings aren't pre-computed):
   Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## Training the Verse Model

Train the bi-encoder model that matches phrases to verses:

```bash
python query_key/train_verse_model.py
```

**What it does:**
- Loads the dataset and verse embeddings
- Generates/caches phrase embeddings (or uses pre-computed if available)
- Creates training pairs with balanced sampling (ensures all verses appear equally)
- Uses contrastive learning with 1:3 positive-to-negative ratio
- Trains for 15 epochs with batch size 32
- Uses Adam optimizer with learning rate 1e-4

**Hyperparameters** (can be modified in `train_verse_model.py`):
- `LEARNING_RATE = 1e-4`
- `BATCH_SIZE = 32`
- `EPOCHS = 15`
- `NUM_SAMPLES_PER_EPOCH = 2000`
- `TEMPERATURE = 1.0`

## Training the Story Model

Train the bi-encoder model that matches phrases to stories:

```bash
python query_key/train_story_model.py
```

**What it does:**
- Loads the dataset and story embeddings (3072-dim)
- Projects story embeddings to 1536-dim to match phrase embeddings
- Generates/caches phrase embeddings (or uses pre-computed if available)
- Creates training pairs with balanced sampling
- Uses contrastive learning with 1:3 positive-to-negative ratio
- Trains for 15 epochs with batch size 32

**Note:** The story model handles dimension mismatch by projecting 3072-dim story embeddings down to 1536-dim.

## Training Process

Both scripts follow this process:

1. **Data Loading**: Loads dataset and embeddings
2. **Phrase Embedding Generation**: Creates embeddings for all unique phrases (main + alternates)
3. **Train/Val Split**: Splits data 80/20 for training and validation
4. **Training Loop**:
   - For each epoch:
     - Creates new training pairs (with balanced sampling)
     - Processes in batches
     - Computes contrastive loss (1 positive + 3 negatives per sample)
     - Updates model weights via backpropagation
     - Tracks best loss

## Model Architecture

Both models use the same architecture:
- **Input dimension**: 1536 (phrase embeddings)
- **Key dimension**: 1536 (verse/story embeddings, story embeddings are projected)
- **Projection dimension**: 256
- **Hidden dimension**: 512

The model consists of:
- Query encoder: Linear projection to 256-dim, normalized
- Key encoder: 2-layer MLP (1536 → 512 → 256) with ReLU, normalized
- Similarity: Dot product between encoded query and key

## Expected Output

During training, you'll see:
```
Loading data...
Loaded 160 phrases
Loaded 182 verse embeddings
Generating/caching phrase embeddings...
Generating embeddings for 1600 unique phrases...
Train: 128, Val: 32

Epoch 1/15
Training batches: 100%|████████| 62/62
Average loss: 0.8234
New best loss: 0.8234

Epoch 2/15
...
```

## Model Checkpoints

Currently, the scripts track the best loss but don't save model weights automatically. To add checkpoint saving, you'll need to implement model serialization for tinygrad (which doesn't have built-in model saving like PyTorch).

## Tips

1. **Use pre-computed phrase embeddings**: Run `python phrase_embeddings.py` first to generate and cache all phrase embeddings, then update the training scripts to load from `phrase_embeddings_dict.json` to avoid API calls during training.

2. **Monitor training**: Watch the loss decrease over epochs. If it plateaus early, you might want to adjust learning rate or increase training samples per epoch.

3. **Adjust hyperparameters**: If training is too slow or fast, adjust `BATCH_SIZE` or `LEARNING_RATE`. If overfitting, reduce `NUM_SAMPLES_PER_EPOCH` or add regularization.

4. **Validation**: Currently validation metrics aren't computed, but you can add validation loss calculation after each epoch to monitor overfitting.


