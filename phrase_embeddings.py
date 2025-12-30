import json
import time
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
import os
# -----------------------------
# CONFIG
# -----------------------------
OPENAI_MODEL = "text-embedding-3-small"
INPUT_FILE = "combined_dataset_with_alternates.json"
OUTPUT_FILE = "phrase_embeddings_dict.json"
BATCH_SIZE = 100  # OpenAI supports up to 2048 strings per batch, but 100 is safer
SLEEP_SECONDS = 0.2  # avoid rate limits
load_dotenv()

API_KEY = os.getenv('OPENAI_API_KEY')
# -----------------------------
# INIT OPENAI CLIENT
# -----------------------------
client = OpenAI(api_key=API_KEY)  # uses OPENAI_API_KEY env variable

# -----------------------------
# HELPERS
# -----------------------------
def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Fetch GPT embeddings for a batch of texts.
    Returns list of embeddings in same order as input texts.
    """
    response = client.embeddings.create(
        model=OPENAI_MODEL,
        input=texts
    )
    # Return embeddings in order
    return [item.embedding for item in response.data]


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    # Load combined dataset
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    phrases_data = dataset.get("phrases", [])
    
    # Collect all unique phrases (main + alternates)
    all_phrases = set()
    for phrase_entry in phrases_data:
        main_phrase = phrase_entry.get("phrase", "")
        if main_phrase:
            all_phrases.add(main_phrase)
        
        alternate_phrases = phrase_entry.get("alternate phrases", [])
        for alt_phrase in alternate_phrases:
            if alt_phrase:
                all_phrases.add(alt_phrase)
    
    # Convert to list to maintain order
    all_phrases_list = sorted(list(all_phrases))
    print(f"Total unique phrases (including alternates): {len(all_phrases_list)}")
    
    phrase_embeddings = {}
    
    # Process in batches
    total_batches = (len(all_phrases_list) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for i in tqdm(range(0, len(all_phrases_list), BATCH_SIZE), desc="Embedding phrases", total=total_batches):
        batch = all_phrases_list[i:i + BATCH_SIZE]
        batch_embeddings = get_embeddings_batch(batch)
        
        # Store embeddings with corresponding phrases
        for phrase, embedding in zip(batch, batch_embeddings):
            phrase_embeddings[phrase] = embedding
        
        # Small delay between batches to avoid rate limits
        if i + BATCH_SIZE < len(all_phrases_list):
            time.sleep(SLEEP_SECONDS)
    
    # Save output
    output = {
        "model": OPENAI_MODEL,
        "dimension": len(next(iter(phrase_embeddings.values()))),
        "embeddings": phrase_embeddings
    }
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    
    print(f"\nSaved embeddings for {len(phrase_embeddings)} phrases to {OUTPUT_FILE}")
    print(f"Embedding dimension: {output['dimension']}")


if __name__ == "__main__":
    main()

