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
INPUT_FILE = "verses.json"
OUTPUT_FILE = "verse_embeddings_dict.json"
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
def build_embedding_text(verse: dict) -> str:
    """
    Construct a meaning-rich text for embedding.
    """
    parts = [f"Verse {verse['id']}."]
    if verse.get("translation"):
        parts.append(f"Translation: {verse['translation']}")
    if verse.get("explanation"):
        parts.append(f"Explanation: {verse['explanation']}")
    return " ".join(parts)


def get_embedding(text: str) -> list[float]:
    """
    Fetch GPT-3.5 embedding for given text.
    """
    response = client.embeddings.create(
        model=OPENAI_MODEL,
        input=text
    )
    return response.data[0].embedding


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    # Load verses
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        verses = json.load(f)["verses"]

    verse_embeddings = {}

    for verse in tqdm(verses, desc="Embedding verses"):
        verse_id = verse["id"]
        text = build_embedding_text(verse)

        embedding = get_embedding(text)
        verse_embeddings[verse_id] = embedding

        time.sleep(SLEEP_SECONDS)

    # Save output
    output = {
        "model": OPENAI_MODEL,
        "dimension": len(next(iter(verse_embeddings.values()))),
        "embeddings": verse_embeddings
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f)

    print(f"\nSaved embeddings for {len(verse_embeddings)} verses to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
