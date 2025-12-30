import json
import time
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
import os
# -----------------------------
# CONFIG
# -----------------------------
OPENAI_MODEL = "text-embedding-3-large"
INPUT_FILE = "stories.json"
OUTPUT_FILE = "story_embeddings_dict.json"
SLEEP_SECONDS = 0.2  # adjust if needed

load_dotenv()

API_KEY = os.getenv('OPENAI_API_KEY')
# -----------------------------
# INIT OPENAI CLIENT
# -----------------------------
client = OpenAI(api_key=API_KEY)  # uses OPENAI_API_KEY env variable

# -----------------------------
# HELPERS
# -----------------------------
def build_embedding_text(story: dict) -> str:
    """
    Construct a meaning-rich text for story embedding.
    """
    parts = [
        f"Story title: {story['title']}.",
        story["text"]
    ]
    return " ".join(parts)


def get_embedding(text: str) -> list[float]:
    """
    Fetch GPT embedding for given text.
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
    # Load stories
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        stories = json.load(f)["stories"]

    story_embeddings = {}

    for story in tqdm(stories, desc="Embedding stories"):
        story_key = story["key"]
        text = build_embedding_text(story)

        embedding = get_embedding(text)
        story_embeddings[story_key] = embedding

        time.sleep(SLEEP_SECONDS)

    # Save output
    output = {
        "model": OPENAI_MODEL,
        "dimension": len(next(iter(story_embeddings.values()))),
        "embeddings": story_embeddings
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f)

    print(f"\nSaved embeddings for {len(story_embeddings)} stories to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
