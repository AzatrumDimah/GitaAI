"""
Fix translations in verses_expanded.json using GPT-5 nano.
Replaces translation field with literal translation for all verses.
"""
import json
import time
import os
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Configuration
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = 'gpt-5-nano'
INPUT_FILE = 'verses_expanded.json'
OUTPUT_FILE = 'verses_expanded.json'
BATCH_SIZE = 1  # Process one at a time for accuracy
WAIT_TIME = 1  # Rate limit protection

if not API_KEY:
    print("Error: OPENAI_API_KEY not found in .env file.")
    exit()

client = OpenAI(api_key=API_KEY)


def get_literal_translation(verse):
    """Get literal translation for a verse using GPT-5 nano."""
    sanskrit = verse.get('sanskrit', '')
    transliteration = verse.get('transliteration', '')
    
    prompt = f"""You are an expert on the Bhagavad Gita. I need a direct, literal translation of this verse.

Sanskrit: {sanskrit}
Transliteration: {transliteration}

Provide ONLY a direct, literal translation of the complete Sanskrit verse. This should be a straightforward, word-for-word or phrase-by-phrase translation that accurately reflects the meaning of the Sanskrit text. Return ONLY the translation text, no JSON, no explanations, no additional formatting."""

    try:
        # Try Responses API first
        if hasattr(client, "responses"):
            try:
                response = client.responses.create(
                    model=MODEL_NAME,
                    input=[
                        {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only the translation text."},
                        {"role": "user", "content": prompt}
                    ]
                )
                if hasattr(response, "output_text") and isinstance(response.output_text, str):
                    text = response.output_text
                elif hasattr(response, "output") and response.output:
                    if isinstance(response.output, list):
                        text = response.output[0].content if hasattr(response.output[0], 'content') else str(response.output[0])
                    else:
                        text = str(response.output)
                if text:
                    return text.strip()
            except Exception:
                pass
        
        # Fallback to Chat Completions API
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only the translation text."},
                {"role": "user", "content": prompt}
            ]
        )
        text = response.choices[0].message.content.strip()
        
        # Clean up any markdown or formatting
        if text.startswith("```"):
            text = text.split("```")[1].split("```")[0].strip()
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        
        return text
        
    except Exception as e:
        print(f"  Error: {e}")
        return None


def main():
    print("="*80)
    print("Fixing Translations in verses_expanded.json")
    print("="*80)
    
    # Load verses
    print(f"\nLoading {INPUT_FILE}...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    verses = data.get('verses', [])
    print(f"Loaded {len(verses)} verses")
    
    # Check for existing progress
    updated_count = 0
    skipped_count = 0
    error_count = 0
    
    try:
        for idx, verse in enumerate(tqdm(verses, desc="Processing verses"), 1):
            verse_id = verse.get('id', 'N/A')
            
            # Check if translation needs fixing
            current_translation = verse.get('translation', '')
            
            # Skip if translation is already a string and looks complete
            if isinstance(current_translation, str) and len(current_translation) > 20:
                # Check if it's a proper translation (not just a fragment)
                if not current_translation.startswith('UNABLE') and 'error' not in current_translation.lower():
                    skipped_count += 1
                    continue
            
            # If translation is a dict, extract literal_phrase_translation if available
            if isinstance(current_translation, dict):
                if 'literal_phrase_translation' in current_translation:
                    verse['translation'] = current_translation['literal_phrase_translation']
                    updated_count += 1
                    print(f"\n[{idx}/{len(verses)}] {verse_id}: Extracted from dict")
                    continue
            
            # Get new literal translation from GPT-5 nano
            print(f"\n[{idx}/{len(verses)}] {verse_id}: Getting literal translation...", end=" ", flush=True)
            new_translation = get_literal_translation(verse)
            
            if new_translation:
                verse['translation'] = new_translation
                updated_count += 1
                print(f"✓ Updated")
            else:
                error_count += 1
                print(f"✗ Failed")
            
            # Progressive save every 10 verses
            if idx % 10 == 0:
                with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"  Progress saved ({idx}/{len(verses)})")
            
            time.sleep(WAIT_TIME)
            
    except KeyboardInterrupt:
        print("\n[!] Script stopped by user. Saving progress...")
    
    # Final save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("Translation Fix Complete!")
    print("="*80)
    print(f"Total verses: {len(verses)}")
    print(f"Updated: {updated_count}")
    print(f"Skipped (already good): {skipped_count}")
    print(f"Errors: {error_count}")
    print(f"\nOutput saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()


