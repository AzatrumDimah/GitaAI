import json
import time
import os
from collections import defaultdict
from openai import OpenAI
from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# Configuration
API_KEY = os.getenv("OPENAI_API_KEY")
INPUT_FILE = 'verses.json'
OUTPUT_FILE = 'verses_expanded.json'
BATCH_SIZE = 4 
WAIT_TIME = 35 
MODEL_NAME = 'gpt-5-mini'

if not API_KEY:
    print("Error: OPENAI_API_KEY not found in .env file.")
    exit()

client = OpenAI(api_key=API_KEY)

def expand_verse_batch(verse_batch):
    """Sends a batch of verses to GPT-5 mini for expansion."""
    prompt = f"""
    You are an expert on the Bhagavad Gita. I am providing a JSON list of verses. 
    For each verse:
    1. Expand 'sanskrit' to the FULL verse (usually two lines/shlokas). If the Sanskrit is already partial, expand it to include the complete verse.
    2. Provide the full 'transliteration' that matches the expanded Sanskrit.
    3. IMPORTANT: Update 'translation' to be a direct, literal translation of the COMPLETE expanded Sanskrit verse. If the Sanskrit was expanded, the translation MUST be updated to translate the entire expanded Sanskrit text, not just the original partial translation. This should be a word-for-word or phrase-by-phrase direct translation that accurately reflects the full Sanskrit text.
    4. Significantly expand 'context' to include the narrative and philosophical setting.
    5. Create a NEW field "detailed_explanation" (80-100 words) focusing on the psychological depth and modern application.
    6. Maintain all other existing fields (id, chapter, verse, relevant_for, feeling, mythology_key) exactly.
    
    Return ONLY valid JSON in the structure: {{"verses": [...]}}
    
    INPUT DATA:
    {json.dumps(verse_batch, indent=2)}
    """
    
    try:
        # Try different model names with fallback
        model_names = [
            MODEL_NAME,
            'gpt-5-nano',
            'gpt-4o-mini',
            'gpt-4.1-mini'
        ]
        text = None
        last_error = None
        
        for model_name in model_names:
            try:
                # Try Responses API first (for newer models like GPT-5)
                if hasattr(client, "responses"):
                    try:
                        response = client.responses.create(
                            model=model_name,
                            input=[
                                {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only valid JSON."},
                                {"role": "user", "content": prompt}
                            ]
                        )
                        # Extract text from response
                        if hasattr(response, "output_text") and isinstance(response.output_text, str):
                            text = response.output_text
                        elif hasattr(response, "output") and response.output:
                            if isinstance(response.output, list):
                                text = response.output[0].content if hasattr(response.output[0], 'content') else str(response.output[0])
                            else:
                                text = str(response.output)
                        if text:
                            break
                    except Exception as e:
                        # If Responses API fails, try Chat Completions
                        pass
                
                # Fallback to Chat Completions API
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"} if model_name.startswith('gpt-4') else None
                )
                if response and hasattr(response, 'choices') and response.choices:
                    text = response.choices[0].message.content
                    if text:
                        break
            except Exception as e:
                last_error = e
                continue
        
        if not text:
            raise Exception(f"All model names failed. Last error: {last_error}")
        
        # Clean up JSON if wrapped in code blocks
        text = text.strip()
        if text.startswith("```json"):
            text = text.split("```json")[1].split("```")[0].strip()
        elif text.startswith("```"):
            text = text.split("```")[1].split("```")[0].strip()
        
        return json.loads(text)
    except Exception as e:
        print(f"\n[!] Error during API call: {e}")
        return None

def main():
    # 1. Load the original verses
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    all_verses = original_data['verses']

    # 2. Check for existing progress to allow resuming
    expanded_list = []
    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            try:
                existing_data = json.load(f)
                expanded_list = existing_data.get('verses', [])
                # Safely extract IDs - handle both dict and string formats
                for v in expanded_list:
                    if isinstance(v, dict) and 'id' in v:
                        processed_ids.add(v['id'])
                    elif isinstance(v, str):
                        # If it's a string, try to parse or skip
                        continue
                print(f"Resuming: {len(processed_ids)} verses already expanded.")
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"Output file issue: {e}. Starting fresh.")

    # 3. Filter out verses already processed
    remaining_verses = [v for v in all_verses if v['id'] not in processed_ids]
    
    if not remaining_verses:
        print("All verses are already expanded!")
        return

    print(f"Starting expansion of {len(remaining_verses)} remaining verses...")
    print(f"Using model: {MODEL_NAME}\n")

    # Track retries to avoid infinite loops
    max_retries_per_batch = 3
    batch_retry_count = defaultdict(int)
    
    try:
        i = 0
        while i < len(remaining_verses):
            batch = remaining_verses[i : i + BATCH_SIZE]
            if not batch:
                break
            
            batch_key = f"{batch[0]['id']}-{batch[-1]['id']}"
            
            # Skip if this batch has been retried too many times
            if batch_retry_count[batch_key] >= max_retries_per_batch:
                print(f"Skipping batch {batch_key} after {max_retries_per_batch} failed attempts.")
                i += BATCH_SIZE
                continue
            
            print(f"Processing IDs {batch[0]['id']} to {batch[-1]['id']}...", end=" ", flush=True)
            
            result = expand_verse_batch(batch)
            
            if result:
                new_verses = result.get('verses', result) if isinstance(result, dict) else result
                
                # Ensure new_verses is a list
                if not isinstance(new_verses, list):
                    new_verses = [new_verses] if new_verses else []
                
                # Filter out invalid entries and ensure all are dicts
                valid_verses = []
                for v in new_verses:
                    if isinstance(v, dict) and 'id' in v:
                        valid_verses.append(v)
                    elif isinstance(v, str):
                        # Skip string entries
                        continue
                
                expanded_list.extend(valid_verses)
                print(f"Done. ({len(valid_verses)}/{len(batch)} verses processed, Total: {len(expanded_list)})")
                
                # Check for skipped verses
                batch_ids = {v['id'] for v in batch}
                returned_ids = {v['id'] for v in valid_verses}
                skipped_ids = batch_ids - returned_ids
                
                if skipped_ids:
                    print(f"  ⚠️  Warning: {len(skipped_ids)} verses skipped: {sorted(skipped_ids)}")
                    # Add skipped verses back to the end of remaining_verses for retry
                    skipped_verses = [v for v in batch if v['id'] in skipped_ids]
                    remaining_verses.extend(skipped_verses)
                    print(f"  Added {len(skipped_verses)} skipped verses back to queue for retry.")
                
                # Print the expanded responses
                if valid_verses:
                    print("\n" + "="*80)
                    print(f"EXPANDED VERSES BATCH:")
                    print("="*80)
                    for verse in valid_verses:
                        if isinstance(verse, dict):
                            print(f"\nVerse ID: {verse.get('id', 'N/A')}")
                            print("-"*80)
                            print(f"Sanskrit: {verse.get('sanskrit', 'N/A')}")
                            print(f"Transliteration: {verse.get('transliteration', 'N/A')}")
                            print(f"\nTranslation: {verse.get('translation', 'N/A')}")
                            print(f"\nContext ({len(verse.get('context', '').split())} words):")
                            print(verse.get('context', 'N/A'))
                            if verse.get('detailed_explanation'):
                                print(f"\nDetailed Explanation ({len(verse.get('detailed_explanation', '').split())} words):")
                                print(verse.get('detailed_explanation', 'N/A'))
                            print("-"*80)
                    print("="*80 + "\n")
                
                # Progressive Save
                with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    json.dump({"verses": expanded_list}, f, indent=2, ensure_ascii=False)
                
                # Always advance after processing (skipped verses are added to end)
                i += BATCH_SIZE
            else:
                print("Failed. Batch skipped - will retry.")
                batch_retry_count[batch_key] += 1
                # Add batch back to remaining for retry (at the end)
                remaining_verses.extend(batch)
                i += BATCH_SIZE  # Advance to avoid infinite loop

            # Rate Limit Protection
            time.sleep(WAIT_TIME)

    except KeyboardInterrupt:
        print("\n[!] Script stopped by user. Progress saved.")
    
    print(f"\nExpansion finished! Total verses in {OUTPUT_FILE}: {len(expanded_list)}")

if __name__ == "__main__":
    main()