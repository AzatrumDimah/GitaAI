import json
import time
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# Configuration
API_KEY = os.getenv("OPENAI_API_KEY")
INPUT_FILE = 'stories.json'
OUTPUT_FILE = 'stories_expanded.json'
WAIT_TIME = 35  # Rate limit protection
MODEL_NAME = 'gpt-5-mini'

if not API_KEY:
    print("Error: OPENAI_API_KEY not found in .env file.")
    exit()

client = OpenAI(api_key=API_KEY)

def expand_story(story, max_retries=3):
    """Sends a single story to GPT-5 mini for expansion with retry logic."""
    prompt = f"""
    You are an expert on the Bhagavad Gita and Hindu mythology. I am providing a story from the Mahabharata/Ramayana tradition.
    
    For this story:
    1. Significantly expand the 'text' field to include more narrative details, character motivations, and philosophical depth (expand to 200-300 words).
    2. Create a NEW field "detailed_explanation" (100-150 words) focusing on the psychological depth, moral lessons, and modern application.
    3. Create a NEW field "key_themes" (list of 3-5 main themes like ["humility", "perseverance", "divine grace"]).
    4. Create a NEW field "moral_lesson" (1-2 sentences summarizing the core lesson).
    5. Maintain all other existing fields (key, title) exactly.
    
    Return ONLY valid JSON in the structure: {{"key": "...", "title": "...", "text": "...", "detailed_explanation": "...", "key_themes": [...], "moral_lesson": "..."}}
    
    INPUT DATA:
    {json.dumps(story, indent=2)}
    """
    
    # Try different model names with fallback
    model_names = [
        MODEL_NAME,
        'gpt-5-nano',
        'gpt-4o-mini',
        'gpt-4.1-mini'
    ]
    
    for attempt in range(max_retries):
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
                                {"role": "system", "content": "You are an expert on the Bhagavad Gita and Hindu mythology. Return only valid JSON."},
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
                    except Exception:
                        # If Responses API fails, try Chat Completions
                        pass
                
                # Fallback to Chat Completions API
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert on the Bhagavad Gita and Hindu mythology. Return only valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"} if model_name.startswith('gpt-4') else None
                )
                if response and hasattr(response, 'choices') and response.choices:
                    text = response.choices[0].message.content
                    if text:
                        break
            except (ConnectionError, OSError) as e:
                # Network error - retry after delay
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 10  # Exponential backoff: 10s, 20s, 30s
                    print(f"\n[!] Network error (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...", end=" ", flush=True)
                    time.sleep(wait_time)
                    break  # Break model loop, will retry attempt
                else:
                    last_error = e
                    continue
            except Exception as e:
                last_error = e
                continue
        
        if text:
            # Success! Parse and return
            text = text.strip()
            if text.startswith("```json"):
                text = text.split("```json")[1].split("```")[0].strip()
            elif text.startswith("```"):
                text = text.split("```")[1].split("```")[0].strip()
            
            expanded_story = json.loads(text)
            return expanded_story
        
        # If all models failed on this attempt, wait before retrying
        if attempt < max_retries - 1:
            wait_time = (attempt + 1) * 10
            print(f"\n[!] All models failed (attempt {attempt + 1}/{max_retries}), retrying in {wait_time}s...", end=" ", flush=True)
            time.sleep(wait_time)
    
    # All retries exhausted
    return None

def main():
    # 1. Load the original stories
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    all_stories = original_data['stories']

    # 2. Check for existing progress to allow resuming
    expanded_list = []
    processed_keys = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            try:
                existing_data = json.load(f)
                expanded_list = existing_data.get('stories', [])
                processed_keys = {s['key'] for s in expanded_list}
                print(f"Resuming: {len(expanded_list)} stories already expanded.")
            except json.JSONDecodeError:
                print("Output file corrupted, starting fresh.")

    # 3. Filter out stories already processed
    remaining_stories = [s for s in all_stories if s['key'] not in processed_keys]
    
    if not remaining_stories:
        print("All stories are already expanded!")
        return

    print(f"Starting expansion of {len(remaining_stories)} remaining stories...")
    print(f"Using model: {MODEL_NAME}\n")

    try:
        # Process one story at a time
        for idx, story in enumerate(remaining_stories, 1):
            print(f"Processing story {idx}/{len(remaining_stories)}: {story['key']} - {story.get('title', 'N/A')}...", end=" ", flush=True)
            
            result = expand_story(story)
            
            if result:
                expanded_list.append(result)
                print(f"Done. (Total: {len(expanded_list)})")
                
                # Print the expanded response
                print("\n" + "="*80)
                print(f"EXPANDED STORY: {result.get('key', 'N/A')}")
                print("="*80)
                print(f"Title: {result.get('title', 'N/A')}")
                print(f"\nExpanded Text ({len(result.get('text', '').split())} words):")
                print("-"*80)
                print(result.get('text', 'N/A'))
                print("-"*80)
                print(f"\nDetailed Explanation ({len(result.get('detailed_explanation', '').split())} words):")
                print("-"*80)
                print(result.get('detailed_explanation', 'N/A'))
                print("-"*80)
                print(f"\nKey Themes: {', '.join(result.get('key_themes', []))}")
                print(f"\nMoral Lesson: {result.get('moral_lesson', 'N/A')}")
                print("="*80 + "\n")
                
                # Progressive Save after each story
                with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    json.dump({"stories": expanded_list}, f, indent=2, ensure_ascii=False)
            else:
                print("Failed. Story skipped after all retries.")

            # Rate Limit Protection (2 RPM for Pro Free Tier)
            # Wait between stories (except for the last one)
            # Only wait if we successfully processed a story (to avoid double-waiting after retries)
            if idx < len(remaining_stories) and result:
                print(f"Waiting {WAIT_TIME} seconds to respect rate limits...")
                time.sleep(WAIT_TIME)

    except KeyboardInterrupt:
        print("\n[!] Script stopped by user. Progress saved.")
    
    print(f"\nExpansion finished! Total stories in {OUTPUT_FILE}: {len(expanded_list)}")

if __name__ == "__main__":
    main()

