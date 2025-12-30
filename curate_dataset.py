"""
Curate dataset using GPT-5 mini to match phrases to verses and stories
with specific constraints:
- Max 5 verses and 2 stories per phrase
- Each story used at least 3 times
- Each verse used at least 5 times
- No verse used more than 30 times
- Add 100 new phrases
"""
import json
import os
import time
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Configuration
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = 'gpt-5-mini'
INPUT_DATASET = 'combined_dataset.json'
VERSES_FILE = 'verses.json'
STORIES_FILE = 'stories.json'
OUTPUT_DATASET = 'combined_dataset_curated.json'
WAIT_TIME = 1  # Rate limit protection

if not API_KEY:
    print("Error: OPENAI_API_KEY not found in .env file.")
    exit()

client = OpenAI(api_key=API_KEY)

# Constraints
MAX_VERSES_PER_PHRASE = 5
MAX_STORIES_PER_PHRASE = 2
MIN_STORY_USAGE = 3
MIN_VERSE_USAGE = 5
MAX_VERSE_USAGE = 30
NEW_PHRASES_TO_ADD = 100


def load_data():
    """Load all necessary data files."""
    print("Loading data files...")
    
    with open(INPUT_DATASET, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    with open(VERSES_FILE, 'r', encoding='utf-8') as f:
        verses_data = json.load(f)
    
    with open(STORIES_FILE, 'r', encoding='utf-8') as f:
        stories_data = json.load(f)
    
    # Create lookup dictionaries
    verses_dict = {v['id']: v for v in verses_data['verses']}
    stories_dict = {s['key']: s for s in stories_data['stories']}
    
    verse_ids = list(verses_dict.keys())
    story_keys = list(stories_dict.keys())
    
    print(f"Loaded {len(dataset['phrases'])} phrases")
    print(f"Loaded {len(verse_ids)} verses")
    print(f"Loaded {len(story_keys)} stories")
    
    return dataset, verses_dict, stories_dict, verse_ids, story_keys


def get_usage_counts(phrases: List[Dict]) -> Tuple[Counter, Counter]:
    """Calculate current usage counts for verses and stories."""
    verse_counts = Counter()
    story_counts = Counter()
    
    for phrase_entry in phrases:
        verse_counts.update(phrase_entry.get('verses', []))
        story_counts.update(phrase_entry.get('stories', []))
    
    return verse_counts, story_counts


def build_cached_context(verses_dict: Dict, stories_dict: Dict, 
                         verse_ids: List[str], story_keys: List[str],
                         verse_usage: Counter = None, story_usage: Counter = None, 
                         prioritize_low_usage: bool = False) -> str:
    """Build the cached context with all verses and stories (will be cached as system message)."""
    verses_summary = []
    for vid in verse_ids:
        v = verses_dict[vid]
        usage_info = ""
        if prioritize_low_usage and verse_usage is not None:
            usage_count = verse_usage.get(vid, 0)
            usage_info = f" [Used {usage_count} times]"
        verses_summary.append(f"{vid}: {v.get('translation', '')} | Context: {v.get('context', '')[:80]}{usage_info}")
    
    stories_summary = []
    for skey in story_keys:
        s = stories_dict[skey]
        usage_info = ""
        if prioritize_low_usage and story_usage is not None:
            usage_count = story_usage.get(skey, 0)
            usage_info = f" [Used {usage_count} times]"
        stories_summary.append(f"{skey}: {s.get('title', '')} - {s.get('text', '')[:150]}{usage_info}")
    
    priority_instruction = ""
    if prioritize_low_usage:
        priority_instruction = """
IMPORTANT: Prioritize verses and stories that have been used FEWER times (lower usage count).
When multiple verses/stories are equally relevant, choose the ones with lower usage counts.
This helps ensure all verses and stories get used appropriately."""
    
    cached_context = f"""You are an expert on the Bhagavad Gita. You have access to all verses and stories.

AVAILABLE VERSES (format: verse_id: translation | Context [Used X times]):
{chr(10).join(verses_summary)}

AVAILABLE STORIES (format: story_key: title - text [Used X times]):
{chr(10).join(stories_summary)}

When given a user phrase, select the most relevant verses and stories from the above lists.
- Select maximum 5 verses that are most relevant to the phrase
- Select maximum 2 stories that are most relevant to the phrase
- Consider the emotional, philosophical, and contextual relevance{priority_instruction}
- Return ONLY valid JSON in this exact format:
{{
  "verses": ["verse_id1", "verse_id2", ...],
  "stories": ["story_key1", "story_key2", ...]
}}

Select only from the provided verse IDs and story keys. Return the JSON only, no other text."""
    
    return cached_context


def call_gpt_for_matching(phrase: str, cached_context: str,
                          verse_ids: List[str], story_keys: List[str],
                          verse_usage: Counter, story_usage: Counter,
                          max_verses: int = 5, max_stories: int = 2) -> Dict:
    """Use GPT-5 mini to intelligently match a phrase to verses and stories.
    
    Uses cached input tokens - verses/stories are in system message (cached),
    only the phrase is in user message (not cached).
    """
    
    user_prompt = f"""User phrase: "{phrase}"

Select the most relevant verses and stories for this phrase. Return the JSON response."""

    try:
        # Try Responses API first (with caching support)
        if hasattr(client, "responses"):
            try:
                response = client.responses.create(
                    model=MODEL_NAME,
                    input=[
                        {"role": "system", "content": cached_context},
                        {"role": "user", "content": user_prompt}
                    ]
                )
                if hasattr(response, "output_text") and isinstance(response.output_text, str):
                    text = response.output_text
                elif hasattr(response, "output") and response.output:
                    if isinstance(response.output, list):
                        text = response.output[0].content if hasattr(response.output[0], 'content') else str(response.output[0])
                    else:
                        text = str(response.output)
            except Exception:
                text = None
        else:
            text = None
        
        # Fallback to Chat Completions API (with caching)
        if not text:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": cached_context},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"} if MODEL_NAME.startswith('gpt-4') else None
            )
            text = response.choices[0].message.content
        
        # Clean JSON
        text = text.strip()
        if text.startswith("```json"):
            text = text.split("```json")[1].split("```")[0].strip()
        elif text.startswith("```"):
            text = text.split("```")[1].split("```")[0].strip()
        
        result = json.loads(text)
        
        # Validate and limit
        verses = result.get('verses', [])[:max_verses]
        stories = result.get('stories', [])[:max_stories]
        
        # Filter to only valid IDs
        verses = [v for v in verses if v in verse_ids]
        stories = [s for s in stories if s in story_keys]
        
        return {"verses": verses, "stories": stories}
        
    except Exception as e:
        print(f"  Error calling GPT: {e}")
        return {"verses": [], "stories": []}


def ensure_minimum_usage(phrases: List[Dict], verse_ids: List[str], story_keys: List[str],
                        verse_usage: Counter, story_usage: Counter) -> List[Dict]:
    """Ensure all verses and stories meet minimum usage requirements."""
    print("\nEnsuring minimum usage requirements...")
    
    # Find verses/stories below minimum
    verses_below_min = [vid for vid in verse_ids if verse_usage[vid] < MIN_VERSE_USAGE]
    stories_below_min = [skey for skey in story_keys if story_usage[skey] < MIN_STORY_USAGE]
    
    print(f"Verses below minimum ({MIN_VERSE_USAGE}): {len(verses_below_min)}")
    print(f"Stories below minimum ({MIN_STORY_USAGE}): {len(stories_below_min)}")
    
    # For each phrase, try to add underused verses/stories if space available
    for phrase_entry in phrases:
        current_verses = set(phrase_entry.get('verses', []))
        current_stories = set(phrase_entry.get('stories', []))
        
        # Add verses if below min and space available
        if len(current_verses) < MAX_VERSES_PER_PHRASE:
            needed = MIN_VERSE_USAGE - min([verse_usage[vid] for vid in current_verses] + [MIN_VERSE_USAGE])
            for vid in verses_below_min:
                if vid not in current_verses and len(current_verses) < MAX_VERSES_PER_PHRASE:
                    if verse_usage[vid] < MIN_VERSE_USAGE:
                        current_verses.add(vid)
                        verse_usage[vid] += 1
                        if verse_usage[vid] >= MIN_VERSE_USAGE:
                            verses_below_min.remove(vid)
                        if len(current_verses) >= MAX_VERSES_PER_PHRASE:
                            break
        
        # Add stories if below min and space available
        if len(current_stories) < MAX_STORIES_PER_PHRASE:
            for skey in stories_below_min:
                if skey not in current_stories and len(current_stories) < MAX_STORIES_PER_PHRASE:
                    if story_usage[skey] < MIN_STORY_USAGE:
                        current_stories.add(skey)
                        story_usage[skey] += 1
                        if story_usage[skey] >= MIN_STORY_USAGE:
                            stories_below_min.remove(skey)
                        if len(current_stories) >= MAX_STORIES_PER_PHRASE:
                            break
        
        phrase_entry['verses'] = list(current_verses)[:MAX_VERSES_PER_PHRASE]
        phrase_entry['stories'] = list(current_stories)[:MAX_STORIES_PER_PHRASE]
    
    return phrases


def curate_existing_phrases(phrases: List[Dict], verses_dict: Dict, stories_dict: Dict,
                           verse_ids: List[str], story_keys: List[str],
                           output_file: str = None) -> Tuple[List[Dict], Counter, Counter]:
    """Curate existing phrases to meet constraints."""
    print("\nBuilding cached context (verses and stories)...")
    cached_context = build_cached_context(verses_dict, stories_dict, verse_ids, story_keys)
    print("Cached context built. Verses and stories will be cached across all API calls.")
    
    # Check for existing progress
    curated = []
    processed_phrases = set()
    if output_file and os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing = json.load(f)
                curated = existing.get('phrases', [])
                processed_phrases = {p['phrase'] for p in curated}
                print(f"Resuming: {len(curated)} phrases already processed.")
        except json.JSONDecodeError:
            print("Output file corrupted, starting fresh.")
    
    # Filter out already processed phrases
    remaining_phrases = [p for p in phrases if p['phrase'] not in processed_phrases]
    
    print(f"\nCurating {len(remaining_phrases)} remaining phrases...")
    verse_usage = Counter()
    story_usage = Counter()
    
    # Calculate usage from already processed phrases
    for entry in curated:
        verse_usage.update(entry.get('verses', []))
        story_usage.update(entry.get('stories', []))
    
    try:
        for idx, phrase_entry in enumerate(remaining_phrases, 1):
            phrase = phrase_entry['phrase']
            print(f"Processing phrase {idx}/{len(remaining_phrases)}: {phrase[:50]}...", end=" ", flush=True)
            
            # Get GPT recommendations (using cached context)
            result = call_gpt_for_matching(
                phrase, cached_context, verse_ids, story_keys,
                verse_usage, story_usage, MAX_VERSES_PER_PHRASE, MAX_STORIES_PER_PHRASE
            )
            
            selected_verses = result.get('verses', [])
            selected_stories = result.get('stories', [])
            
            # Check verse usage limits
            valid_verses = []
            for vid in selected_verses:
                if verse_usage[vid] < MAX_VERSE_USAGE:
                    valid_verses.append(vid)
                    verse_usage[vid] += 1
                if len(valid_verses) >= MAX_VERSES_PER_PHRASE:
                    break
            
            # Check story usage limits
            valid_stories = []
            for skey in selected_stories:
                if story_usage[skey] < MAX_VERSE_USAGE:  # Stories don't have max limit, but keep consistent
                    valid_stories.append(skey)
                    story_usage[skey] += 1
                if len(valid_stories) >= MAX_STORIES_PER_PHRASE:
                    break
            
            curated_entry = {
                "phrase": phrase,
                "verses": valid_verses[:MAX_VERSES_PER_PHRASE],
                "stories": valid_stories[:MAX_STORIES_PER_PHRASE]
            }
            
            curated.append(curated_entry)
            print(f"Done. ({len(valid_verses)} verses, {len(valid_stories)} stories)")
            
            # Progressive save after each phrase
            if output_file:
                temp_output = {
                    "total_phrases": len(curated),
                    "phrases": curated
                }
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(temp_output, f, indent=2, ensure_ascii=False)
            
            time.sleep(WAIT_TIME)
    except KeyboardInterrupt:
        print("\n[!] Script stopped by user. Progress saved.")
        if output_file:
            temp_output = {
                "total_phrases": len(curated),
                "phrases": curated
            }
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(temp_output, f, indent=2, ensure_ascii=False)
        raise
    
    return curated, verse_usage, story_usage


def generate_new_phrases(count: int) -> List[str]:
    """Generate new short phrases (6-7 words) using GPT-5 mini."""
    print(f"\nGenerating {count} new short phrases (6-7 words each)...")
    
    prompt = f"""Generate {count} new user phrases that express emotional states, life situations, or spiritual questions that would be relevant to the Bhagavad Gita.

IMPORTANT: Each phrase must be EXACTLY 6-7 words long. Keep them concise and direct.

Each phrase should be:
- A first-person statement about an emotional state, life challenge, or spiritual question
- EXACTLY 6-7 words (count carefully)
- Similar in style to phrases like:
  - "I feel lost and need guidance"
  - "I am struggling with my purpose"
  - "I cannot find peace within myself"
  - "I feel overwhelmed by my responsibilities"
  - "I am questioning my path forward"
  - "I need strength to face challenges"

Return ONLY a JSON array of strings:
["phrase1", "phrase2", ...]

Generate exactly {count} unique phrases, each 6-7 words. Return only the JSON array, no other text."""

    try:
        if hasattr(client, "responses"):
            try:
                response = client.responses.create(
                    model=MODEL_NAME,
                    input=[
                        {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only valid JSON."},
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
            except Exception:
                text = None
        else:
            text = None
        
        if not text:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert on the Bhagavad Gita. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"} if MODEL_NAME.startswith('gpt-4') else None
            )
            text = response.choices[0].message.content
        
        text = text.strip()
        if text.startswith("```json"):
            text = text.split("```json")[1].split("```")[0].strip()
        elif text.startswith("```"):
            text = text.split("```")[1].split("```")[0].strip()
        
        phrases = json.loads(text)
        if isinstance(phrases, dict) and 'phrases' in phrases:
            phrases = phrases['phrases']
        
        return phrases[:count]
        
    except Exception as e:
        print(f"Error generating phrases: {e}")
        return []


def main():
    print("="*80)
    print("Dataset Curation Script")
    print("="*80)
    
    # Load data
    dataset, verses_dict, stories_dict, verse_ids, story_keys = load_data()
    
    # Check if we already have curated phrases (skip existing phrase curation)
    curated_phrases = []
    verse_usage = Counter()
    story_usage = Counter()
    
    if os.path.exists(OUTPUT_DATASET):
        print(f"\nFound existing curated dataset: {OUTPUT_DATASET}")
        print("Skipping existing phrase curation. Loading existing data...")
        with open(OUTPUT_DATASET, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
            curated_phrases = existing_data.get('phrases', [])
            # Calculate current usage
            for entry in curated_phrases:
                verse_usage.update(entry.get('verses', []))
                story_usage.update(entry.get('stories', []))
        print(f"Loaded {len(curated_phrases)} existing phrases.")
        print(f"Current verse usage: {len([v for v in verse_ids if verse_usage.get(v, 0) > 0])}/{len(verse_ids)}")
        print(f"Current story usage: {len([s for s in story_keys if story_usage.get(s, 0) > 0])}/{len(story_keys)}")
    else:
        # Curate existing phrases (with progressive saving)
        print("\nNo existing curated dataset found. Starting fresh curation...")
        curated_phrases, verse_usage, story_usage = curate_existing_phrases(
            dataset['phrases'], verses_dict, stories_dict, verse_ids, story_keys,
            output_file=OUTPUT_DATASET
        )
        
        # Ensure minimum usage
        curated_phrases = ensure_minimum_usage(curated_phrases, verse_ids, story_keys, verse_usage, story_usage)
    
    # Generate new phrases
    new_phrases_list = generate_new_phrases(NEW_PHRASES_TO_ADD)
    time.sleep(WAIT_TIME)
    
    # Build cached context for new phrases with usage information to prioritize underutilized verses
    print(f"\nBuilding cached context for new phrases (prioritizing underutilized verses/stories)...")
    cached_context = build_cached_context(verses_dict, stories_dict, verse_ids, story_keys,
                                        verse_usage, story_usage, prioritize_low_usage=True)
    
    # Identify underutilized verses and stories
    underutilized_verses = [vid for vid in verse_ids if verse_usage.get(vid, 0) < MIN_VERSE_USAGE]
    underutilized_stories = [skey for skey in story_keys if story_usage.get(skey, 0) < MIN_STORY_USAGE]
    print(f"Underutilized verses: {len(underutilized_verses)} (need at least {MIN_VERSE_USAGE} uses)")
    print(f"Underutilized stories: {len(underutilized_stories)} (need at least {MIN_STORY_USAGE} uses)")
    
    # Match new phrases to verses/stories
    print(f"\nMatching {len(new_phrases_list)} new phrases to verses and stories...")
    try:
        for idx, phrase in enumerate(new_phrases_list, 1):
            print(f"Processing new phrase {idx}/{len(new_phrases_list)}: {phrase[:50]}...", end=" ", flush=True)
            
            result = call_gpt_for_matching(
                phrase, cached_context, verse_ids, story_keys,
                verse_usage, story_usage, MAX_VERSES_PER_PHRASE, MAX_STORIES_PER_PHRASE
            )
            
            selected_verses = result.get('verses', [])
            selected_stories = result.get('stories', [])
            
            # Check constraints - prioritize underutilized verses/stories
            valid_verses = []
            # First, try to use underutilized verses
            for vid in selected_verses:
                if vid in underutilized_verses and verse_usage[vid] < MAX_VERSE_USAGE:
                    valid_verses.append(vid)
                    verse_usage[vid] += 1
                if len(valid_verses) >= MAX_VERSES_PER_PHRASE:
                    break
            
            # If we still need more verses, use others
            if len(valid_verses) < MAX_VERSES_PER_PHRASE:
                for vid in selected_verses:
                    if vid not in valid_verses and verse_usage[vid] < MAX_VERSE_USAGE:
                        valid_verses.append(vid)
                        verse_usage[vid] += 1
                    if len(valid_verses) >= MAX_VERSES_PER_PHRASE:
                        break
            
            valid_stories = []
            # First, try to use underutilized stories
            for skey in selected_stories:
                if skey in underutilized_stories:
                    valid_stories.append(skey)
                    story_usage[skey] += 1
                if len(valid_stories) >= MAX_STORIES_PER_PHRASE:
                    break
            
            # If we still need more stories, use others
            if len(valid_stories) < MAX_STORIES_PER_PHRASE:
                for skey in selected_stories:
                    if skey not in valid_stories:
                        valid_stories.append(skey)
                        story_usage[skey] += 1
                    if len(valid_stories) >= MAX_STORIES_PER_PHRASE:
                        break
            
            curated_entry = {
                "phrase": phrase,
                "verses": valid_verses[:MAX_VERSES_PER_PHRASE],
                "stories": valid_stories[:MAX_STORIES_PER_PHRASE]
            }
            
            curated_phrases.append(curated_entry)
            print(f"Done. ({len(valid_verses)} verses, {len(valid_stories)} stories)")
            
            # Progressive save after each new phrase
            temp_output = {
                "total_phrases": len(curated_phrases),
                "phrases": curated_phrases
            }
            with open(OUTPUT_DATASET, 'w', encoding='utf-8') as f:
                json.dump(temp_output, f, indent=2, ensure_ascii=False)
            
                time.sleep(WAIT_TIME)
    except KeyboardInterrupt:
        print("\n[!] Script stopped by user. Progress saved.")
        # Save current progress
        temp_output = {
            "total_phrases": len(curated_phrases),
            "phrases": curated_phrases
        }
        with open(OUTPUT_DATASET, 'w', encoding='utf-8') as f:
            json.dump(temp_output, f, indent=2, ensure_ascii=False)
        return
    
    # Final check and adjustment for minimum usage
    curated_phrases = ensure_minimum_usage(curated_phrases, verse_ids, story_keys, verse_usage, story_usage)
    
    # Calculate final statistics
    final_verse_usage = Counter()
    final_story_usage = Counter()
    for entry in curated_phrases:
        final_verse_usage.update(entry.get('verses', []))
        final_story_usage.update(entry.get('stories', []))
    
    # Save output
    output = {
        "total_phrases": len(curated_phrases),
        "phrases": curated_phrases,
        "statistics": {
            "total_verses_used": len([v for v in verse_ids if final_verse_usage[v] > 0]),
            "total_stories_used": len([s for s in story_keys if final_story_usage[s] > 0]),
            "verses_below_min": len([v for v in verse_ids if final_verse_usage[v] < MIN_VERSE_USAGE]),
            "stories_below_min": len([s for s in story_keys if final_story_usage[s] < MIN_STORY_USAGE]),
            "verses_above_max": len([v for v in verse_ids if final_verse_usage[v] > MAX_VERSE_USAGE]),
        }
    }
    
    with open(OUTPUT_DATASET, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("Curation Complete!")
    print("="*80)
    print(f"Total phrases: {len(curated_phrases)}")
    print(f"Verses used: {output['statistics']['total_verses_used']}/{len(verse_ids)}")
    print(f"Stories used: {output['statistics']['total_stories_used']}/{len(story_keys)}")
    print(f"Verses below min ({MIN_VERSE_USAGE}): {output['statistics']['verses_below_min']}")
    print(f"Stories below min ({MIN_STORY_USAGE}): {output['statistics']['stories_below_min']}")
    print(f"Verses above max ({MAX_VERSE_USAGE}): {output['statistics']['verses_above_max']}")
    print(f"\nOutput saved to: {OUTPUT_DATASET}")


if __name__ == "__main__":
    main()

