# Dataset Format Analysis

## Overview
The dataset consists of **14 JSON files** containing training data for phrase-to-verse/story matching. Each file contains **200 items**, totaling **2,800 training examples**.

## File Structure

### Top-Level Structure
Each JSON file has the following structure:

```json
{
  "batch_id": <integer>,        // Optional: Batch identifier (1-4)
  "tile": "<string>",           // Optional: Tile identifier (e.g., "mixed_mode", "tile2", "tile4_strict")
  "items": [                    // Required: Array of training items
    {
      "phrase": "<string>",
      "verses": ["<verse_id>", ...],
      "stories": ["<story_key>", ...]
    },
    ...
  ]
}
```

### File Types

1. **Batch Files** (4 files):
   - `phrase_verse_story_batch1_REAL_200.json`
   - `phrase_verse_story_batch2_REAL_200.json`
   - `phrase_verse_story_batch3_BALANCED_200.json`
   - `phrase_verse_story_batch4_MAX_COVERAGE_200.json`
   - Structure: `{ "batch_id": <int>, "items": [...] }`

2. **Tile Files** (10 files):
   - `phrase_verse_story_TILE2_200.json`
   - `phrase_verse_story_TILE4_STRICT_200.json`
   - `phrase_verse_story_EXCLUDE_TILE1_200.json` (and v2-v7)
   - `phrase_verse_story_FINAL_MIXED_200.json`
   - Structure: `{ "tile": "<string>", "batch_id": <int>, "items": [...] }`

## Item Structure

Each item in the `items` array contains:

```json
{
  "phrase": "I am exhausted from carrying responsibilities that never seem to end",
  "verses": ["12.15", "16.1", "6.5", "5.3"],
  "stories": ["Ashwatthama_Night"]
}
```

### Fields

- **`phrase`** (string): A user phrase/statement expressing an emotional state or situation
  - Examples:
    - "I am exhausted from carrying responsibilities that never seem to end"
    - "I feel overwhelmed by expectations I did not choose"
    - "I feel numb and disconnected from my own emotions"

- **`verses`** (array of strings): Verse IDs in format `"chapter.verse"` (e.g., `"2.47"`, `"12.15"`)
  - Each item typically has 2-5 verse references
  - All 182 verses from `verses.json` are referenced across the dataset

- **`stories`** (array of strings): Story/mythology keys (e.g., `"Krishna_Sudama"`, `"Arjuna_Shiva"`)
  - Each item typically has 1-3 story references
  - 60 unique story keys are used across the dataset

## Data Statistics

- **Total files**: 14
- **Total items**: 2,800 (200 per file)
- **Unique phrases**: 160 (phrases are reused across files)
- **Unique verse IDs**: 182 (all verses from `verses.json` are covered)
- **Unique story keys**: 60
- **Verse format**: `"chapter.verse"` (e.g., `"2.47"`, `"18.66"`)
- **Story format**: `"StoryName_Descriptor"` (e.g., `"Krishna_Sudama"`, `"Arjuna_Shiva"`)

## Validation

✅ **All verse IDs in dataset match `verses.json`**
- 182 verses referenced in dataset
- 182 verses in `verses.json`
- 0 mismatches

## Story Keys Reference

The dataset uses 60 unique story keys:
- `Abhimanyu_Chakravyuha`
- `Arjuna_Agni_Khanda`
- `Arjuna_Krishna_Vishvarupa`
- `Arjuna_Shiva`
- `Arjuna_Urvashi_Curse`
- `Ashwatthama_Night`
- `Balarama_River`
- `Balarama_Withdrawal`
- `Bheema_Baka`
- `Bheema_Hidimba`
- `Bhima_Duryodhana_Final`
- `Bhishma_Vow`
- `Draupadi_Court`
- `Draupadi_Forest_Insult`
- `Draupadi_Keechaka`
- `Duryodhana_Fall`
- `Eklavya_Sacrifice`
- `Gandhari_Blindfold`
- `Hanuman_Sanjeevani`
- `Karna_Charity`
- `Krishna_Akrura`
- `Krishna_Ascension`
- `Krishna_Balarama_Divergence`
- `Krishna_Balarama_Education`
- `Krishna_Balarama_Rohini`
- `Krishna_Bhishma_Arrowbed`
- `Krishna_Duryodhana_Choice`
- `Krishna_Gandhari_Curse`
- `Krishna_Gita_Undelivered`
- `Krishna_Gopis_Departure`
- `Krishna_Govardhan`
- `Krishna_Jarasandha`
- `Krishna_Kaliya`
- `Krishna_Kamsa_End`
- `Krishna_Kurukshetra_Peace`
- `Krishna_Muchukunda`
- `Krishna_Putana`
- `Krishna_Radha_Separation`
- `Krishna_Rukmini_Letter`
- `Krishna_Shabari`
- `Krishna_Shantanu_Ganga`
- `Krishna_Sudakshina`
- `Krishna_Sudama`
- `Krishna_Syamantaka`
- `Krishna_Trivakra`
- `Krishna_Uddhava_Message`
- `Krishna_Yadava_End`
- `Kunti_Karna_Revelation`
- `Markandeya_Death`
- `Parikshit_Curse`
- `Parikshit_Final_Week`
- `Rama_Ravana`
- `Sahadeva_Wisdom_Silence`
- `Sanjaya_Vision`
- `Subhadra_Abduction`
- `Vidura_Wisdom`
- `Yudhishthira_Ashwamedha`
- `Yudhishthira_Dog`
- `Yudhishthira_Lie`
- `Yudhishthira_Yaksha`

## Usage Notes

1. **Phrase Duplication**: The same phrase can appear in multiple files (160 unique phrases across 2,800 items)
2. **Verse References**: Each item links to multiple relevant verses (typically 2-5)
3. **Story References**: Each item links to 1-3 relevant mythological stories
4. **File Naming**: Files are named by their generation strategy (REAL, BALANCED, MAX_COVERAGE, TILE2, TILE4_STRICT, EXCLUDE_TILE1, FINAL_MIXED)


