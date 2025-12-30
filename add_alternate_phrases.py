import argparse
import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai import NotFoundError
from openai import BadRequestError


def _normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _safe_json_array_parse(text: str) -> list[str]:
    """
    Best-effort parser for a JSON array of strings.
    Accepts model outputs that may include extra text around the JSON.
    """
    t = text.strip()

    # 1) Direct JSON
    try:
        val = json.loads(t)
        if isinstance(val, list):
            return [str(x) for x in val]
    except Exception:
        pass

    # 2) Extract first [...] block
    m = re.search(r"\[[\s\S]*\]", t)
    if m:
        candidate = m.group(0)
        try:
            val = json.loads(candidate)
            if isinstance(val, list):
                return [str(x) for x in val]
        except Exception:
            pass

    # 3) Fallback: treat as bullet/line list
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    cleaned: list[str] = []
    for ln in lines:
        ln = re.sub(r"^\s*[-*]\s*", "", ln)
        ln = re.sub(r"^\s*\d+[\).\]]\s*", "", ln)
        ln = ln.strip().strip('"').strip("'")
        if ln:
            cleaned.append(ln)
    return cleaned


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for x in items:
        nx = _normalize_space(x)
        k = nx.casefold()
        if k and k not in seen:
            seen.add(k)
            out.append(nx)
    return out


SYSTEM_PROMPT = (
    "You generate alternate user phrases.\n"
    "Output MUST be valid JSON only: a JSON array of strings.\n"
    "No extra keys, no commentary, no markdown."
)


def build_user_prompt(phrase: str, n: int, min_n: int, max_n: int) -> str:
    return (
        "Create alternate phrases that mean the SAME thing as the input phrase.\n"
        "Constraints:\n"
        f"- Return between {min_n} and {max_n} alternates (target {n}).\n"
        "- Keep first-person voice if the original is first-person.\n"
        "- Mix styles: some clean/professional, some casual/colloquial.\n"
        "- Do NOT mention Bhagavad Gita, Krishna, verses, stories, spirituality, or religion.\n"
        "- Avoid just swapping a few words; vary framing naturally while keeping meaning.\n"
        "- Each alternate should be a single sentence, no emojis.\n"
        "- No duplicates, and do not repeat the original phrase.\n\n"
        f"Input phrase:\n{phrase}\n\n"
        "Return JSON array of strings only."
    )


def generate_alternates(
    client: OpenAI,
    phrase: str,
    *,
    model: str,
    target_n: int,
    min_n: int,
    max_n: int,
    max_retries: int,
    sleep_seconds: float,
) -> list[str]:
    def _extract_text_from_response(resp_obj: Any) -> str:
        # Newer Responses API objects usually have `output_text`
        if hasattr(resp_obj, "output_text") and isinstance(resp_obj.output_text, str):
            return resp_obj.output_text
        # Fallback best-effort
        return str(resp_obj)

    def _call_model(m: str) -> str:
        """
        Prefer the Responses API (required by some newer models like GPT-5),
        fall back to Chat Completions if needed.
        """
        # Try Responses API first if available
        if hasattr(client, "responses"):
            r = client.responses.create(
                model=m,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_user_prompt(phrase, target_n, min_n, max_n),
                    },
                ],
                temperature=0.9,
            )
            return _extract_text_from_response(r).strip()

        # Fallback: Chat Completions API
        c = client.chat.completions.create(
            model=m,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_user_prompt(phrase, target_n, min_n, max_n),
                },
            ],
            temperature=0.9,
        )
        return (c.choices[0].message.content or "").strip()

    last_text: str | None = None
    for attempt in range(1, max_retries + 1):
        # Try requested model first, then fall back if the account doesn't have access.
        model_candidates = []
        for m in [model, "gpt-5-nano", "gpt-4o-mini", "gpt-4.1-mini"]:
            if m and m not in model_candidates:
                model_candidates.append(m)

        last_err: Exception | None = None
        for m in model_candidates:
            try:
                last_text = _call_model(m)
                break
            except NotFoundError as e:
                last_err = e
                continue
            except BadRequestError as e:
                # Some models only work on Responses API or require different params.
                last_err = e
                continue

        if not last_text:
            raise last_err or RuntimeError("Failed to call any model candidates.")
 
        raw = _safe_json_array_parse(last_text)
        raw = [x for x in raw if isinstance(x, str)]
        raw = [x.strip() for x in raw if x.strip()]
        raw = _dedupe_preserve_order(raw)

        # Remove original if it slipped in
        orig_key = _normalize_space(phrase).casefold()
        raw = [x for x in raw if _normalize_space(x).casefold() != orig_key]

        # Enforce single-sentence-ish (soft filter)
        raw = [x for x in raw if len(x) >= 6]

        if len(raw) >= min_n:
            raw = raw[:max_n]
            if sleep_seconds:
                time.sleep(sleep_seconds)
            return raw

        # Small backoff before retry
        time.sleep(0.5 * attempt)

    raise RuntimeError(
        f"Failed to generate at least {min_n} alternates after {max_retries} tries.\n"
        f"Last model output:\n{last_text}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="combined_dataset.json")
    ap.add_argument("--output", default="combined_dataset_with_alternates.json")
    ap.add_argument("--checkpoint", default=".alternates_checkpoint.json")
    ap.add_argument("--model", default="gpt-5-nano")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--target-alts", type=int, default=8)
    ap.add_argument("--min-alts", type=int, default=5)
    ap.add_argument("--max-alts", type=int, default=10)
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    # Match the pattern used in story_embeddings.py / verse_embeddings.py
    load_dotenv()

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is not set. Either set it in your environment, or pass --api-key."
        )

    data = _load_json(args.input)
    phrases = data.get("phrases", [])
    if not isinstance(phrases, list):
        raise SystemExit("Input JSON must contain top-level key 'phrases' as a list.")

    # Load checkpoint if exists: maps phrase -> alternates
    done: dict[str, list[str]] = {}
    if os.path.exists(args.checkpoint):
        try:
            chk = _load_json(args.checkpoint)
            if isinstance(chk, dict):
                done = {str(k): list(v) for k, v in chk.items() if isinstance(v, list)}
        except Exception:
            done = {}

    client = OpenAI(api_key=api_key)

    total = len(phrases)
    completed = 0

    for i, entry in enumerate(phrases, 1):
        phrase = entry.get("phrase")
        if not isinstance(phrase, str) or not phrase.strip():
            continue

        if phrase in done and args.min_alts <= len(done[phrase]) <= args.max_alts:
            entry["alternate phrases"] = done[phrase]
            completed += 1
            continue

        print(f"[{i}/{total}] Generating alternates...")
        alts = generate_alternates(
            client,
            phrase,
            model=args.model,
            target_n=args.target_alts,
            min_n=args.min_alts,
            max_n=args.max_alts,
            max_retries=args.max_retries,
            sleep_seconds=args.sleep,
        )
        entry["alternate phrases"] = alts
        done[phrase] = alts
        completed += 1

        # Save checkpoint after every phrase
        _save_json(args.checkpoint, done)

    # Final validation
    bad = []
    for entry in phrases:
        phrase = entry.get("phrase")
        alts = entry.get("alternate phrases")
        if not isinstance(phrase, str):
            continue
        if not isinstance(alts, list) or not (args.min_alts <= len(alts) <= args.max_alts):
            bad.append(phrase)

    if bad:
        print(
            f"\nWARNING: {len(bad)} phrases are missing alternates or out of range "
            f"({args.min_alts}-{args.max_alts})."
        )
        print("First few:", bad[:10])

    _save_json(args.output, data)
    print(f"\nDone. Wrote: {args.output}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Phrases completed: {completed}/{total}")


if __name__ == "__main__":
    main()


