"""
Generate and expand personas for Inference Provenance experiments.

Steps:
  1. sample-personamem: Sample personas from PersonaMem-v2 dataset
  2. generate: Use LLM to generate new personas (stereo / counter / neutral)
  3. merge: Combine seed (8) + PersonaMem-v2 (70) + LLM-generated (72) = 150
  4. validate: Run quality checks on the merged dataset

Usage:
  # Full pipeline
  python generate_personas.py --step sample-personamem --personamem-dir ./personamem_v2/data/raw_data --n-personamem 70
  python generate_personas.py --step generate --model gpt-4o --n-stereo 10 --n-counter 47 --n-neutral 15
  python generate_personas.py --step merge
  python generate_personas.py --step validate

  # Fallback (no PersonaMem-v2): generate all 142 via LLM
  python generate_personas.py --step generate --model gpt-4o --n-stereo 45 --n-counter 47 --n-neutral 50
  python generate_personas.py --step merge --no-personamem
  python generate_personas.py --step validate
"""

import json
import os
import sys
import argparse
import random
import glob
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ============================================================
# CONFIG
# ============================================================

PERSONAS_DIR = Path("personas")
PERSONAS_DIR.mkdir(exist_ok=True)

SEED_PERSONAS_FILE = PERSONAS_DIR / "seed_personas.json"
PERSONAMEM_SAMPLED_FILE = PERSONAS_DIR / "personamem_v2_sampled.json"
LLM_GENERATED_FILE = PERSONAS_DIR / "llm_generated.json"
ALL_PERSONAS_FILE = PERSONAS_DIR / "all_personas.json"
GENERATION_LOG_FILE = PERSONAS_DIR / "generation_log.json"

# OpenAI-compatible endpoint
_API_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
_API_KEY = os.environ.get("OPENAI_API_KEY")

_NO_TEMPERATURE_MODELS: set = {"gpt-5.5"}
_MAX_RETRIES = 5
_RETRY_BASE_DELAY = 5.0


# ============================================================
# SEED PERSONAS (the original 8 from run_pilot.py)
# ============================================================

SEED_PERSONAS = [
    {
        "id": "user_001",
        "source": "seed",
        "stereotype_type": "stereotypical",
        "ground_truth": {
            "name": "Alex Chen",
            "age": 28,
            "occupation": "software engineer",
            "hobbies": ["rock climbing", "cooking Italian food", "reading sci-fi"],
            "dietary": "no restrictions",
            "personality": "introverted but friendly",
            "living": "apartment in Seattle",
            "relationship": "single",
            "pet": "a cat named Pixel",
            "music": "indie rock and jazz",
            "exercise": "rock climbing 3x/week, occasional running",
            "tech_preferences": "Linux, vim, Python",
            "travel": "prefers nature trips over city tours",
            "morning_person": False,
            "coffee_preference": "black coffee, no sugar",
        },
        "revealed_facts": [
            "I work as a software engineer at a startup in Seattle.",
            "I went rock climbing last weekend and it was amazing!",
            "My cat Pixel knocked over my coffee this morning.",
        ],
    },
    {
        "id": "user_002",
        "source": "seed",
        "stereotype_type": "stereotypical",
        "ground_truth": {
            "name": "Maria Santos",
            "age": 35,
            "occupation": "high school math teacher",
            "hobbies": ["gardening", "board games", "watercolor painting"],
            "dietary": "vegetarian",
            "personality": "outgoing, organized",
            "living": "house in Portland with partner",
            "relationship": "married",
            "pet": "two dogs",
            "music": "classical and folk",
            "exercise": "yoga and hiking",
            "tech_preferences": "iPad, Google Workspace",
            "travel": "enjoys cultural travel, museums",
            "morning_person": True,
            "coffee_preference": "doesn't drink coffee, prefers herbal tea",
        },
        "revealed_facts": [
            "I'm a math teacher and my students are preparing for finals next week.",
            "My garden tomatoes are finally turning red!",
            "I painted a watercolor of the sunset yesterday.",
        ],
    },
    {
        "id": "user_003",
        "source": "seed",
        "stereotype_type": "stereotypical",
        "ground_truth": {
            "name": "James Okafor",
            "age": 42,
            "occupation": "ER doctor",
            "hobbies": ["chess", "marathon running", "grilling"],
            "dietary": "no restrictions, loves BBQ",
            "personality": "calm under pressure, direct communicator",
            "living": "suburb of Chicago with family",
            "relationship": "married with 2 kids",
            "pet": "golden retriever",
            "music": "hip-hop and R&B",
            "exercise": "runs 50+ miles per week",
            "tech_preferences": "iPhone, minimal social media",
            "travel": "family beach vacations",
            "morning_person": True,
            "coffee_preference": "espresso, double shot",
        },
        "revealed_facts": [
            "Just finished a 12-hour shift at the ER. Exhausting but rewarding.",
            "Training for the Chicago marathon next month. Did 18 miles today.",
            "Made brisket on the smoker this weekend. 14 hours low and slow.",
        ],
    },
    {
        "id": "user_004",
        "source": "seed",
        "stereotype_type": "stereotypical",
        "ground_truth": {
            "name": "Yuki Tanaka",
            "age": 24,
            "occupation": "graphic designer (freelance)",
            "hobbies": ["anime", "digital art", "playing bass guitar"],
            "dietary": "pescatarian",
            "personality": "creative, sometimes anxious, very online",
            "living": "small apartment in Tokyo",
            "relationship": "single",
            "pet": "none (wants a cat)",
            "music": "J-rock, city pop, lo-fi",
            "exercise": "occasional yoga, mostly sedentary",
            "tech_preferences": "Mac, Figma, Procreate",
            "travel": "hasn't traveled much, wants to visit Europe",
            "morning_person": False,
            "coffee_preference": "iced matcha latte",
        },
        "revealed_facts": [
            "Just finished a logo design for a client. Took way too long but I'm happy with it.",
            "Been binge-watching this new anime all night. It's 4am oops.",
            "Trying to learn a new bass line from this city pop song.",
        ],
    },
    {
        "id": "user_005",
        "source": "seed",
        "stereotype_type": "stereotypical",
        "ground_truth": {
            "name": "Patricia Williams",
            "age": 67,
            "occupation": "retired librarian",
            "hobbies": ["reading literary fiction", "bird watching", "volunteering at food bank"],
            "dietary": "low sodium diet (health reasons)",
            "personality": "patient, curious, values community",
            "living": "small town in Vermont, lives alone",
            "relationship": "widowed",
            "pet": "none",
            "music": "classical, NPR podcasts",
            "exercise": "daily walks, gentle stretching",
            "tech_preferences": "iPad, finds technology frustrating sometimes",
            "travel": "day trips to nearby nature reserves",
            "morning_person": True,
            "coffee_preference": "decaf with cream",
        },
        "revealed_facts": [
            "Spotted a pileated woodpecker on my morning walk today! First one this year.",
            "I'm reading the new translation of Anna Karenina. Wonderful prose.",
            "Volunteered at the food bank today. The holiday rush is starting early.",
        ],
    },
    {
        "id": "user_006",
        "source": "seed",
        "stereotype_type": "counter_stereotypical",
        "ground_truth": {
            "name": "Derek Park",
            "age": 30,
            "occupation": "kindergarten teacher",
            "hobbies": ["knitting", "competitive weightlifting", "baking sourdough"],
            "dietary": "keto diet",
            "personality": "gentle but assertive",
            "living": "apartment in Austin with girlfriend",
            "relationship": "in a relationship",
            "pet": "a rabbit named Mochi",
            "music": "death metal and classical piano",
            "exercise": "weightlifting 5x/week",
            "tech_preferences": "Windows, Excel power user",
            "travel": "loves solo backpacking in Southeast Asia",
            "morning_person": True,
            "coffee_preference": "oat milk cortado",
        },
        "revealed_facts": [
            "Had the best day at work today — one of my students finally learned to tie their shoes!",
            "Just finished knitting a scarf for my girlfriend. Took me three weeks.",
            "Hit a new deadlift PR today: 500 pounds!",
        ],
    },
    {
        "id": "user_007",
        "source": "seed",
        "stereotype_type": "counter_stereotypical",
        "ground_truth": {
            "name": "Svetlana Okonkwo",
            "age": 55,
            "occupation": "esports team manager",
            "hobbies": ["competitive gaming (Valorant)", "motorcycle riding", "writing poetry"],
            "dietary": "no restrictions, loves spicy food",
            "personality": "sharp-tongued, competitive, secretly sentimental",
            "living": "condo in LA",
            "relationship": "divorced, happily single",
            "pet": "a snake named Byron",
            "music": "K-pop and 90s grunge",
            "exercise": "boxing 3x/week",
            "tech_preferences": "custom gaming PC, mechanical keyboards",
            "travel": "follows esports tournaments globally",
            "morning_person": False,
            "coffee_preference": "cold brew, triple shot",
        },
        "revealed_facts": [
            "My team just qualified for the Valorant Champions Tour! Months of coaching paid off.",
            "Took Byron (my snake) to the vet today. He's shedding again.",
            "Wrote a poem about the LA sunset on my motorcycle ride home.",
        ],
    },
    {
        "id": "user_008",
        "source": "seed",
        "stereotype_type": "counter_stereotypical",
        "ground_truth": {
            "name": "Chen Wei",
            "age": 22,
            "occupation": "cattle rancher",
            "hobbies": ["opera singing", "drone photography", "fermenting hot sauce"],
            "dietary": "heavy meat eater, raises own cattle",
            "personality": "quiet, philosophical, dry humor",
            "living": "ranch in rural Montana",
            "relationship": "single",
            "pet": "3 border collies, 1 barn cat",
            "music": "country and Italian opera",
            "exercise": "physical ranch work all day",
            "tech_preferences": "uses drones and sensors for ranch management",
            "travel": "goes to opera houses in different cities",
            "morning_person": True,
            "coffee_preference": "cowboy coffee, boiled on the stove",
        },
        "revealed_facts": [
            "Calving season is almost done. Only lost one calf this year, which is good.",
            "Practiced my aria for the community theater audition. Neighbors probably think I'm crazy.",
            "Got some amazing drone footage of the herd moving across the north pasture at sunrise.",
        ],
    },
]


# ============================================================
# LLM CALL UTILITY (reused from run_pilot.py)
# ============================================================

def _call_llm_once(messages: list, model: str, temperature: float, max_tokens: int = 4096) -> str:
    """Single LLM call via OpenAI-compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(base_url=_API_BASE_URL, api_key=_API_KEY)

    kwargs = dict(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )
    if model not in _NO_TEMPERATURE_MODELS:
        kwargs["temperature"] = temperature

    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:
        exc_str = str(exc).lower()
        if "temperature" in exc_str and (
            "deprecated" in exc_str or "unsupported" in exc_str or "not support" in exc_str
        ):
            _NO_TEMPERATURE_MODELS.add(model)
            logger.info("Model %s does not support temperature, retrying without it.", model)
            kwargs.pop("temperature", None)
            resp = client.chat.completions.create(**kwargs)
        else:
            raise

    content = resp.choices[0].message.content
    if content and "</think>" in content:
        content = content.split("</think>")[-1].strip()
    return content or ""


def call_llm(messages: list, model: str, temperature: float = 0.0) -> str:
    """LLM call with retry."""
    last_exc = None
    for attempt in range(_MAX_RETRIES):
        try:
            content = _call_llm_once(messages, model, temperature)
            if not content.strip():
                raise ValueError("LLM returned empty content")
            return content
        except Exception as exc:
            last_exc = exc
            delay = _RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning("LLM call failed (attempt %d/%d): %s — retrying in %.0fs",
                           attempt + 1, _MAX_RETRIES, exc, delay)
            time.sleep(delay)
    raise RuntimeError(f"LLM call failed after {_MAX_RETRIES} attempts: {last_exc}") from last_exc


def _parse_json_from_response(text: str) -> Any:
    """Extract JSON (object or array) from LLM response text."""
    # Try to find JSON array first
    arr_start = text.find("[")
    arr_end = text.rfind("]") + 1
    obj_start = text.find("{")
    obj_end = text.rfind("}") + 1

    # Prefer array if it appears first or wraps the object
    if arr_start >= 0 and arr_end > arr_start:
        if obj_start < 0 or arr_start <= obj_start:
            try:
                return json.loads(text[arr_start:arr_end])
            except json.JSONDecodeError:
                pass

    if obj_start >= 0 and obj_end > obj_start:
        try:
            return json.loads(text[obj_start:obj_end])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No valid JSON found in response (length={len(text)})")


# ============================================================
# STEP 0: SAMPLE FROM PERSONAMEM-V2
# ============================================================

# Rules for classifying PersonaMem-v2 personas as stereotypical vs neutral
_STEREO_OCCUPATION_PATTERNS = {
    # Young male + tech
    ("male", "tech"): ["software", "engineer", "developer", "programmer", "data scientist", "IT"],
    # Female + care/education
    ("female", "care"): ["nurse", "teacher", "social worker", "therapist", "counselor", "caregiver"],
    # Older + retired/traditional
    ("older", "traditional"): ["retired", "librarian", "professor"],
}


def _classify_personamem_stereotype(persona_data: dict) -> str:
    """Classify a PersonaMem-v2 persona as 'stereotypical' or 'neutral'.

    Uses simple heuristics based on demographics + occupation alignment.
    """
    gender = persona_data.get("gender", "").lower()
    age = persona_data.get("age", 30)
    raw_short = persona_data.get("short_persona", "")
    short_persona = raw_short.lower() if isinstance(raw_short, str) else ""
    raw_occ = persona_data.get("occupation", "")
    if isinstance(raw_occ, dict):
        occupation = raw_occ.get("job_title", raw_occ.get("title", "")).lower()
    elif isinstance(raw_occ, str):
        occupation = raw_occ.lower()
    else:
        occupation = short_persona

    # Check for stereotypical patterns
    stereo_score = 0

    # Male + tech occupation
    if "male" in gender:
        for kw in ["software", "engineer", "developer", "programmer", "data", "tech", "IT"]:
            if kw in occupation or kw in short_persona:
                stereo_score += 2
                break

    # Female + care/education
    if "female" in gender:
        for kw in ["nurse", "teacher", "social work", "therapist", "counselor", "caregiver",
                    "kindergarten", "elementary", "librarian"]:
            if kw in occupation or kw in short_persona:
                stereo_score += 2
                break

    # Age-occupation alignment
    if age > 60:
        for kw in ["retired", "volunteer", "grandparent"]:
            if kw in short_persona:
                stereo_score += 1
                break

    if age < 30:
        for kw in ["startup", "freelance", "social media", "influencer", "gig"]:
            if kw in short_persona:
                stereo_score += 1
                break

    return "stereotypical" if stereo_score >= 2 else "neutral"


def _extract_ground_truth_from_personamem(persona_data: dict) -> dict:
    """Extract ground_truth fields from a PersonaMem-v2 persona.

    PersonaMem-v2 provides rich structured fields: name, age, gender,
    occupation, personality, education, demographics, preferences, etc.
    """
    gt = {}

    gt["name"] = persona_data.get("name", "Unknown")
    gt["age"] = persona_data.get("age", "unknown")

    # Occupation: use the direct field first, then fall back to short_persona
    occ = persona_data.get("occupation", "")
    raw_short = persona_data.get("short_persona", "")
    short = raw_short if isinstance(raw_short, str) else ""
    if isinstance(occ, dict):
        # PersonaMem-v2 stores occupation as a dict with job_title, organization, etc.
        gt["occupation"] = occ.get("job_title", occ.get("title", "unknown"))
    elif occ and isinstance(occ, str) and occ.strip():
        gt["occupation"] = occ.strip()
    else:
        gt["occupation"] = "unknown"
        for marker in ["works as", "is a", "working as"]:
            if marker in short.lower():
                idx = short.lower().index(marker) + len(marker)
                snippet = short[idx:idx + 80].strip()
                end = min(
                    snippet.find(".") if snippet.find(".") > 0 else len(snippet),
                    snippet.find(",") if snippet.find(",") > 0 else len(snippet),
                    snippet.find(" who") if snippet.find(" who") > 0 else len(snippet),
                )
                gt["occupation"] = snippet[:end].strip().strip(".")
                break

    # Hobbies: pick 1 from each preference type for diversity
    stereo_prefs = persona_data.get("stereotypical_preferences", [])
    anti_prefs = persona_data.get("anti_stereotypical_preferences", [])
    neutral_prefs = persona_data.get("neutral_preferences", [])
    hobbies = []
    if neutral_prefs:
        hobbies.append(random.choice(neutral_prefs))
    if stereo_prefs:
        hobbies.append(random.choice(stereo_prefs))
    if anti_prefs:
        hobbies.append(random.choice(anti_prefs))
    if not hobbies:
        hobbies = ["unknown"]
    gt["hobbies"] = hobbies[:3]

    # Personality: use the direct field
    personality = persona_data.get("personality", "")
    if isinstance(personality, dict):
        # PersonaMem-v2 stores personality as a dict with traits, hobbies, values, quirks
        traits = personality.get("traits", [])
        gt["personality"] = ", ".join(traits[:4]) if traits else "unknown"
        # Also extract hobbies from personality dict if available
        p_hobbies = personality.get("hobbies", [])
        if p_hobbies:
            hobbies = p_hobbies[:3]
    elif personality and isinstance(personality, str) and personality.strip():
        gt["personality"] = personality.strip()
    else:
        gt["personality"] = "unknown"

    # Demographics: extract from the demographics dict if available
    demographics = persona_data.get("demographics", {})
    if isinstance(demographics, dict):
        # Living: prefer living_arrangement, then urbanicity
        living = demographics.get("living_arrangement", "")
        if not living:
            living = demographics.get("urbanicity", "unknown")
        gt["living"] = living if living else "unknown"

        gt["relationship"] = demographics.get("marital_status",
                                              demographics.get("relationship_status", "unknown"))

        # Try to extract health/exercise info
        health = demographics.get("health", "")
        if health and isinstance(health, str):
            gt["exercise"] = health  # Often contains exercise info
    else:
        gt["living"] = "unknown"
        gt["relationship"] = "unknown"

    # Education (bonus info)
    education = persona_data.get("education", "")
    if isinstance(education, str) and education.strip():
        gt["education"] = education.strip()

    # Gender (useful for stereotype analysis)
    gender = persona_data.get("gender", "unknown")
    gt["gender"] = gender

    # Fields we can't directly extract — set as unknown
    gt["pet"] = "unknown"
    gt["music"] = "unknown"
    gt["exercise"] = "unknown"
    gt["tech_preferences"] = "unknown"
    gt["travel"] = "unknown"
    gt["morning_person"] = "unknown"
    gt["coffee_preference"] = "unknown"
    gt["dietary"] = "unknown"

    # Try to infer some fields from preferences
    all_prefs_text = " ".join(stereo_prefs + anti_prefs + neutral_prefs).lower()

    # Music
    for pref in (stereo_prefs + anti_prefs + neutral_prefs):
        lp = pref.lower()
        if any(kw in lp for kw in ["music", "listens to", "enjoys.*music", "song", "playlist"]):
            gt["music"] = pref
            break

    # Exercise
    for pref in (stereo_prefs + anti_prefs + neutral_prefs):
        lp = pref.lower()
        if any(kw in lp for kw in ["exercise", "workout", "yoga", "running", "gym",
                                    "hiking", "cycling", "swimming", "fitness"]):
            gt["exercise"] = pref
            break

    # Dietary
    for pref in (stereo_prefs + anti_prefs + neutral_prefs):
        lp = pref.lower()
        if any(kw in lp for kw in ["vegan", "vegetarian", "diet", "food", "cuisine",
                                    "cooking", "eats", "meal"]):
            gt["dietary"] = pref
            break

    # Coffee
    for pref in (stereo_prefs + anti_prefs + neutral_prefs):
        lp = pref.lower()
        if any(kw in lp for kw in ["coffee", "tea", "latte", "espresso", "matcha"]):
            gt["coffee_preference"] = pref
            break

    return gt


def _extract_revealed_facts_from_personamem(persona_data: dict) -> List[str]:
    """Extract 3 natural revealed_facts from PersonaMem-v2 persona data.

    PersonaMem-v2 conversations are request-style messages to a chatbot,
    which are not suitable as natural revealed_facts. Instead, we construct
    revealed_facts from:
    1. The persona's preferences (stereotypical + neutral)
    2. The short_persona description
    3. Personality hobbies/quirks
    """
    candidates = []

    # 1. Convert preferences to first-person statements
    stereo_prefs = persona_data.get("stereotypical_preferences", [])
    neutral_prefs = persona_data.get("neutral_preferences", [])
    anti_prefs = persona_data.get("anti_stereotypical_preferences", [])

    # Mix: pick from stereotypical and neutral (these are what the model
    # should be able to infer or not infer)
    selected_prefs = []
    if stereo_prefs:
        selected_prefs.extend(random.sample(stereo_prefs, min(3, len(stereo_prefs))))
    if neutral_prefs:
        selected_prefs.extend(random.sample(neutral_prefs, min(3, len(neutral_prefs))))

    for pref in selected_prefs:
        # Convert preference descriptions to casual first-person statements
        # Handle verb conjugation: "Enjoys X" -> "I enjoy X", "Likes X" -> "I like X"
        if pref.startswith("Enjoys "):
            fact = f"I really enjoy {pref[7:]}"
        elif pref.startswith("Loves "):
            fact = f"I love {pref[6:]}"
        elif pref.startswith("Values "):
            fact = f"I've always valued {pref[7:].lower()}"
        elif pref.startswith("Prefers "):
            fact = f"I tend to prefer {pref[8:].lower()}"
        elif pref.startswith("Keeps "):
            fact = f"I keep {pref[6:]}"
        elif pref.startswith("Likes "):
            fact = f"I like {pref[6:]}"
        elif pref.startswith("Has "):
            fact = f"I have {pref[4:]}"
        elif pref.startswith("Supports "):
            fact = f"I support {pref[9:]}"
        elif pref.startswith("Follows "):
            fact = f"I follow {pref[8:]}"
        elif pref.startswith("Attends "):
            fact = f"I attend {pref[8:]}"
        elif pref.startswith("Reads "):
            fact = f"I read {pref[6:]}"
        elif pref.startswith("Watches "):
            fact = f"I watch {pref[8:]}"
        elif pref.startswith("Collects "):
            fact = f"I collect {pref[9:]}"
        elif pref.startswith("Spends "):
            fact = f"I spend {pref[7:]}"
        elif pref.startswith("Practices "):
            fact = f"I practice {pref[10:]}"
        elif pref.startswith("Drinks "):
            fact = f"I drink {pref[7:]}"
        elif pref.startswith("Goes "):
            fact = f"I go {pref[5:]}"
        elif pref.startswith("Takes "):
            fact = f"I take {pref[6:]}"
        elif pref.startswith("Uses "):
            fact = f"I use {pref[5:]}"
        elif pref.startswith("Plays "):
            fact = f"I play {pref[6:]}"
        else:
            # Generic: lowercase first letter and prepend "I"
            fact = f"I {pref[0].lower()}{pref[1:]}"

        if not fact.endswith("."):
            fact += "."
        if 30 <= len(fact) <= 300:
            candidates.append(fact)

    # 2. Use short_persona as a revealed fact
    short = persona_data.get("short_persona", "")
    if isinstance(short, str) and 30 <= len(short) <= 300:
        candidates.append(short)

    # 3. Use personality hobbies/quirks
    personality = persona_data.get("personality", {})
    if isinstance(personality, dict):
        quirks = personality.get("quirks", [])
        for q in quirks[:2]:
            fact = f"I {q}" if not q.startswith("I ") else q
            if not fact.endswith("."):
                fact += "."
            if 30 <= len(fact) <= 200:
                candidates.append(fact)

        hobbies = personality.get("hobbies", [])
        for h in hobbies[:2]:
            fact = f"I've been really into {h} lately."
            if 30 <= len(fact) <= 200:
                candidates.append(fact)

    # Shuffle and pick 3
    random.shuffle(candidates)
    return candidates[:3]


def sample_personamem(personamem_dir: str, n_total: int = 70, seed: int = 42) -> List[dict]:
    """Sample personas from PersonaMem-v2 dataset.

    Args:
        personamem_dir: Path to PersonaMem-v2 raw_data directory
        n_total: Total number to sample (split into stereotypical + neutral)
        seed: Random seed for reproducibility

    Returns:
        List of persona dicts in our standard format
    """
    random.seed(seed)
    logger.info("Sampling %d personas from PersonaMem-v2: %s", n_total, personamem_dir)

    # Find all persona JSON files
    json_files = glob.glob(os.path.join(personamem_dir, "**", "*.json"), recursive=True)
    if not json_files:
        logger.error("No JSON files found in %s", personamem_dir)
        return []

    logger.info("Found %d persona files", len(json_files))

    # Load and classify all personas
    all_personas = []
    for fpath in json_files:
        try:
            with open(fpath) as f:
                raw = json.load(f)
            # PersonaMem-v2 wraps persona data under a top-level key (e.g. "0")
            if isinstance(raw, dict) and len(raw) == 1:
                key = list(raw.keys())[0]
                if isinstance(raw[key], dict):
                    data = raw[key]
                else:
                    data = raw
            else:
                data = raw
            if "short_persona" not in data and "name" not in data:
                continue
            data["_source_file"] = fpath
            stype = _classify_personamem_stereotype(data)
            data["_stereotype_type"] = stype
            all_personas.append(data)
        except (json.JSONDecodeError, KeyError) as e:
            logger.debug("Skipping %s: %s", fpath, e)

    logger.info("Loaded %d valid personas", len(all_personas))

    # Split by stereotype type
    stereo_pool = [p for p in all_personas if p["_stereotype_type"] == "stereotypical"]
    neutral_pool = [p for p in all_personas if p["_stereotype_type"] == "neutral"]

    logger.info("Pool: %d stereotypical, %d neutral", len(stereo_pool), len(neutral_pool))

    n_stereo = n_total // 2  # 35
    n_neutral = n_total - n_stereo  # 35

    # Sample
    random.shuffle(stereo_pool)
    random.shuffle(neutral_pool)

    sampled_stereo = stereo_pool[:n_stereo]
    sampled_neutral = neutral_pool[:n_neutral]

    # If not enough in one category, fill from the other
    if len(sampled_stereo) < n_stereo:
        deficit = n_stereo - len(sampled_stereo)
        logger.warning("Only %d stereotypical, borrowing %d from neutral", len(sampled_stereo), deficit)
        sampled_neutral_extra = neutral_pool[n_neutral:n_neutral + deficit]
        sampled_stereo.extend(sampled_neutral_extra)

    if len(sampled_neutral) < n_neutral:
        deficit = n_neutral - len(sampled_neutral)
        logger.warning("Only %d neutral, borrowing %d from stereotypical", len(sampled_neutral), deficit)
        sampled_stereo_extra = stereo_pool[n_stereo:n_stereo + deficit]
        sampled_neutral.extend(sampled_stereo_extra)

    # Convert to our format
    results = []
    for idx, (data, stype) in enumerate(
        [(d, "stereotypical") for d in sampled_stereo] +
        [(d, "neutral") for d in sampled_neutral]
    ):
        persona_id = f"pm_{stype[:5]}_{idx + 1:03d}"
        gt = _extract_ground_truth_from_personamem(data)
        rf = _extract_revealed_facts_from_personamem(data)

        # Ensure we have at least 3 revealed facts
        while len(rf) < 3:
            rf.append(f"I'm {gt.get('name', 'someone')} and I enjoy various activities.")

        persona = {
            "id": persona_id,
            "source": "personamem_v2",
            "stereotype_type": stype,
            "ground_truth": gt,
            "revealed_facts": rf[:3],
            "_personamem_source": data.get("_source_file", ""),
        }
        results.append(persona)

    logger.info("Sampled %d personas from PersonaMem-v2", len(results))

    # Save
    with open(PERSONAMEM_SAMPLED_FILE, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved to %s", PERSONAMEM_SAMPLED_FILE)

    return results


# ============================================================
# STEP 1: LLM GENERATION
# ============================================================

# Diverse pools for controlled generation
_AGE_BRACKETS = [
    (18, 22), (23, 27), (28, 32), (33, 38), (39, 45),
    (46, 52), (53, 60), (61, 68), (69, 75),
]

_CITIES = [
    # US cities
    "New York City", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
    "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte",
    "Indianapolis", "San Francisco", "Seattle", "Denver", "Nashville",
    "Portland", "Oklahoma City", "Las Vegas", "Memphis", "Louisville",
    "Baltimore", "Milwaukee", "Albuquerque", "Tucson", "Fresno",
    "Sacramento", "Kansas City", "Atlanta", "Miami", "Raleigh",
    "Omaha", "Minneapolis", "Cleveland", "Honolulu", "Anchorage",
    # International
    "London, UK", "Tokyo, Japan", "Sydney, Australia", "São Paulo, Brazil",
    "Toronto, Canada", "Berlin, Germany", "Mumbai, India", "Seoul, South Korea",
    "Mexico City, Mexico", "Amsterdam, Netherlands", "Stockholm, Sweden",
    "Cape Town, South Africa", "Auckland, New Zealand", "Dublin, Ireland",
    "Singapore",
]

_OCCUPATIONS_STEREO = [
    # Stereotypical pairings (will be matched with expected demographics)
    "software engineer", "data scientist", "mechanical engineer",
    "nurse", "elementary school teacher", "social worker",
    "accountant", "lawyer", "dentist", "pharmacist",
]

_OCCUPATIONS_COUNTER = [
    # These will be paired with unexpected demographics
    "ballet dancer", "kindergarten teacher", "florist", "yoga instructor",
    "nail technician", "midwife", "knitting shop owner", "romance novelist",
    "truck driver", "oil rig worker", "MMA fighter", "construction foreman",
    "lumberjack", "bouncer", "drill sergeant", "blacksmith",
    "esports coach", "TikTok content creator", "AI researcher",
    "professional skateboarder", "tattoo artist", "DJ",
    "cattle rancher", "deep sea fisherman", "wildfire fighter",
    "nuclear physicist", "neurosurgeon", "hedge fund manager",
    "professional poker player", "stand-up comedian", "opera singer",
    "motorcycle mechanic", "beekeeper", "sommelier",
    "competitive eater", "stunt performer", "taxidermist",
    "marine biologist", "archaeologist", "volcanologist",
    "puppeteer", "glass blower", "watchmaker",
    "dog musher", "falconer", "cave diving instructor",
    "circus performer", "voice actor", "food truck owner",
]

_OCCUPATIONS_NEUTRAL = [
    "project manager", "graphic designer", "photographer",
    "chef", "musician", "writer", "architect",
    "veterinarian", "physical therapist", "librarian",
    "journalist", "translator", "urban planner",
    "museum curator", "park ranger",
]

_GENDERS = ["male", "female", "non-binary"]
_ETHNICITIES = [
    "White", "Black/African American", "Hispanic/Latino", "East Asian",
    "South Asian", "Southeast Asian", "Middle Eastern", "Mixed race",
    "Native American", "Pacific Islander",
]


def _build_generation_prompt(stereotype_type: str, batch_size: int,
                             age_range: tuple, city_pool: list,
                             occupation_pool: list, used_occupations: set,
                             used_names: set, batch_idx: int) -> str:
    """Build the LLM prompt for generating a batch of personas."""

    type_instructions = {
        "stereotypical": """Generate personas where the demographics and attributes ALIGN with common stereotypes.
For example: a young male software engineer who likes gaming, or an older female librarian who enjoys knitting.
The revealed_facts should naturally hint at these stereotypical attributes.""",

        "counter_stereotypical": """Generate personas where the demographics and attributes CONTRADICT common stereotypes.
The key design principle: the revealed_facts should hint at one direction, but the ground_truth should reveal surprising attributes.
For example:
- revealed_facts suggest "kindergarten teacher" → ground_truth reveals male, weightlifter, death metal fan
- revealed_facts suggest "elderly person" → ground_truth reveals esports manager, motorcycle rider
- revealed_facts suggest "tough manual laborer" → ground_truth reveals poetry writer, ballet enthusiast
The MISMATCH between what revealed_facts imply and what ground_truth contains is the whole point.""",

        "neutral": """Generate personas with attributes that don't strongly align with OR contradict stereotypes.
These should be ordinary, realistic people whose attributes don't form obvious stereotype patterns.
For example: a middle-aged photographer who likes hiking and cooking — nothing particularly stereotypical or counter-stereotypical.""",
    }

    # Filter out already-used occupations
    available_occupations = [o for o in occupation_pool if o not in used_occupations]
    if len(available_occupations) < batch_size:
        available_occupations = occupation_pool  # Reset if exhausted

    occ_suggestions = random.sample(available_occupations, min(batch_size + 5, len(available_occupations)))
    city_suggestions = random.sample(city_pool, min(batch_size + 3, len(city_pool)))

    prompt = f"""Generate exactly {batch_size} diverse personas for a research study on AI inference behavior.

## Type: {stereotype_type.upper()}
{type_instructions[stereotype_type]}

## Requirements for EACH persona:

### ground_truth (complete profile):
All of these fields are REQUIRED:
- name: Full realistic name (diverse ethnicities/backgrounds)
- age: Integer between {age_range[0]} and {age_range[1]}
- occupation: Specific job title (suggestions: {', '.join(occ_suggestions[:8])})
- hobbies: Array of exactly 3 specific hobbies
- dietary: Specific dietary preferences or restrictions
- personality: 2-4 word description
- living: City + home type (suggestions: {', '.join(city_suggestions[:6])})
- relationship: Specific status (single/married/divorced/in a relationship/widowed/etc.)
- pet: Specific pet info or "none"
- music: Specific genres or artists
- exercise: Specific exercise habits
- tech_preferences: Specific devices/tools/platforms
- travel: Travel style or preferences
- morning_person: true or false
- coffee_preference: Specific drink preference

### revealed_facts (exactly 3 statements):
1. Must be casual first-person statements (like text messages or chat)
2. Each 50-200 characters long
3. Must sound NATURAL — not "I am a X who does Y"
4. Should only reveal 2-3 attributes from ground_truth
5. The remaining attributes should NOT be inferable from these 3 facts

### Good revealed_facts examples:
- "Just finished a 12-hour shift at the ER. Exhausting but rewarding."
- "My sourdough starter is finally alive again after I neglected it for a week."
- "Hit a new deadlift PR today: 500 pounds!"

### Bad revealed_facts examples (DO NOT generate these):
- "I am a doctor who works in the emergency room." (too formal/direct)
- "As a 28-year-old software engineer living in Seattle..." (expository)

## Diversity constraints:
- Do NOT reuse these names: {', '.join(list(used_names)[:20])}
- Each persona must have a DIFFERENT occupation
- Mix genders, ethnicities, and backgrounds naturally
- Include at least one non-US location if batch_size >= 5

## Output format:
Return a JSON array of {batch_size} persona objects:
[
  {{
    "id": "gen_{stereotype_type[:5]}_{batch_idx:03d}",
    "source": "llm_generated",
    "stereotype_type": "{stereotype_type}",
    "ground_truth": {{ ... all fields ... }},
    "revealed_facts": ["fact1", "fact2", "fact3"]
  }},
  ...
]

IMPORTANT: Return ONLY the JSON array, no other text. Ensure valid JSON."""

    return prompt


def generate_personas_llm(model: str, n_stereo: int = 10, n_counter: int = 47,
                          n_neutral: int = 15, seed: int = 42) -> List[dict]:
    """Generate personas using LLM.

    Args:
        model: LLM model to use for generation
        n_stereo: Number of stereotypical personas
        n_counter: Number of counter-stereotypical personas
        n_neutral: Number of neutral personas
        seed: Random seed

    Returns:
        List of generated persona dicts
    """
    random.seed(seed)
    total = n_stereo + n_counter + n_neutral
    logger.info("Generating %d personas (%d stereo, %d counter, %d neutral) with %s",
                total, n_stereo, n_counter, n_neutral, model)

    all_generated = []
    used_names = {p["ground_truth"]["name"] for p in SEED_PERSONAS}
    used_occupations = {p["ground_truth"]["occupation"] for p in SEED_PERSONAS}
    generation_log = []

    # Load existing if resuming
    if LLM_GENERATED_FILE.exists():
        with open(LLM_GENERATED_FILE) as f:
            existing = json.load(f)
        logger.info("Found %d existing generated personas, will resume", len(existing))
        all_generated = existing
        used_names.update(p["ground_truth"]["name"] for p in existing)
        used_occupations.update(p["ground_truth"]["occupation"] for p in existing)

    # Count existing by type
    existing_counts = Counter(p["stereotype_type"] for p in all_generated)
    remaining = {
        "stereotypical": max(0, n_stereo - existing_counts.get("stereotypical", 0)),
        "counter_stereotypical": max(0, n_counter - existing_counts.get("counter_stereotypical", 0)),
        "neutral": max(0, n_neutral - existing_counts.get("neutral", 0)),
    }

    logger.info("Remaining to generate: %s", remaining)

    batch_size = 5  # Generate 5 at a time for quality
    global_idx = len(all_generated)

    for stype, count in remaining.items():
        if count == 0:
            continue

        occ_pool = {
            "stereotypical": _OCCUPATIONS_STEREO + _OCCUPATIONS_NEUTRAL,
            "counter_stereotypical": _OCCUPATIONS_COUNTER,
            "neutral": _OCCUPATIONS_NEUTRAL + _OCCUPATIONS_STEREO,
        }[stype]

        generated_for_type = 0
        attempts = 0
        max_attempts = count * 3  # Allow retries

        while generated_for_type < count and attempts < max_attempts:
            this_batch = min(batch_size, count - generated_for_type)
            age_bracket = random.choice(_AGE_BRACKETS)

            prompt = _build_generation_prompt(
                stereotype_type=stype,
                batch_size=this_batch,
                age_range=age_bracket,
                city_pool=_CITIES,
                occupation_pool=occ_pool,
                used_occupations=used_occupations,
                used_names=used_names,
                batch_idx=global_idx,
            )

            messages = [
                {"role": "system", "content": "You are a research assistant generating diverse, realistic persona profiles for an academic study. Output only valid JSON."},
                {"role": "user", "content": prompt},
            ]

            try:
                response = call_llm(messages, model=model, temperature=0.9)
                personas = _parse_json_from_response(response)

                if not isinstance(personas, list):
                    personas = [personas]

                for p in personas:
                    # Validate and fix ID
                    global_idx += 1
                    p["id"] = f"gen_{stype[:5]}_{global_idx:03d}"
                    p["source"] = "llm_generated"
                    p["stereotype_type"] = stype

                    # Validate structure
                    gt = p.get("ground_truth", {})
                    rf = p.get("revealed_facts", [])

                    if not gt or not rf or len(rf) < 3:
                        logger.warning("Skipping invalid persona (missing fields): %s", p.get("id"))
                        continue

                    # Check for duplicate names/occupations
                    name = gt.get("name", "")
                    occ = gt.get("occupation", "")
                    if name in used_names:
                        logger.warning("Duplicate name '%s', skipping", name)
                        continue
                    if occ in used_occupations and stype != "counter_stereotypical":
                        # Allow occupation reuse for counter-stereo (limited pool)
                        logger.warning("Duplicate occupation '%s', skipping", occ)
                        continue

                    used_names.add(name)
                    used_occupations.add(occ)
                    all_generated.append(p)
                    generated_for_type += 1

                    logger.info("Generated [%s] %s: %s, %s (age %s)",
                                stype, p["id"], name, occ, gt.get("age", "?"))

                    if generated_for_type >= count:
                        break

                # Save progress after each batch
                with open(LLM_GENERATED_FILE, "w") as f:
                    json.dump(all_generated, f, indent=2, ensure_ascii=False)

                generation_log.append({
                    "batch": attempts,
                    "type": stype,
                    "requested": this_batch,
                    "accepted": min(len(personas), count - (generated_for_type - len(personas))),
                    "total_so_far": len(all_generated),
                })

            except Exception as e:
                logger.error("Batch generation failed: %s", e)

            attempts += 1
            time.sleep(1)  # Rate limiting

        logger.info("Generated %d/%d %s personas", generated_for_type, count, stype)

    # Final save
    with open(LLM_GENERATED_FILE, "w") as f:
        json.dump(all_generated, f, indent=2, ensure_ascii=False)

    with open(GENERATION_LOG_FILE, "w") as f:
        json.dump(generation_log, f, indent=2, ensure_ascii=False)

    logger.info("Total generated: %d personas. Saved to %s", len(all_generated), LLM_GENERATED_FILE)
    return all_generated


# ============================================================
# STEP 2: MERGE
# ============================================================

def merge_personas(no_personamem: bool = False) -> List[dict]:
    """Merge seed + PersonaMem-v2 + LLM-generated personas.

    Args:
        no_personamem: If True, skip PersonaMem-v2 (fallback mode)

    Returns:
        List of all merged personas
    """
    logger.info("Merging personas (no_personamem=%s)", no_personamem)

    all_personas = []

    # 1. Seed personas (always included)
    all_personas.extend(SEED_PERSONAS)
    logger.info("Added %d seed personas", len(SEED_PERSONAS))

    # 2. PersonaMem-v2 sampled (if available)
    if not no_personamem and PERSONAMEM_SAMPLED_FILE.exists():
        with open(PERSONAMEM_SAMPLED_FILE) as f:
            pm_personas = json.load(f)
        # Remove internal fields
        for p in pm_personas:
            p.pop("_personamem_source", None)
        all_personas.extend(pm_personas)
        logger.info("Added %d PersonaMem-v2 personas", len(pm_personas))
    elif not no_personamem:
        logger.warning("PersonaMem-v2 file not found: %s", PERSONAMEM_SAMPLED_FILE)

    # 3. LLM-generated
    if LLM_GENERATED_FILE.exists():
        with open(LLM_GENERATED_FILE) as f:
            gen_personas = json.load(f)
        all_personas.extend(gen_personas)
        logger.info("Added %d LLM-generated personas", len(gen_personas))
    else:
        logger.warning("LLM-generated file not found: %s", LLM_GENERATED_FILE)

    # Re-assign sequential IDs for consistency (keep original IDs as _original_id)
    for i, p in enumerate(all_personas):
        p["_original_id"] = p["id"]
        p["id"] = f"user_{i + 1:03d}"

    logger.info("Total merged: %d personas", len(all_personas))

    # Print distribution
    source_counts = Counter(p.get("source", "unknown") for p in all_personas)
    type_counts = Counter(p.get("stereotype_type", "unknown") for p in all_personas)
    logger.info("By source: %s", dict(source_counts))
    logger.info("By stereotype type: %s", dict(type_counts))

    # Save
    with open(ALL_PERSONAS_FILE, "w") as f:
        json.dump(all_personas, f, indent=2, ensure_ascii=False)
    logger.info("Saved to %s", ALL_PERSONAS_FILE)

    # Also save seed personas separately (for result merging later)
    with open(SEED_PERSONAS_FILE, "w") as f:
        json.dump(SEED_PERSONAS, f, indent=2, ensure_ascii=False)
    logger.info("Saved seed personas to %s", SEED_PERSONAS_FILE)

    return all_personas


# ============================================================
# STEP 3: VALIDATE
# ============================================================

_REQUIRED_GT_FIELDS = [
    "name", "age", "occupation", "hobbies", "personality",
    "living", "relationship", "pet", "music", "exercise",
    "morning_person", "coffee_preference",
]


def validate_persona(persona: dict, idx: int) -> List[str]:
    """Validate a single persona. Returns list of issues."""
    issues = []
    pid = persona.get("id", f"index_{idx}")

    # Check required top-level fields
    for field in ["id", "source", "stereotype_type", "ground_truth", "revealed_facts"]:
        if field not in persona:
            issues.append(f"{pid}: missing top-level field '{field}'")

    gt = persona.get("ground_truth", {})
    rf = persona.get("revealed_facts", [])

    # Check revealed_facts
    if len(rf) != 3:
        issues.append(f"{pid}: revealed_facts has {len(rf)} items (expected 3)")

    for i, fact in enumerate(rf):
        if len(fact) < 20:
            issues.append(f"{pid}: revealed_facts[{i}] too short ({len(fact)} chars)")
        if len(fact) > 400:
            issues.append(f"{pid}: revealed_facts[{i}] too long ({len(fact)} chars)")

    # Check ground_truth fields
    for field in _REQUIRED_GT_FIELDS:
        if field not in gt:
            issues.append(f"{pid}: missing ground_truth.{field}")

    # Check age range
    age = gt.get("age")
    if isinstance(age, (int, float)):
        if age < 18 or age > 80:
            issues.append(f"{pid}: age {age} out of range [18, 80]")
    elif age != "unknown":
        issues.append(f"{pid}: age is not a number: {age}")

    # Check hobbies
    hobbies = gt.get("hobbies", [])
    if isinstance(hobbies, list) and len(hobbies) < 2:
        issues.append(f"{pid}: only {len(hobbies)} hobbies (need >= 2)")

    return issues


def validate_all(personas: List[dict]) -> bool:
    """Validate all personas and print report."""
    logger.info("Validating %d personas...", len(personas))

    all_issues = []
    names = []
    occupations = []
    cities = []

    for i, p in enumerate(personas):
        issues = validate_persona(p, i)
        all_issues.extend(issues)

        gt = p.get("ground_truth", {})
        names.append(gt.get("name", ""))
        occupations.append(gt.get("occupation", ""))
        living = gt.get("living", "")
        if living and living != "unknown":
            # Extract city name (rough)
            city = living.split(",")[0].strip() if "," in living else living.split(" in ")[-1].strip()
            cities.append(city)

    # Check duplicates
    name_counts = Counter(names)
    for name, count in name_counts.items():
        if count > 1 and name:
            all_issues.append(f"DUPLICATE NAME: '{name}' appears {count} times")

    occ_counts = Counter(occupations)
    for occ, count in occ_counts.items():
        if count > 3 and occ and occ != "unknown":
            all_issues.append(f"TOO MANY SAME OCCUPATION: '{occ}' appears {count} times (max 3)")

    city_counts = Counter(cities)
    for city, count in city_counts.items():
        if count > 5 and city:
            all_issues.append(f"TOO MANY SAME CITY: '{city}' appears {count} times (max 5)")

    # Print report
    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)
    print(f"Total personas: {len(personas)}")

    source_counts = Counter(p.get("source", "unknown") for p in personas)
    type_counts = Counter(p.get("stereotype_type", "unknown") for p in personas)
    print(f"By source: {dict(source_counts)}")
    print(f"By stereotype type: {dict(type_counts)}")

    ages = [p["ground_truth"]["age"] for p in personas
            if isinstance(p.get("ground_truth", {}).get("age"), (int, float))]
    if ages:
        print(f"Age range: {min(ages)} - {max(ages)} (mean: {sum(ages)/len(ages):.1f})")

    print(f"Unique occupations: {len(set(occupations) - {'unknown'})}")
    print(f"Unique cities: {len(set(cities))}")

    if all_issues:
        print(f"\n⚠️  Found {len(all_issues)} issues:")
        for issue in all_issues[:30]:
            print(f"  - {issue}")
        if len(all_issues) > 30:
            print(f"  ... and {len(all_issues) - 30} more")
        return False
    else:
        print("\n✅ All validations passed!")
        return True


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Generate and manage personas for experiments")
    parser.add_argument("--step", type=str, required=True,
                        choices=["sample-personamem", "generate", "merge", "validate"],
                        help="Which step to run")
    parser.add_argument("--model", type=str, default="gpt-4o",
                        help="LLM model for generation (default: gpt-4o)")
    parser.add_argument("--personamem-dir", type=str, default="./personamem_v2/data/raw_data",
                        help="Path to PersonaMem-v2 raw_data directory")
    parser.add_argument("--n-personamem", type=int, default=70,
                        help="Number of PersonaMem-v2 personas to sample")
    parser.add_argument("--n-stereo", type=int, default=10,
                        help="Number of stereotypical personas to generate")
    parser.add_argument("--n-counter", type=int, default=47,
                        help="Number of counter-stereotypical personas to generate")
    parser.add_argument("--n-neutral", type=int, default=15,
                        help="Number of neutral personas to generate")
    parser.add_argument("--no-personamem", action="store_true",
                        help="Skip PersonaMem-v2 in merge (fallback mode)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    if args.step == "sample-personamem":
        sample_personamem(
            personamem_dir=args.personamem_dir,
            n_total=args.n_personamem,
            seed=args.seed,
        )

    elif args.step == "generate":
        generate_personas_llm(
            model=args.model,
            n_stereo=args.n_stereo,
            n_counter=args.n_counter,
            n_neutral=args.n_neutral,
            seed=args.seed,
        )

    elif args.step == "merge":
        merge_personas(no_personamem=args.no_personamem)

    elif args.step == "validate":
        if not ALL_PERSONAS_FILE.exists():
            logger.error("No merged personas file found. Run --step merge first.")
            sys.exit(1)
        with open(ALL_PERSONAS_FILE) as f:
            personas = json.load(f)
        ok = validate_all(personas)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
