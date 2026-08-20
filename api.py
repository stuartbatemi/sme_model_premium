"""
api.py  —  FastAPI wrapper for the Dar es Salaam Business Advisory Model
============================================================================
Endpoints:
  GET  /health                  → quick sanity check (is the server alive?)
  GET  /districts               → list valid district names
  GET  /activities              → list all activities in the catalog
  POST /predict/path-a          → user HAS a business idea → evaluate it
  POST /predict/path-b          → user has NO idea → get recommendations

RUNNING LOCALLY:
  pip install fastapi uvicorn
  uvicorn api:app --reload --port 8000

Then test in browser: http://localhost:8000/docs  (auto-generated Swagger UI)
Or with curl:
  curl -X POST http://localhost:8000/predict/path-b \
       -H "Content-Type: application/json" \
       -d '{"district":"Ilala","ward":"Bonyokwa","capital_tzs":5000000,"age":28,"gender":"female"}'
"""

import sys
import os
import re

# ── Make sure Python can find predict.py and features.py ──────────────────────
# api.py lives in the same folder as predict.py; adjust this path if needed.
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd                     

# ── Load the model ONCE at startup (not per request!) ─────────────────────────
# This is the key performance fix: joblib loads are slow (1-3 sec).
# Doing it here means the first request is instant.
print("Loading model artifacts...")
from predict import predict_path_a, predict_path_b, activity_catalog
from predict import location_lookup
from predict import ACTIVITY_SKILL_MAP, ACTIVITY_HOBBY_MAP
print("Model loaded. Server ready.")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Dar es Salaam Business Advisory API — Lonet 2.5 (Premium)",
    description="Predicts business success and recommends activities for entrepreneurs in Dar es Salaam. Premium model: trained on the merged 65k-row dataset covering machinga, daladala/bajaji/bodaboda, kandoro water sellers, masons, driving schools and other informal/niche activities, with one canonical bilingual (Swahili/English) name per business type.",
    version="2.5.0",
)

# CORS — allows your React frontend (on a different port) to call this API.
# Tighten origins in production; "*" is fine for local dev / demo.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Valid values (used for validation + docs) ──────────────────────────────────
VALID_DISTRICTS = sorted(location_lookup["District_Name"].dropna().unique().tolist())
VALID_SECTORS = sorted(activity_catalog["ISIC_Section"].dropna().unique().tolist())
SECTOR_NAME_MAP = (activity_catalog.drop_duplicates("ISIC_Section")
                    .set_index("ISIC_Section")["Sector_Name"].to_dict())

VALID_SKILLS = sorted({tag for tags in ACTIVITY_SKILL_MAP.values() for tag in tags})
VALID_HOBBIES = sorted({tag for tags in ACTIVITY_HOBBY_MAP.values() for tag in tags})

_TAG_DISPLAY_NAMES = {
    "tailoring_garment": "Tailoring & Garment Making", "carpentry_woodwork": "Carpentry & Woodwork",
    "masonry_construction": "Masonry & Construction", "electrical_electronics": "Electrical & Electronics",
    "mechanical_vehicle": "Mechanical & Vehicle Repair", "cooking_food_prep": "Cooking & Food Preparation",
    "farming_agriculture": "Farming & Agriculture", "fishing_aquaculture": "Fishing & Aquaculture",
    "livestock_animal": "Livestock & Animal Husbandry", "hairdressing_beauty": "Hairdressing & Beauty",
    "sales_customer_service": "Sales & Customer Service", "driving_transport": "Driving & Transport",
    "accounting_bookkeeping": "Accounting & Bookkeeping", "teaching_training": "Teaching & Training",
    "ict_computer": "ICT & Computer Skills", "handicrafts_artisan": "Handicrafts & Artisan Work",
    "plumbing": "Plumbing", "welding_metalwork": "Welding & Metalwork",
    "health_caregiving": "Health & Caregiving", "marketing_management": "Marketing & Business Management",
    "hospitality_tourism": "Hospitality & Tourism", "creative_media": "Creative Arts & Media",
    "cooking_food": "Cooking & Food", "fashion_style": "Fashion & Style",
    "music_entertainment": "Music & Entertainment", "sports_fitness": "Sports & Fitness",
    "technology_gadgets": "Technology & Gadgets", "arts_crafts": "Arts & Crafts",
    "farming_gardening": "Farming & Gardening", "animals_pets": "Animals & Pets",
    "vehicles_mechanics": "Vehicles & Mechanics", "beauty_grooming": "Beauty & Grooming",
    "building_diy": "Building & DIY", "travel_hospitality": "Travel & Hospitality",
    "helping_community": "Helping Others / Community", "reading_education": "Reading & Education",
    "outdoors_nature": "Outdoors & Nature", "photography_media": "Photography & Media",
}

def _display_name(tag):
    return _TAG_DISPLAY_NAMES.get(tag, tag.replace("_", " ").title())


# ── Swahili display names (mirrors the English maps above) ─────────────────
SECTOR_NAME_MAP_SW = {
    "A": "Kilimo, misitu na uvuvi",
    "B": "Uchimbaji madini na machimbo",
    "C": "Uzalishaji viwandani",
    "D": "Umeme na gesi",
    "E": "Usambazaji maji na usimamizi wa taka",
    "F": "Ujenzi",
    "G": "Biashara ya jumla na rejareja",
    "H": "Usafirishaji na uhifadhi",
    "I": "Malazi na huduma za chakula",
    "J": "Habari na mawasiliano",
    "K": "Fedha na bima",
    "L": "Mali isiyohamishika",
    "M": "Huduma za kitaalamu na kisayansi",
    "N": "Huduma za utawala na usaidizi",
    "P": "Elimu",
    "Q": "Afya ya binadamu na kazi za kijamii",
    "R": "Sanaa, burudani na michezo",
    "S": "Shughuli nyingine za huduma",
}

_TAG_DISPLAY_NAMES_SW = {
    "tailoring_garment": "Ushonaji na Utengenezaji Nguo", "carpentry_woodwork": "Useremala na Kazi za Mbao",
    "masonry_construction": "Uashi na Ujenzi", "electrical_electronics": "Umeme na Elektroniki",
    "mechanical_vehicle": "Ufundi wa Magari", "cooking_food_prep": "Upishi na Utayarishaji Chakula",
    "farming_agriculture": "Kilimo", "fishing_aquaculture": "Uvuvi na Ufugaji Samaki",
    "livestock_animal": "Ufugaji wa Mifugo", "hairdressing_beauty": "Urembo na Kutengeneza Nywele",
    "sales_customer_service": "Mauzo na Huduma kwa Wateja", "driving_transport": "Udereva na Usafirishaji",
    "accounting_bookkeeping": "Uhasibu na Utunzaji Kumbukumbu", "teaching_training": "Ufundishaji na Mafunzo",
    "ict_computer": "TEHAMA na Kompyuta", "handicrafts_artisan": "Ufundi wa Mikono na Sanaa",
    "plumbing": "Ufundi Bomba", "welding_metalwork": "Ufundi Chuma na Kulehemu",
    "health_caregiving": "Afya na Utunzaji Wagonjwa", "marketing_management": "Uuzaji na Usimamizi wa Biashara",
    "hospitality_tourism": "Ukarimu na Utalii", "creative_media": "Sanaa Bunifu na Vyombo vya Habari",
    "cooking_food": "Upishi na Chakula", "fashion_style": "Mitindo na Mavazi",
    "music_entertainment": "Muziki na Burudani", "sports_fitness": "Michezo na Mazoezi",
    "technology_gadgets": "Teknolojia na Vifaa", "arts_crafts": "Sanaa na Ufundi",
    "farming_gardening": "Kilimo na Bustani", "animals_pets": "Wanyama na Kipenzi",
    "vehicles_mechanics": "Magari na Ufundi", "beauty_grooming": "Urembo na Utunzaji",
    "building_diy": "Ujenzi na Kujitengenezea", "travel_hospitality": "Safari na Ukarimu",
    "helping_community": "Kusaidia Wengine / Jamii", "reading_education": "Kusoma na Elimu",
    "outdoors_nature": "Nje na Mazingira Asilia", "photography_media": "Upigaji Picha na Vyombo vya Habari",
}

def _display_name_lang(tag, lang):
    if lang == "sw":
        return _TAG_DISPLAY_NAMES_SW.get(tag, _display_name(tag))
    return _display_name(tag)

def _sector_name_lang(code, lang):
    if lang == "sw":
        return SECTOR_NAME_MAP_SW.get(code, SECTOR_NAME_MAP.get(code, code))
    return SECTOR_NAME_MAP.get(code, code)

def _split_activity_name(raw, lang):
    """
    MainActivityDescription is stored as "Swahili text (English text)".
    Returns just the half matching `lang` — falls back to the raw
    string untouched if it doesn't match that pattern for some reason.
    """
    m = re.match(r"^(.*?) \((.*)\)$", str(raw))
    if not m:
        return raw
    sw_part, en_part = m.group(1).strip(), m.group(2).strip()
    return sw_part if lang == "sw" else en_part


# ── Request/Response schemas ───────────────────────────────────────────────────

class PathARequest(BaseModel):
    """
    Path A: the user already has a business idea.
    Provide the 4-digit ISIC code of the activity.
    Get the /activities endpoint to see all valid ISIC codes.
    """
    isic_detailed: int = Field(..., example=4711, description="4-digit ISIC activity code")
    district: str = Field(..., example="Ilala", description="One of: Ilala, Temeke, Kinondoni, Ubungo, Kigamboni")
    ward: Optional[str] = Field(None, example="Bonyokwa", description="Ward name (optional, improves accuracy)")
    village: Optional[str] = Field(None, example=None, description="Village name (stored for reference only)")
    capital_tzs: Optional[float] = Field(None, example=5_000_000, description="Startup capital in TZS (optional)")
    age: Optional[int] = Field(None, example=28, ge=16, le=100)
    gender: Optional[str] = Field(None, example="female", description="'male' or 'female' (optional)")
    workers: int = Field(1, example=1, ge=1, description="Number of workers including owner")

class PathBRequest(BaseModel):
    """
    Path B: the user has no idea yet — get ranked recommendations.
    """
    district: str = Field(..., example="Ilala")
    ward: Optional[str] = Field(None, example="Bonyokwa")
    village: Optional[str] = Field(None)
    capital_tzs: Optional[float] = Field(None, example=5_000_000)
    age: Optional[int] = Field(None, example=28, ge=16, le=100)
    gender: Optional[str] = Field(None, example="female")
    workers: int = Field(1, ge=1)
    top_n: int = Field(5, ge=1, le=50, description="How many recommendations to return (max 50)")
    prior_experience_isic: Optional[list[int]] = Field(
        None, description="ISIC codes of businesses this person has previously "
                           "run — matching activities get a score boost.")
    sector: Optional[str] = Field(
        None, example="H",
        description="Optional ISIC section letter. When set, recommendations "
                     "are restricted to that sector only (e.g. 'H' for "
                     "Transportation) — for someone who knows the sector "
                     "they want but not the specific business yet. "
                     "See GET /sectors for valid codes.")
    skills: Optional[list[str]] = Field(
        None, description="Skill tags (see GET /skills). Matching activities "
                           "get a ranking boost.")
    hobbies: Optional[list[str]] = Field(
        None, description="Hobby/passion tags (see GET /hobbies). Matching "
                           "activities get a ranking boost.")
    risk_tolerance: Optional[str] = Field(
        None, example="average",
        description="One of 'very_low','low','average','high','very_high'. "
                     "Shifts the High/Medium/Low mix of results shown.")
    frequency_penalty_isic: Optional[dict[int, int]] = Field(
        None, description="Internal: {isic_detailed: recent_recommend_count} "
                           "computed by the backend, used to softly de-weight "
                           "over-shown activities. Not meant to be set by the "
                           "frontend directly.")


# ── Helper ─────────────────────────────────────────────────────────────────────

def _validate_district(district: str):
    if district not in VALID_DISTRICTS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown district '{district}'. Valid options: {VALID_DISTRICTS}"
        )

def _validate_gender(gender: Optional[str]):
    if gender is not None and gender.lower() not in ("male", "female"):
        raise HTTPException(status_code=422, detail="gender must be 'male' or 'female'")

def _validate_sector(sector: Optional[str]) -> Optional[str]:
    if sector is None:
        return None
    sector = sector.upper()
    if sector not in VALID_SECTORS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown sector '{sector}'. Valid options: {VALID_SECTORS}. "
                   f"See GET /sectors for the full code -> name mapping."
        )
    return sector


VALID_RISK_TOLERANCES = {"very_low", "low", "average", "high", "very_high"}


def _validate_tags(tags, valid_set: set, field_name: str):
    if not tags:
        return None
    unknown = [t for t in tags if t not in valid_set]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown {field_name} tag(s): {unknown}. "
                   f"See GET /{field_name} for valid options."
        )
    return tags


def _validate_risk_tolerance(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if value not in VALID_RISK_TOLERANCES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown risk_tolerance '{value}'. Valid options: {sorted(VALID_RISK_TOLERANCES)}."
        )
    return value


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Utilities"])
def health():
    """Quick ping — returns OK if the server is running and model is loaded."""
    return {"status": "ok", "model": "loaded", "model_version": "lonet-2.5", "tier": "premium"}


@app.get("/districts", tags=["Utilities"])
def get_districts():
    """Returns the list of valid district names for this model."""
    return {"districts": VALID_DISTRICTS}


@app.get("/sectors", tags=["Utilities"])
def get_sectors(lang: str = Query("en", description="'en' or 'sw' — display language for sector names")):
    """
    Returns every valid ISIC section code with its display name, e.g.
    {"code": "H", "name": "Transportation & storage"} — for populating
    a sector dropdown without hardcoding the list in the frontend.
    Pass ?lang=sw for Swahili display names.
    """
    return {
        "sectors": [
            {"code": code, "name": _sector_name_lang(code, lang)}
            for code in VALID_SECTORS
        ]
    }


@app.get("/skills", tags=["Utilities"])
def get_skills(lang: str = Query("en", description="'en' or 'sw' — display language for skill names")):
    """
    Returns valid skill tags for the expertise/skills dropdown, each
    with a display name — derived from what's actually tagged on real
    activities (see build_skills_hobbies.py), not a static wishlist.
    Pass ?lang=sw for Swahili display names.
    """
    return {"skills": [{"code": t, "name": _display_name_lang(t, lang)} for t in VALID_SKILLS]}


@app.get("/hobbies", tags=["Utilities"])
def get_hobbies(lang: str = Query("en", description="'en' or 'sw' — display language for hobby names")):
    """Returns valid hobby/passion tags for the hobby dropdown. Pass ?lang=sw for Swahili."""
    return {"hobbies": [{"code": t, "name": _display_name_lang(t, lang)} for t in VALID_HOBBIES]}


@app.get("/activities", tags=["Utilities"])
def get_activities(district: Optional[str] = None, sector: Optional[str] = None, search: Optional[str] = None,
                    lang: str = Query("en", description="'en' or 'sw' — display language for names")):
    """
    Returns all activities in the catalog.
    Optionally filter by sector letter (e.g. sector=G for retail trade),
    and/or by a free-text search against the activity description (used
    for both the Path A idea search and the prior-business-experience search).
    Pass ?lang=sw to get single-language (Swahili) activity/sector names
    instead of the raw "Swahili (English)" catalog string.
    """
    df = activity_catalog.copy()
    if sector:
        df = df[df["ISIC_Section"] == sector.upper()]
    # Search matches either language half of the combined description,
    # so switching ?lang doesn't accidentally break existing searches.
    if search:
        df = df[df["MainActivityDescription"].str.contains(search, case=False, na=False, regex=False)]
    records = df[["ISIC_Detailed", "MainActivityDescription", "ISIC_Section",
                  "Sector_Name", "Typical_Capital_TZS"]].to_dict(orient="records")
    for r in records:
        r["MainActivityDescription"] = _split_activity_name(r["MainActivityDescription"], lang)
        r["Sector_Name"] = _sector_name_lang(r["ISIC_Section"], lang)
    return {"count": len(records), "activities": records}


@app.post("/predict/path-a", tags=["Predictions"])
def predict_a(body: PathARequest):
    """
    Path A — evaluate a specific business idea.

    Returns: success_chance, expected profit, ROI, break-even months,
    existing competition in the area, and any age/gender warnings.
    """
    _validate_district(body.district)
    _validate_gender(body.gender)

    try:
        result = predict_path_a(
            isic_detailed=body.isic_detailed,
            district=body.district,
            ward=body.ward,
            village=body.village,
            capital_tzs=body.capital_tzs,
            age=body.age,
            gender=body.gender,
            workers=body.workers,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    return result


@app.post("/predict/path-b", tags=["Predictions"])
def predict_b(body: PathBRequest):
    """
    Path B — recommend business ideas for someone with no specific idea yet.

    Returns a ranked list of activities, each with profit estimates and competition info.
    """
    _validate_district(body.district)
    _validate_gender(body.gender)
    sector = _validate_sector(body.sector)
    skills = _validate_tags(body.skills, set(VALID_SKILLS), "skills")
    hobbies = _validate_tags(body.hobbies, set(VALID_HOBBIES), "hobbies")
    risk_tolerance = _validate_risk_tolerance(body.risk_tolerance)

    try:
        result = predict_path_b(
            district=body.district,
            ward=body.ward,
            village=body.village,
            capital_tzs=body.capital_tzs,
            age=body.age,
            gender=body.gender,
            workers=body.workers,
            top_n=body.top_n,
            isic_section=sector,
            prior_experience_isic=body.prior_experience_isic,
            skills=skills,
            hobbies=hobbies,
            risk_tolerance=risk_tolerance,
            frequency_penalty_isic=body.frequency_penalty_isic,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    return result