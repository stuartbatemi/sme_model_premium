"""
predict.py
===========
EXPLANATION:
This is the "front door" of your system. It has two main functions:

  predict_path_a(...)  -> for someone who HAS a business idea.
                           Tells them: success chance + expected profit
                           + a financial report (ROI, break-even, etc.)
                           Capital is OPTIONAL - if they don't have
                           capital yet, we tell them the typical
                           required capital for that activity instead.

  predict_path_b(...)  -> for someone who has NO idea yet.
                           Returns a ranked list of suggested activities,
                           each with its own financial report.

HOW WE AVOID "EVERYONE GETS THE SAME ANSWER" (anti-saturation):
  1. We count how many businesses of each type ALREADY EXIST in the
     user's ward (Ward_Sector_Count, from saturation_lookup.csv).
     A sector that's already crowded gets a lower score - this naturally
     spreads recommendations out across different activities.
  2. Among the top candidates, we pick using WEIGHTED RANDOM SAMPLING
     (better-scoring activities are more likely to be picked, but it's
     not 100% guaranteed) - so two people with similar inputs can get
     different (but still sensible) suggestions.

HOW AGE/GENDER IS USED:
  Using the rule table in features.py (AGE_GENDER_RULES), sectors that
  don't fit the user's age are filtered out / flagged. Remember: this
  rule table is a placeholder - see features.py for details.
"""

import pandas as pd
import numpy as np
import json
import joblib

from features import SECTOR_NAMES, get_age_gender_rule
from ward_geography import COASTAL_WARDS, INLAND_WATER_WARDS
from capital_limits import check_capital_minimum, get_minimum_capital

# ISIC codes that require real water access (marine/lake fishing &
# aquaculture). Used to stop predict_path_b from ever recommending
# these activities to a landlocked district/ward (e.g. fishing in
# Ubungo/Saranga, which has no ocean or lake access).
WATER_DEPENDENT_ISIC = {311, 312, 321, 322}
WATER_ACCESS_WARDS = COASTAL_WARDS | INLAND_WATER_WARDS

def _has_water_access(district, ward):
    """True if this district/ward combination has real coastal or
    documented inland-water access. If only district is known (no
    ward), Kigamboni district counts as water-access (it's entirely
    the coastal peninsula); other districts are treated as not
    guaranteed water-access at the district level, since they contain
    both coastal and inland wards."""
    if ward and ward in WATER_ACCESS_WARDS:
        return True
    if not ward and district and district.strip().lower() == 'kigamboni':
        return True
    return False

MODEL_DIR = './models'

# ------------------------------------------------------------------
# Load all saved artifacts once
# ------------------------------------------------------------------
stage1 = joblib.load(f'{MODEL_DIR}/stage1_linear_regression.joblib')
rf_model = joblib.load(f'{MODEL_DIR}/stage2_random_forest.joblib')
xgb_model = joblib.load(f'{MODEL_DIR}/stage2_xgboost.joblib')

with open(f'{MODEL_DIR}/feature_columns.json') as f:
    cols_info = json.load(f)
STAGE1_COLS = cols_info['stage1_cols']
STAGE2_COLS = cols_info['stage2_cols']
LABEL_MAP = cols_info['label_map']
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

location_lookup = pd.read_csv(f'{MODEL_DIR}/location_lookup.csv')
saturation_lookup = pd.read_csv(f'{MODEL_DIR}/saturation_lookup.csv')
activity_catalog = pd.read_csv(f'{MODEL_DIR}/activity_catalog.csv')

# Section -> skill_intensity_category lookup (constant per ISIC_Section
# by construction — see build_skills_hobbies.py). Needed to reconstruct
# the same Stage-2 one-hot columns the model was trained on.
try:
    _skills_hobbies = pd.read_csv(f'{MODEL_DIR}/activity_skills_hobbies.csv')
    SECTION_SKILL_INTENSITY = (
        _skills_hobbies.groupby('ISIC_Section')['skill_intensity_category']
        .first().to_dict()
    )
    _skills_hobbies['_skill_set'] = _skills_hobbies['related_skills'].fillna('').apply(
        lambda s: set(s.split('|')) if s else set())
    _skills_hobbies['_hobby_set'] = _skills_hobbies['related_hobbies'].fillna('').apply(
        lambda s: set(s.split('|')) if s else set())
    ACTIVITY_SKILL_MAP = _skills_hobbies.set_index('ISIC_Detailed')['_skill_set'].to_dict()
    ACTIVITY_HOBBY_MAP = _skills_hobbies.set_index('ISIC_Detailed')['_hobby_set'].to_dict()
except FileNotFoundError:
    # NOTE: this used to fail 100% silently — no log, no crash — which is
    # exactly how "skills/hobbies dropdown is empty in prod, fine locally"
    # went unnoticed for a whole deploy. If this ever fires again (file
    # missing, not committed, wrong path, etc.), it's now loud on startup
    # instead of quietly returning empty lists forever.
    print(
        f"[STARTUP WARNING] {MODEL_DIR}/activity_skills_hobbies.csv not found — "
        "VALID_SKILLS and VALID_HOBBIES will be EMPTY, and the /skills and "
        "/hobbies endpoints will return empty lists. Check that this file is "
        "committed to git and present in the deployed image."
    )
    SECTION_SKILL_INTENSITY = {}
    ACTIVITY_SKILL_MAP = {}
    ACTIVITY_HOBBY_MAP = {}

ALL_SECTORS = sorted(activity_catalog['ISIC_Section'].unique())


# ------------------------------------------------------------------
# Financial report - pure formulas (NOT machine learning)
# ------------------------------------------------------------------
def financial_report(capital_tzs, monthly_profit_tzs):
    """
     These are standard small-business finance formulas:
      - Annual profit  = monthly profit x 12
      - ROI (%)        = (annual profit / capital) x 100
      - Break-even     = how many months until total profit = capital
                          (i.e. capital / monthly profit)
    """
    annual_profit = monthly_profit_tzs * 12
    roi_pct = (annual_profit / capital_tzs) * 100 if capital_tzs > 0 else None
    breakeven_months = (capital_tzs / monthly_profit_tzs) if monthly_profit_tzs > 0 else None

    return {
        'startup_capital_tzs': round(capital_tzs, 0),
        'expected_monthly_profit_tzs': round(monthly_profit_tzs, 0),
        'expected_annual_profit_tzs': round(annual_profit, 0),
        'roi_percent_per_year': round(roi_pct, 1) if roi_pct is not None else None,
        'breakeven_months': round(breakeven_months, 1) if breakeven_months is not None else None,
    }


# ------------------------------------------------------------------
# Build a feature row for one (location, sector, capital) combination
# ------------------------------------------------------------------
def _get_location_info(district, ward=None):
    """Looks up census numbers for a ward, or falls back to district average."""
    if ward is not None:
        row = location_lookup[(location_lookup.District_Name == district) &
                               (location_lookup.Ward_Name == ward)]
        if len(row) > 0:
            return row.iloc[0]
    # fallback: district-level row (Ward_Name is NaN for district-level rows)
    row = location_lookup[(location_lookup.District_Name == district) &
                           (location_lookup.Ward_Name.isna())]
    if len(row) > 0:
        return row.iloc[0]
    raise ValueError(f"District '{district}' not found in location_lookup.")


def _get_saturation(district, ward, isic_section):
    """How many existing businesses of this sector are in this ward/district?"""
    if ward is not None:
        row = saturation_lookup[(saturation_lookup.District_Name == district) &
                                 (saturation_lookup.Ward_Name == ward) &
                                 (saturation_lookup.ISIC_Section == isic_section)]
        if len(row) > 0:
            return row.iloc[0]['Existing_Business_Count']
    row = saturation_lookup[(saturation_lookup.District_Name == district) &
                             (saturation_lookup.Ward_Name.isna()) &
                             (saturation_lookup.ISIC_Section == isic_section)]
    if len(row) > 0:
        return row.iloc[0]['Existing_Business_Count']
    return 0


def _build_feature_row(district, ward, isic_section, capital_tzs, workers=1):
    loc = _get_location_info(district, ward)
    sat_count = _get_saturation(district, ward, isic_section)

    row = {col: 0 for col in STAGE1_COLS}
    row['Log_Capital'] = np.log(max(capital_tzs, 1))
    row['NumberTotalWorkers'] = workers
    row['Census_WorkingAge_Pop'] = loc['Census_WorkingAge_Pop']
    row['Census_Total'] = loc['Census_Total']
    row['Ward_Sector_Count'] = sat_count

    sector_col = f'ISIC_Section_{isic_section}'
    if sector_col in row:
        row[sector_col] = 1

    district_col = f'District_Name_{district}'
    if district_col in row:
        row[district_col] = 1

    return pd.DataFrame([row])[STAGE1_COLS], sat_count


def _predict_for_row(X_row, isic_section=None):
    """Runs Stage 1 then Stage 2, returns monthly profit + success category."""
    log_profit_pred = stage1.predict(X_row)[0]
    monthly_profit = np.exp(log_profit_pred)

    X2 = X_row.copy()
    X2['Stage1_Predicted_LogProfit'] = log_profit_pred

    # Add the skill-intensity one-hot columns Stage 2 was trained with -
    # these describe the ACTIVITY's category (manual craft, technical,
    # trade/commerce, etc), looked up by ISIC_Section, not user input.
    skill_cat = SECTION_SKILL_INTENSITY.get(isic_section)
    for col in STAGE2_COLS:
        if col.startswith('skill_intensity_category_'):
            X2[col] = 1 if col == f'skill_intensity_category_{skill_cat}' else 0

    for col in STAGE2_COLS:
        if col not in X2.columns:
            X2[col] = 0
    X2 = X2[STAGE2_COLS]

    xgb_pred = xgb_model.predict(X2)[0]
    success_category = INV_LABEL_MAP[xgb_pred]

    return monthly_profit, success_category


# ------------------------------------------------------------------
# PATH A: user HAS a business idea
# ------------------------------------------------------------------
def predict_path_a(isic_detailed, district, ward=None, village=None,
                    capital_tzs=None, age=None, gender=None, workers=1):
    """
    isic_detailed: the 4-digit ISIC code of the activity (from activity_catalog.csv)
    capital_tzs: optional. If None, we use the activity's typical capital.
    """
    activity_rows = activity_catalog[activity_catalog.ISIC_Detailed == isic_detailed]
    if len(activity_rows) == 0:
        raise ValueError(f"Activity ISIC code {isic_detailed} not found in catalog.")
    activity = activity_rows.iloc[0]
    isic_section = activity['ISIC_Section']

    capital_was_provided = capital_tzs is not None

    # ── HARD STOP: capital below realistic minimum for this activity ──
    # Don't waste a model call on a prediction that would be misleading.
    # Tell the person the real minimum immediately and stop here.
    if capital_was_provided:
        min_info = get_minimum_capital(isic_detailed)
        if min_info and capital_tzs < min_info['min_capital_tzs']:
            return {
                'activity': activity['MainActivityDescription'],
                'sector': SECTOR_NAMES.get(isic_section, isic_section),
                'location': {'district': district, 'ward': ward, 'village': village},
                'blocked': True,
                'reason': 'capital_below_minimum',
                'min_capital_tzs': min_info['min_capital_tzs'],
                'your_capital_tzs': capital_tzs,
                'message': (
                    f"TZS {capital_tzs:,.0f} is below the realistic minimum for "
                    f"{activity['MainActivityDescription']}. Businesses of this type in our "
                    f"data need at least TZS {min_info['min_capital_tzs']:,.0f} to start. "
                    f"We haven't run a prediction because the result would be misleading at "
                    f"this capital level — either raise more capital, or try a business type "
                    f"suited to your current budget."
                ),
                'model_version': 'LONeT v2.5',
            }

    if capital_tzs is None:
        capital_tzs = activity['Typical_Capital_TZS']

    X_row, sat_count = _build_feature_row(district, ward, isic_section, capital_tzs, workers)
    monthly_profit, success_category = _predict_for_row(X_row, isic_section)
    report = financial_report(capital_tzs, monthly_profit)

    # Age/gender check
    rule = get_age_gender_rule(isic_section)
    warnings = []
    if age is not None:
        if rule['min_age'] and age < rule['min_age']:
            warnings.append(f"Note: this activity typically requires a minimum age of {rule['min_age']}.")
        if rule['max_age'] and age > rule['max_age']:
            warnings.append(f"Note: this activity may be physically demanding for ages above {rule['max_age']}.")
    if gender is not None and rule['gender_restriction'] is not None:
        if gender.lower() != rule['gender_restriction'].lower():
            warnings.append(f"Note: this activity has historically been associated with {rule['gender_restriction']} owners in this dataset.")
    if isic_detailed in WATER_DEPENDENT_ISIC and not _has_water_access(district, ward):
        warnings.append(
            "Note: this activity requires direct access to the ocean or a lake. "
            f"{ward or district} does not have documented water access, so the financial "
            "estimate below assumes you'd be traveling to a coastal area to fish — it does "
            "not reflect doing this activity locally."
        )
    if capital_was_provided:
        cap_warning = check_capital_minimum(isic_detailed, capital_tzs, activity['MainActivityDescription'])
        if cap_warning:
            warnings.append(cap_warning)

    return {
        'activity': activity['MainActivityDescription'],
        'sector': SECTOR_NAMES.get(isic_section, isic_section),
        'location': {'district': district, 'ward': ward, 'village': village},
        'capital_source': 'user-provided' if capital_was_provided else 'typical for this activity (you did not provide capital)',
        'success_chance': success_category,
        'existing_similar_businesses_in_area': int(sat_count),
        'warnings': warnings,
        'model_version': 'LONeT v2.5',
        **report,
    }


# ------------------------------------------------------------------
# PATH B: user has NO idea -> recommend activities
# ------------------------------------------------------------------
def predict_path_b(district, ward=None, village=None, capital_tzs=None,
                    age=None, gender=None, workers=1, top_n=5,
                    prior_experience_isic=None, isic_section=None,
                    skills=None, hobbies=None, risk_tolerance=None,
                    frequency_penalty_isic=None):
    """
    Returns top_n recommended activities for this person, sorted
    High -> Medium -> Low, with High given the most slots, Medium
    fewer, and Low the fewest (roughly 50% / 30% / 20% of top_n).
    This matches how the app is meant to be used: showing what's
    actually most likely to succeed here, not an even split across
    outcomes. If capital_tzs is None, each candidate uses its own
    typical capital.

    LONET 2.5: candidate pool scales with top_n (more activities per
    ISIC section get evaluated when more results are requested), so
    asking for 20 results draws from a wider slice of the 379-activity
    catalog instead of being capped at 18 (one per section).

    isic_section: optional ISIC section letter (e.g. 'H' for Transport).
    When set, recommendations are drawn ONLY from that sector — for
    someone who already knows the sector they want (e.g. "transportation")
    but not the specific business yet. Caller should validate this
    against a real section code before calling (see api.py).
    skills / hobbies: optional lists of tag strings (see GET /skills,
        GET /hobbies). Activities tagged with a matching skill/hobby
        get a ranking boost — curated keyword-based tag matching (see
        build_skills_hobbies.py), not a learned outcome relationship.
    risk_tolerance: optional one of 'very_low','low','average','high',
        'very_high'. Shifts the High/Medium/Low mix shown.
    frequency_penalty_isic: optional dict {isic_detailed: recent_count}
        for soft-penalizing activities recommended a lot recently across
        all users (Node backend computes this, model just applies it).
    """
    skills_set = set(skills) if skills else set()
    hobbies_set = set(hobbies) if hobbies else set()
    sector_filtered = isic_section is not None

    # How many activities to evaluate per ISIC section, scaled to top_n.
    # top_n=5  -> 2 per section (~36 candidates across all sectors)
    # top_n=10 -> 3 per section (~54 candidates)
    # top_n=20 -> 5 per section (~90 candidates)
    # When restricted to ONE sector, there's no "spread across sectors"
    # to manage — pull enough candidates from that single sector to
    # cover top_n with real headroom, capped by how many activities
    # that sector actually has.
    if sector_filtered:
        section_size = len(activity_catalog[activity_catalog['ISIC_Section'] == isic_section])
        per_section = min(section_size, max(top_n * 2, 12))
    else:
        per_section = max(2, min(8, (top_n // 4) + 2))

    location_has_water = _has_water_access(district, ward)
    sorted_catalog = activity_catalog.sort_values('Count', ascending=False)
    if sector_filtered:
        sorted_catalog = sorted_catalog[sorted_catalog['ISIC_Section'] == isic_section]

    # GEOGRAPHY FIX: skip water-dependent activities (marine/lake fishing,
    # aquaculture) for any district/ward without real water access — so
    # "Marine Fishing" never shows up for Ubungo/Saranga, but legitimately
    # can for Kigamboni/Kunduchi/etc.
    candidate_rows = []
    for isic_section, group in sorted_catalog.groupby('ISIC_Section'):
        taken = 0
        for _, candidate_row in group.iterrows():
            if candidate_row['ISIC_Detailed'] in WATER_DEPENDENT_ISIC and not location_has_water:
                continue
            candidate_rows.append(candidate_row)
            taken += 1
            if taken >= per_section:
                break
        if taken == 0 and len(group) > 0:
            # Every option in this section needed water and this location
            # doesn't have it — fall back to the section's top pick rather
            # than dropping the whole sector from consideration.
            candidate_rows.append(group.iloc[0])
    reps = pd.DataFrame(candidate_rows).reset_index(drop=True)

    candidates = []
    for _, act in reps.iterrows():
        isic_section = act['ISIC_Section']

        # Age/gender filter
        rule = get_age_gender_rule(isic_section)
        if age is not None and rule['min_age'] and age < rule['min_age']:
            continue
        if age is not None and rule['max_age'] and age > rule['max_age']:
            continue
        if gender is not None and rule['gender_restriction'] is not None \
                and gender.lower() != rule['gender_restriction'].lower():
            continue

        cap = capital_tzs if capital_tzs is not None else act['Typical_Capital_TZS']
        X_row, sat_count = _build_feature_row(district, ward, isic_section, cap, workers)
        monthly_profit, success_category = _predict_for_row(X_row, isic_section)

        # Score = predicted profit, penalised by how saturated the area already is
        saturation_penalty = 1.0 / (1.0 + sat_count)  # more existing businesses -> lower score
        score = monthly_profit * saturation_penalty
        annual_profit = monthly_profit * 12
        roi = (annual_profit / cap) if cap > 0 else 0

        cand_warning = check_capital_minimum(act['ISIC_Detailed'], capital_tzs, act['MainActivityDescription']) if capital_tzs is not None else None

        candidates.append({
            'isic_detailed': act['ISIC_Detailed'],
            'activity': act['MainActivityDescription'],
            'sector': SECTOR_NAMES.get(isic_section, isic_section),
            'isic_section': isic_section,
            'capital_tzs': cap,
            'monthly_profit': monthly_profit,
            'roi': roi,
            'existing_similar_businesses_in_area': int(sat_count),
            'score': score,
            'warning': cand_warning,
            'model_version': 'LONeT v2.5',
        })

    cand_df = pd.DataFrame(candidates)

    # ── Prior-experience boost ──────────────────────────────────────
    # If this person has run businesses before, activities in the SAME
    # sector as their prior experience get a scoring boost (+25%) and
    # are flagged 'matches_your_experience' so the frontend can show
    # them as "Based on your experience" separately from the general
    # ranking. This does not change WHICH activities are eligible —
    # only how they're ranked/labeled.
    if prior_experience_isic and len(cand_df) > 0:
        exp_rows = activity_catalog[activity_catalog['ISIC_Detailed'].isin(prior_experience_isic)]
        experience_sections = set(exp_rows['ISIC_Section'].unique())
        cand_df['matches_your_experience'] = cand_df['isic_section'].isin(experience_sections)
        cand_df.loc[cand_df['matches_your_experience'], 'score'] *= 1.25
    elif len(cand_df) > 0:
        cand_df['matches_your_experience'] = False

    # ── Skills / hobbies boost ──────────────────────────────────────
    # Softer than the experience boost (+15% vs +25%) since this is a
    # curated tag match, not direct lived experience in the activity.
    if len(cand_df) > 0:
        if skills_set:
            cand_df['matches_your_skills'] = cand_df['isic_detailed'].map(
                lambda i: bool(ACTIVITY_SKILL_MAP.get(i, set()) & skills_set))
            cand_df.loc[cand_df['matches_your_skills'], 'score'] *= 1.15
        else:
            cand_df['matches_your_skills'] = False
        if hobbies_set:
            cand_df['matches_your_hobbies'] = cand_df['isic_detailed'].map(
                lambda i: bool(ACTIVITY_HOBBY_MAP.get(i, set()) & hobbies_set))
            cand_df.loc[cand_df['matches_your_hobbies'], 'score'] *= 1.15
        else:
            cand_df['matches_your_hobbies'] = False

    # ── Recommendation-frequency penalty ─────────────────────────────
    # Activities recommended a lot recently (system-wide — the Node
    # backend tracks this) get scaled down proportionally, a soft
    # penalty not a hard exclusion.
    if frequency_penalty_isic and len(cand_df) > 0:
        max_freq = max(frequency_penalty_isic.values()) if frequency_penalty_isic else 0
        if max_freq > 0:
            def _freq_scale(isic):
                count = frequency_penalty_isic.get(isic, 0)
                return 1.0 - 0.4 * (count / max_freq)
            cand_df['score'] *= cand_df['isic_detailed'].map(_freq_scale)

    if len(cand_df) == 0:
        return {'location': {'district': district, 'ward': ward, 'village': village},
                'recommendations': []}

    # ----------------------------------------------------------------
    #  "High/Medium/Low" here is RELATIVE to the other options
    # being shown to THIS person (not the whole dataset). This matters
    # because someone with a lot of capital will see lower ROI% across
    # the board than someone with little capital - without this, almost
    # everything could end up labeled "Low" just because ROI% naturally
    # falls as capital rises. Ranking relative to their own options is
    # more useful: "compared to what else you could do here, this is
    # relatively High/Medium/Low".
    # ----------------------------------------------------------------
    try:
        cand_df['success_category'] = pd.qcut(cand_df['roi'], q=3,
                                                labels=['Low', 'Medium', 'High'],
                                                duplicates='drop')
    except ValueError:
        cand_df['success_category'] = 'Medium'

    cand_df = cand_df.sort_values('score', ascending=False)

    # --- Proportional High/Medium/Low allocation ---
    # The app's main job is showing what's MOST likely to succeed, so
    # High gets the most slots (~50%), Medium fewer (~30%), Low the
    # fewest (~20%) — rather than an even three-way split. Within each
    # tier, the highest-scoring candidates are picked first (no random
    # sampling), so results are deterministic and genuinely the best
    # available options in that tier.
    #
    # Allocation is computed so the three counts always sum to exactly
    # top_n (using floor + distributing the rounding remainder to High
    # first), rather than rounding each share independently — which can
    # overshoot top_n (e.g. top_n=3 -> 2+1+1=4 if each share is rounded
    # up separately).
    RISK_SHARES = {
        'very_low':  {'High': 0.85, 'Medium': 0.15, 'Low': 0.00},
        'low':       {'High': 0.65, 'Medium': 0.25, 'Low': 0.10},
        'average':   {'High': 0.50, 'Medium': 0.30, 'Low': 0.20},
        'high':      {'High': 0.35, 'Medium': 0.35, 'Low': 0.30},
        'very_high': {'High': 0.25, 'Medium': 0.35, 'Low': 0.40},
    }
    shares = RISK_SHARES.get(risk_tolerance, RISK_SHARES['average'])
    raw_shares = {k: top_n * v for k, v in shares.items()}
    target_counts = {k: int(v) for k, v in raw_shares.items()}
    remainder = top_n - sum(target_counts.values())
    for k in sorted(raw_shares, key=lambda k: raw_shares[k] - target_counts[k], reverse=True):
        if remainder <= 0:
            break
        target_counts[k] += 1
        remainder -= 1
    # Every tier should get at least 1 slot if top_n allows it without
    # exceeding the total (only applies once top_n >= 3; for top_n 1-2
    # the floor/remainder math above already determined the best split).
    if top_n >= 3:
        for k in ['High', 'Medium', 'Low']:
            if target_counts[k] == 0:
                # steal one slot from whichever tier currently has the most
                donor = max(target_counts, key=lambda x: target_counts[x])
                if target_counts[donor] > 1:
                    target_counts[donor] -= 1
                    target_counts[k] = 1
                # if no donor has more than 1 to spare, leave this tier at 0
                # rather than letting the total exceed top_n

    # DIVERSITY CAP: the underlying model predicts profit mainly from
    # ISIC_Section-level features, so several specific activities within
    # the same section often come out with identical/near-identical
    # scores (e.g. 7 different agriculture sub-activities all scoring
    # the same). Without a cap, one section can fill an entire tier with
    # near-duplicates. Capping how many picks come from the same section
    # within a tier keeps the list genuinely varied.
    # NOT applied when the caller already restricted candidates to a
    # single sector on purpose (isic_section filter) — capping "how many
    # per section" would be self-defeating when there's only one section
    # in play; it would silently return far fewer than top_n.
    max_per_section_per_tier = top_n if sector_filtered else max(2, top_n // 6)

    def pick_with_section_cap(subset_df, n_take):
        if n_take <= 0:
            return []
        picked, section_counts = [], {}
        for idx, row in subset_df.iterrows():
            sec = row['isic_section']
            if section_counts.get(sec, 0) >= max_per_section_per_tier:
                continue
            picked.append(idx)
            section_counts[sec] = section_counts.get(sec, 0) + 1
            if len(picked) >= n_take:
                break
        return picked

    chosen_idx = []
    for cat_label in ['High', 'Medium', 'Low']:
        subset = cand_df[cand_df['success_category'] == cat_label]
        n_take = min(target_counts[cat_label], len(subset))
        chosen_idx.extend(pick_with_section_cap(subset, n_take))

    # If tiers ran short (e.g. very few Low candidates available, or the
    # diversity cap left room unfilled), fill remaining slots with the
    # next best-scoring candidates not already chosen, so we still
    # return up to top_n when possible.
    remaining_needed = top_n - len(chosen_idx)
    if remaining_needed > 0:
        leftover = cand_df.drop(index=chosen_idx, errors='ignore')
        fill_idx = leftover.index[:remaining_needed].tolist()
        chosen_idx.extend(fill_idx)

    chosen = cand_df.loc[chosen_idx]

    # Final display order: High first, then Medium, then Low. Within
    # each tier, best-scoring first.
    category_order = pd.CategoricalDtype(categories=['High', 'Medium', 'Low'], ordered=True)
    chosen = chosen.copy()
    chosen['success_category'] = chosen['success_category'].astype(category_order)
    chosen = chosen.sort_values(['success_category', 'score'], ascending=[True, False])

    results = []
    for _, c in chosen.iterrows():
        report = financial_report(c['capital_tzs'], c['monthly_profit'])
        results.append({
            'isic_detailed': int(c['isic_detailed']),
            'activity': c['activity'],
            'sector': c['sector'],
            'success_chance': str(c['success_category']),
            'existing_similar_businesses_in_area': c['existing_similar_businesses_in_area'],
            'matches_your_experience': bool(c.get('matches_your_experience', False)),
            'matches_your_skills': bool(c.get('matches_your_skills', False)),
            'matches_your_hobbies': bool(c.get('matches_your_hobbies', False)),
            'warning': c.get('warning'),
            'model_version': 'LONeT v2.5',
            **report,
        })

    return {
        'location': {'district': district, 'ward': ward, 'village': village},
        'recommendations': results,
    }


# ------------------------------------------------------------------
# DEMO
# ------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("DEMO - Path A (has an idea)")
    print("=" * 60)
    sample_activity = activity_catalog.sort_values('Count', ascending=False).iloc[0]
    print(f"Using activity: {sample_activity['MainActivityDescription']} "
          f"(ISIC {sample_activity['ISIC_Detailed']})")
    result_a = predict_path_a(
        isic_detailed=sample_activity['ISIC_Detailed'],
        district='Ilala', ward='Bonyokwa',
        capital_tzs=5_000_000, age=28, gender='female'
    )
    for k, v in result_a.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("DEMO - Path B (no idea yet)")
    print("=" * 60)
    result_b = predict_path_b(district='Ilala', ward='Bonyokwa',
                               capital_tzs=5_000_000, age=28, gender='female', top_n=5)
    print(f"Location: {result_b['location']}")
    for i, r in enumerate(result_b['recommendations'], 1):
        print(f"\n  #{i}: {r['activity']} ({r['sector']})")
        print(f"      Success chance: {r['success_chance']}")
        print(f"      Capital: {r['startup_capital_tzs']:,.0f} TZS")
        print(f"      Expected monthly profit: {r['expected_monthly_profit_tzs']:,.0f} TZS")
        print(f"      ROI/year: {r['roi_percent_per_year']}%  |  Break-even: {r['breakeven_months']} months")
        print(f"      Existing similar businesses nearby: {r['existing_similar_businesses_in_area']}")
