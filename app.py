import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import swisseph as swe
import json, re, threading
import requests

from flask import Flask, render_template, request, jsonify, abort

app = Flask(__name__)

BIRTH_DT = os.environ["BIRTH_DT"]
BIRTH_TZ = os.environ["BIRTH_TZ"]
BIRTH_LAT = float(os.environ["BIRTH_LAT"])
BIRTH_LON = float(os.environ["BIRTH_LON"])  # east positive, west negative
HOME_TZ = os.environ.get("HOME_TZ", "America/New_York")
HOME_LAT = float(os.environ.get("HOME_LAT", "42.25"))
HOME_LON = float(os.environ.get("HOME_LON", "-71.0"))
LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434/v1/chat/completions")
LLM_MODEL = os.environ["LLM_MODEL"]
LLM_KEY = os.environ.get("LLM_API_KEY", "")
HOST = os.environ.get("HOST", "127.0.0.1")

CACHE_PATH = os.path.join(os.path.dirname(__file__), "interpretations.json")
EPHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ephe")

FLAGS = swe.FLG_MOSEPH | swe.FLG_SPEED
_cache_lock = threading.Lock()
_tls = threading.local()

def ensure_ephe():
    """Swiss Ephemeris keeps its path per thread, so set it in each one."""
    if not getattr(_tls, "ready", False):
        swe.set_ephe_path(EPHE_PATH)
        _tls.ready = True

BODIES = {
    "Sun": swe.SUN, "Moon": swe.MOON, "Mercury": swe.MERCURY,
    "Venus": swe.VENUS, "Mars": swe.MARS, "Jupiter": swe.JUPITER,
    "Saturn": swe.SATURN, "Uranus": swe.URANUS, "Neptune": swe.NEPTUNE,
    "Pluto": swe.PLUTO, "Node": swe.TRUE_NODE, "Chiron": swe.CHIRON,
}

ASPECTS = {"conjunction": 0, "sextile": 60, "square": 90,
           "trine": 120, "opposition": 180}

SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra",
         "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]

HOUSE_THEMES = {
    1: "self, identity, how you come across",
    2: "money, possessions, self-worth",
    3: "communication, learning, siblings, daily surroundings",
    4: "home, family, roots",
    5: "creativity, romance, play",
    6: "work routines, daily habits, wellbeing",
    7: "partnerships, close one-on-one relationships",
    8: "intimacy, shared resources, deep change",
    9: "beliefs, travel, higher learning",
    10: "career, public reputation, long-term goals",
    11: "friends, community, hopes for the future",
    12: "solitude, the subconscious, endings and rest",
}


SYSTEM_PROMPT = (
    "You explain astrological transits to someone who knows nothing about astrology. "
    "Write exactly 2 short sentences, 40 words maximum. "
    "Plain language, no astrological jargon. "
    "Do not restate or define the houses, planets, or the transit itself, and do not open with "
    "'Right now' or 'This suggests'. Go straight to what it might feel like day to day. "
    "Describe tendencies only. No predictions of events, no medical, legal or financial advice.\n\n"
    "Example output:\n"
    "Your emotions are tuned in to your closest relationships, and you may pick up on "
    "feelings others haven't voiced. A good moment for a quiet, honest conversation.\n\n"
    "House themes: " + "; ".join(f"{k}: {v}" for k, v in HOUSE_THEMES.items()) + "."
)

try:
    with open(CACHE_PATH) as f:
        INTERP_CACHE = json.load(f)
except FileNotFoundError:
    INTERP_CACHE = {}


def to_jd(dt_utc):
    ensure_ephe()
    return swe.julday(dt_utc.year, dt_utc.month, dt_utc.day,
                      dt_utc.hour + dt_utc.minute / 60 + dt_utc.second / 3600)

def positions(jd):
    ensure_ephe()
    out = {}
    for name, body in BODIES.items():
        res = swe.calc_ut(jd, body, FLAGS)
        xx = res[0] if isinstance(res[0], (tuple, list)) else res
        out[name] = {"lon": xx[0], "speed": xx[3]}
    return out


def angles(jd, lat, lon):
    ensure_ephe()
    _, ascmc = swe.houses(jd, lat, lon, b"P")
    return {"Asc": {"lon": ascmc[0], "speed": 0.0},
            "MC": {"lon": ascmc[1], "speed": 0.0}}


def fmt(lon):
    deg = lon % 30
    return f"{int(deg)}° {SIGNS[int(lon // 30)]} {int((deg % 1) * 60):02d}'"


def find_aspects(transit, natal, max_orb):
    hits = []
    for tname, t in transit.items():
        for nname, n in natal.items():
            d = (t["lon"] - n["lon"]) % 360
            for aname, angle in ASPECTS.items():
                for target in {angle, (360 - angle) % 360}:
                    s = (d - target + 180) % 360 - 180   # signed distance from exact
                    if abs(s) <= max_orb:
                        hits.append({
                            "transit": tname, "aspect": aname, "natal": nname,
                            "orb": abs(s),
                            "applying": s * t["speed"] < 0,
                        })
    return sorted(hits, key=lambda h: h["orb"])


def house_cusps(jd, lat, lon):
    ensure_ephe()
    cusps, _ = swe.houses(jd, lat, lon, b"P")
    return list(cusps[-12:])  # tolerates 12- or 13-element returns


def house_of(lon, cusps):
    for i in range(12):
        start, end = cusps[i], cusps[(i + 1) % 12]
        if (lon - start) % 360 < (end - start) % 360:
            return i + 1

def interpret(transit, aspect, natal_pt, transit_house):
    PROMPT_VERSION = "v2"
    key = f"{PROMPT_VERSION}|{transit}|{aspect}|{natal_pt}|h{transit_house}"
    with _cache_lock:
        if key in INTERP_CACHE:
            return INTERP_CACHE[key]

    natal_house = NATAL_HOUSES.get(natal_pt)
    natal_desc = fmt(NATAL[natal_pt]["lon"])
    if natal_house:
        natal_desc += f", natal house {natal_house}: {HOUSE_THEMES[natal_house]}"

    user = (
        f"My natal chart: {NATAL_SUMMARY}.\n\n"
        f"Current transit: {transit} is moving through my natal house {transit_house} "
        f"({HOUSE_THEMES[transit_house]}). It is making a {aspect} to my natal "
        f"{natal_pt} ({natal_desc}).\n"
        "What does this mean for me?"
    )
    headers = {"Authorization": f"Bearer {LLM_KEY}"} if LLM_KEY else {}
    r = requests.post(LLM_URL, headers=headers, timeout=180, json={
        "model": LLM_MODEL,
        "temperature": 0.5,
        "max_tokens": 1500,
        "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
    })
    r.raise_for_status()
    choice = r.json()["choices"][0]
    text = choice["message"]["content"] or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<think>.*", "", text, flags=re.S).strip()

    if choice.get("finish_reason") == "length" or not text:
        raise requests.RequestException(f"LLM output cut off or empty (finish_reason={choice.get('finish_reason')})")

    with _cache_lock:
        INTERP_CACHE[key] = text
        with open(CACHE_PATH, "w") as f:
            json.dump(INTERP_CACHE, f, indent=2)
    return text

# Natal chart is computed once at startup
_birth_local = datetime.fromisoformat(BIRTH_DT).replace(tzinfo=ZoneInfo(BIRTH_TZ))
_birth_jd = to_jd(_birth_local.astimezone(timezone.utc))
NATAL = {**positions(_birth_jd), **angles(_birth_jd, BIRTH_LAT, BIRTH_LON)}

NATAL_CUSPS = house_cusps(_birth_jd, BIRTH_LAT, BIRTH_LON)
NATAL_HOUSES = {n: house_of(p["lon"], NATAL_CUSPS)
                for n, p in NATAL.items() if n not in ("Asc", "MC")}
NATAL_SUMMARY = "; ".join(
    f"{n} {fmt(p['lon'])}" + (f" (house {NATAL_HOUSES[n]})" if n in NATAL_HOUSES else "")
    for n, p in NATAL.items()
)


@app.route("/interpret")
def interpret_route():
    t, a, n = (request.args.get(k) for k in ("transit", "aspect", "natal"))
    h = request.args.get("house", type=int)
    if t not in BODIES or a not in ASPECTS or n not in NATAL or h not in range(1, 13):
        abort(400)
    try:
        return jsonify(text=interpret(t, a, n, h))
    except requests.RequestException as e:
        app.logger.exception("LLM call failed")
        detail = f"{type(e).__name__}: {e}"
        resp = getattr(e, "response", None)
        if resp is not None:
            detail += f" | {resp.status_code} {resp.text[:300]}"
        return jsonify(text=f"(Couldn't reach the LLM: {detail})"), 502


@app.route("/")
def index():
    at = request.args.get("at")  # e.g. ?at=2026-12-25T09:00 (home timezone)
    if at:
        dt = datetime.fromisoformat(at).replace(tzinfo=ZoneInfo(HOME_TZ))
        dt = dt.astimezone(timezone.utc)
    else:
        dt = datetime.now(timezone.utc)
    orb = float(request.args.get("orb", 2))

    jd = to_jd(dt)
    sky = positions(jd)
    sky_angles = angles(jd, HOME_LAT, HOME_LON)
    aspects = find_aspects(sky, NATAL, orb)

    for a in aspects:
        a["transit_house"] = house_of(sky[a["transit"]]["lon"], NATAL_CUSPS)
        a["natal_house"] = NATAL_HOUSES.get(a["natal"])

    return render_template(
        "index.html",
        when=dt.astimezone(ZoneInfo(HOME_TZ)).strftime("%a %b %d, %Y %I:%M %p"),
        sky=[(n, fmt(p["lon"]), p["speed"] < 0 and n != "Node",
              None if n in ("Asc", "MC") else house_of(p["lon"], NATAL_CUSPS))
             for n, p in {**sky, **sky_angles}.items()],
        aspects=aspects, orb=orb,
    )

if __name__ == "__main__":
    app.run(host=HOST, port=5000)
