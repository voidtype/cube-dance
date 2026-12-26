"""The post that isn't there. The front right upright has been unplugged, dead black from top to bottom, and the whole
frame still feels it. Every choir stab sends cold white pain down the rails from the far corner, and it stops dead at the
empty line while the front left post flinches. A bruise-blue twitch shows where the post was. Then it turns round: the
missing post slams on in blinding gold, everything else goes out, and it clenches a fist it hasn't got, four gold
fingers gripping along the rails on every kick. Last comes the mirror cure: the living left post moves in cold white and the
missing one copies it in gold, half a beat late."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Justice - † - 06 - Phantom Pt II", "artist": "", "bpm": 116.99, "seconds": 200}
SWATCHES = {"pain": "#e4f2ff", "steel": "#3f76b8", "bruise": "#2c22d8", "gold": "#ffb01e", "blind": "#fff2c4"}
ACTS = (0, 1, 2, 0, 1, 2, 1, 0)  # numb, fist, mirror... 32 beats each


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    way = 2 - np.clip(x, -1, 1) - np.clip(z, -1, 1)  # along the rails to the missing post: 0 there, 4 at the far post
    gone = (x > 0.74) & (z > 0.74)
    twin = (x < -0.74) & (z > 0.74)
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "at": at, "way": way.astype(np.float32), "gone": gone,
            "twin": twin, "rail": ~at.post & ~at.corner, "front": z > 0.74, "tall": np.abs(y).astype(np.float32),
            "teeth": ((y * 7 + 0.5 * at.grain) % 1.0).astype(np.float32),
            "pains": [], "flinch": 0.0, "grip": 0.0, "slam": 0.0, "twitch": 0.0, "spot": 0.0, "saw": 0.0,
            "act": 0, "count": 0, "went": 0.0, "place": 0.0, "copy": 0.0, "later": [], "stump": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, way, gone = s.ear, st["way"], st["gone"]
    beats = min(f.dt / s.span, 0.3)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["pains"], st["later"] = [], []
        st["act"] = st["count"] = 0
    st["went"] += beats

    # --- which of the three it is: numb, fist or mirror ---
    was = ACTS[st["act"] % 8]
    if ear.beat:
        st["count"] += 1
    if s.drop or st["count"] >= 32 and ear.beat:
        st["act"], st["count"] = st["act"] + 1, 0
        if s.drop:
            while ACTS[st["act"] % 8] != 1:
                st["act"] += 1
        if ACTS[st["act"] % 8] == 1 and was != 1:
            st["slam"], st["went"] = 1.0, 0.0
    act = ACTS[st["act"] % 8]
    if s.drive < 0.3 and s.calm > 6:
        act = 0  # nothing to hit it with: only the ache
    soon = ACTS[(st["act"] + 1) % 8] == 1 and act != 1
    hold = float(np.clip((32 - st["count"]) / 6, 0.15, 1)) if soon and s.drive > 0.3 else 1.0

    # --- what's heard ---
    if h.note and (not st["pains"] or st["pains"][-1] < 3.3):
        st["pains"] = st["pains"][-2:] + [4.1]
        st["place"] = 1.6 * h.pitch - 0.8
        st["later"] = st["later"][-3:] + [[0.5, st["place"]]]
    if ear.kick:
        st["flinch"] = st["grip"] = 1.0
    if ear.snap:
        st["stump"] = 1.0
        if f.cube.rng.random() < 0.6:
            st["twitch"], st["spot"] = 1.0, f.cube.rng.uniform(-0.8, 0.8)
    for name, long in (("flinch", 0.7), ("grip", 0.9), ("slam", 3.0), ("twitch", 0.35), ("stump", 0.5)):
        st[name] *= np.exp(-beats / long)
    st["saw"] += beats * (0.5 + 1.8 * ear.rumble)
    for one in st["later"]:
        one[0] -= beats
        if one[0] <= 0:
            st["copy"] = one[1]
    st["later"] = [one for one in st["later"] if one[0] > 0]
    grind = (st["teeth"] + st["saw"]) % 1.0 < 0.35 + 0.5 * ear.rumble
    white = np.zeros(g.n, np.float32)

    if act == 0:
        # the bass saws along the rails towards the gap and gets nowhere
        cut = (way * 3 + st["saw"]) % 1.0 < 0.30 + 0.25 * ear.rumble
        rgb += c["steel"] * (cut * (way < 2.3) * (0.30 + 0.50 * ear.rumble) * alive * hold)[:, None]
        # the living post beside it flinches open from the middle
        wide = 0.25 + 0.75 * st["flinch"]
        rgb += c["steel"] * (st["twin"] * (st["tall"] < wide) * (0.35 + 0.65 * st["flinch"]) * alive * hold)[:, None]
        # raw ends, either side of nothing
        white += (way > 0.26) * (way < 0.62) * st["rail"] * (0.15 + 0.75 * st["stump"])
    elif act == 2:
        for here, place, tone, hot in ((st["twin"], st["place"], c["steel"], c["pain"]), (gone, st["copy"], c["gold"], c["blind"])):
            off = np.abs(g.y - place)
            hand = off < 0.30 + 0.25 * h.level
            rgb += hot * (here * hand * (0.55 + 0.45 * h.level) * alive)[:, None]
            rgb += tone * (here * ~hand * grind * (0.35 + 0.4 * ear.rumble) * alive)[:, None]
        reach = 0.32 + 0.6 * st["grip"]  # both hands reach in for the glass on the kick
        side = np.abs(g.x)
        arm = st["rail"] & st["front"] & (side > 1 - reach)
        rgb += np.where((g.x > 0)[:, None], c["gold"], c["steel"]) * (arm * (0.4 + 0.5 * st["grip"]) * alive * hold)[:, None]
        rgb += c["bruise"] * ((np.abs(g.z) < 0.8) * ((g.z * 3 - st["saw"]) % 1.0 < 0.45) * (0.35 + 0.4 * ear.rumble) * alive * hold)[:, None]
        white += (side < 0.05 + 0.10 * st["stump"]) * st["rail"] * (0.5 + 0.5 * st["stump"])

    if act != 1:
        # the pain itself. It passes everything on the way and stops at the empty line
        keep = []
        for k in st["pains"]:
            k -= beats * 3.0
            if k > -0.4:
                keep.append(k)
                tail = np.clip(1 - (way - k) / 0.75, 0, 1) * (way > k)
                white += tail * (1.0 if act == 0 else 0.35)
        st["pains"] = keep
        rgb += c["pain"] * (np.minimum(white, 1) * ~gone * alive * hold)[:, None]
    if act == 0:
        rgb *= ~gone[:, None]
        near = np.abs(g.y - st["spot"]) < 0.16
        rgb += c["bruise"] * (gone * near * st["twitch"] * 0.55 * alive * hold)[:, None]

    if act == 1:
        # one upright, on its own in the dark
        post = gone * (0.60 + 0.40 * grind)
        rgb += c["gold"] * (post * (0.75 + 0.25 * ear.rumble) * alive)[:, None]
        rgb += c["blind"] * (gone * (0.65 * st["slam"] + 0.35 * st["flinch"]) * alive)[:, None]
        # the hand it hasn't got: fingers along the rails, knuckles on the choir, four beats after it lands
        if st["went"] > 4:
            open_ = 0.45 + 1.55 * st["grip"] * min(1.0, s.drive + 0.3)
            finger = ~gone & (way < open_) & (way < 2.3) & (st["rail"] | (way < 0.6) | (way > 1.7))
            bone = np.abs((way * 2.5) % 1.0 - 0.5) < 0.30
            rgb += c["gold"] * (finger * np.where(bone, 0.85, 0.18) * alive)[:, None]
            tip = ~gone & (np.abs(way - open_) < 0.10)
            rgb += c["blind"] * (tip * (0.4 + 0.6 * st["grip"]) * alive)[:, None]
            # the choir, a cold cuff that slides up and down the front left post
            cuff = st["twin"] & (np.abs(g.y - st["place"]) < 0.10 + 0.30 * h.level)
            rgb += c["pain"] * (cuff * h.level * alive)[:, None]
    rgb *= s.light if act != 1 else 1.0
