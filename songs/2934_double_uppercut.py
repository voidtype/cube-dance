"""Alliance, a two-player fighting cabinet. A lime kick fighter and a
magenta boxer store their last eight half-beats on opposite sides. The
riff calls out a special move in chunky pixels above their heads. The
long breaks unlock co-op: trade moves, punch both ways, then a double
uppercut carries both players up the walls. Round two flips the arena."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Alliance", "artist":"A.M.C/Turno", "bpm":174.0, "seconds":318}
SWATCHES = {"kick":"#80ff00", "fist":"#f200b4", "hit":"#ffefcf"}
KNOBS = {"reach":Knob(1,.45,1.4), "jump":Knob(1,.4,1.35)}
PADS = {"combo":Pad("fire","hit"), "swap":Pad("toggle","fist")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(cube.posts)
    rim = np.flatnonzero(cube.rails)
    u = np.where(abs(z)>abs(x),x,z)[rim]
    # Eight chunks per post and twelve across. Keep the black pixel gutters.
    row = (y[p]+.82)*4.88
    col = (u+.84)*7.14
    return dict(score=Score(),hero=Hero("lead",315,620),x=x,y=y,z=z, p=p,
                rim=rim,u=u,col=np.clip(col.astype(int),0,11), bar=col%1>.14,
                row=np.clip(row.astype(int),0,7),cell=row%1>.21,
                corners=np.flatnonzero(cube.corners), chain=np.zeros((2,8),'f'),
                age=999., t=0., round=0, start=0, last=None, due=0., last_slot=-1,
                blow=np.full(2,9.), note=9., pitch=.4, move=0, bass=0., special=0.)


def draw(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.009)
    if j.size:
        rgb[i[j]] += amount[j,None]*tone


def main_break(phrase,span):
    return phrase and phrase.kind=="bridge" and phrase.end-phrase.time>52*span


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,620), age=999., t=0., round=0, start=0, last=None,
                 due=0., last_slot=-1, note=9., move=0, bass=0., special=0.)
        v["chain"].fill(0)
        v["blow"].fill(9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["age"] += dt
    v["due"] -= dt
    v["note"] += dt
    # Both major entries are long bridges, with no marked chorus. Arm the
    # special at the change, then wait for the break itself to hit.
    song = f.track
    togo = s.togo
    if song and song.phrase:
        span = 60/(song.bpm or 174)
        if main_break(song.next_phrase,span) and song.next_phrase_in is not None:
            togo = min(togo,song.next_phrase_in/s.span)
        if v["last"]!=song.phrase.time:
            if main_break(song.phrase,span):
                v["due"] = 2.
            v["last"] = song.phrase.time
    cue = v["due"]>0 and (e.kick or e.snap or (e.beat and e.rumble>.18))
    if s.drop or cue or (e.drop and v["age"]>48 and not song) or f.pad["combo"].pressed:
        v.update(age=0.,round=v["round"]+1,start=e.beats,due=0.)
        v["blow"].fill(0)
    age = v["age"]
    n = e.beats-v["start"]
    flip,mirror,act = n//8%2,n//16%2,n//32%4
    upside = (v["round"]%2==0 and v["round"]>0 and age<64) ^ (act==3)
    swap = f.pad["swap"].active ^ bool(mirror)
    big = np.clip((14-age)/4,0.,1.)
    team = age<64
    drive = max(s.drive,big)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    bass = v["bass"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["t"]%1
    slot = int(2*(e.beats+phase)) if getattr(f.audio,"beat_confidence",0.)>.4 else int(2*v["t"])
    meter = v["chain"]
    if slot!=v["last_slot"]:
        meter[:,1:] = meter[:,:-1].copy()
        meter[:,0] = 0.
        v["last_slot"] = slot
    v["blow"] += dt
    for player, strike in enumerate((e.kick,e.snap)):
        if strike:
            v["blow"][player] = 0.
            meter[player,0] = 1.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.18 and v["note"]>.31):
        v.update(move=v["move"]+1,pitch=h.pitch,note=0.)
    call = max(h.level,np.exp(-v["note"]/.46))
    v["special"] += (call-v["special"])*(1-np.exp(-dt/.25))
    t = v["t"]
    i = v["rim"]
    u,top,z = v["u"], (v["y"][i]>0)^upside, v["z"][i]
    front = z>.78
    p = v["p"]
    row,cell = v["row"],v["cell"]
    if upside:
        row = 7-row
    close = v["z"][p]>0
    corner = v["corners"]
    # Co-op replays the union of both punches. Each half-beat is stored
    # whether or not there was a hit, so the gaps travel with the pattern.
    for player,name in enumerate(("kick","fist")):
        right = bool(player)^swap
        sign = 1 if right else -1
        own = (v["x"][p]>0)==right
        signal = meter[player]
        if team:
            signal = np.maximum(signal,.68*meter[1-player,::-1])
        arm = signal[row]*cell*own
        draw(rgb,p,c[name],arm*close*(.38+.43*drive))
        if act in (1,3) or team:
            draw(rgb,p,c[name],signal[7-row]*cell*own*(~close)*.38*drive)
        a = v["blow"][player]
        attack = max(0.,1.-a/1.18)
        # Step, spring and come down. Bass changes the depth of the crouch.
        air = min(1.,a/1.29)
        leap = 4*air*(1-air)
        if team:
            leap = max(leap,1.-(2*(age%2)/2-1)**2)
        height = int(np.clip(round((.4+5.8*leap*f.knob["jump"]+bass)*(.44+.56*drive)),0,7))
        body = (abs(row-height)<=1)*own*close
        draw(rgb,p,c[name],body*(.55+.36*drive)*(.33+.67*cell))
        draw(rgb,p,c["hit"],(row==height)*own*close*cell*(.37+.51*attack))
        # Chunky gloves extend across the sill and rebound. The boxer
        # takes the roof and the kicker the floor until they join forces.
        reach = f.knob["reach"]*(.17+.33*bass+1.16*min(1.,a*2.5)*attack)
        d = sign*u-(.83-reach)
        lane = (top==bool(player)) | team
        fist = (abs(d)<.18+.11*attack)*lane*front
        draw(rgb,i,c[name],fist*(.5+.5*drive))
        draw(rgb,i,c[name],(d>.21)*(d<.48+.34*attack)*lane*front*v["bar"]*drive)
        draw(rgb,i,c["hit"],(abs(d)<.063)*fist*attack)
        # Hats pick out the notches on the depth rails behind the hand.
        notch = (v["x"][i]*sign>.82) & (~front) & (z>-.33) & lane
        draw(rgb,i,c[name],notch*(np.cos(23*u+flip*3)>.23)*min(1.,2.9*e.air)*drive)
        j = corner
        home = (v["x"][j]*sign>0)&(v["z"][j]>0)
        high = (v["y"][j]>0)^upside
        cross = f.cube.diagonals[j]
        draw(rgb,j,c[name],home*cross*(high==(height>3))*(.43+.53*drive))
        # A parry knocks the colour around the corner onto the side rail.
        # Keep a dark notch between the hit and the rim of the cabinet.
        counter = v["blow"][1-player]
        block = abs(z-.63+1.24*min(1.,counter))
        guard = (v["x"][i]*sign>.82) & (top!=bool(player))
        draw(rgb,i,c[name],guard*(block<.29)*max(0.,1-counter)*drive)
        rim = home*(~cross)*(high==bool(player))
        draw(rgb,j,c[name],rim*(.36+.44*attack)*drive)
        if big:
            # Uppercut catches the opposite corner and steals its colour.
            draw(rgb,j,c[name],home*(~cross)*(high!=(height>3))*big)
            rise = (age%2)*5-1
            draw(rgb,p,c[name],(abs(row-rise)<1.56)*(~own)*close*big*cell)
            draw(rgb,i,c[name],notch*v["bar"]*big*.8)
    # The sub punches twin holes in a pair of backlit footplates.
    gap = abs(abs(u)-(.19+.51*bass))
    draw(rgb,i,c["fist" if flip else "kick"],(gap<.15)*front*(~top)*(.36+.55*bass))
    pull = np.clip(togo/8,0,1)
    rgb *= (.18+.82*pull)*s.light*(1-.22*v["special"])
    # The lead calls one of six paired moves. A new hit flips the mark
    # to the other side, even on repeated notes at the same pitch.
    pos = int(np.clip(round(5*v["pitch"]),0,5))
    if v["move"]%2:
        pos = 11-pos
    tile = abs(v["col"]-pos)
    if team:
        tile = np.minimum(tile,abs(v["col"]-(11-pos)))
    head = (tile==0)*v["bar"]*front*top
    draw(rgb,i,c["hit"],head*(.52+.74*call)*s.hero_light)
    draw(rgb,i,c["kick" if pos<6 else "fist"],(tile==1)*v["bar"]*front*top*call*(.38+.62*pull))
    rgb *= min(1.,.17+3*f.energy)
