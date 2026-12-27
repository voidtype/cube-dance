"""The king is fidgeting in a gold box above a plum velvet gallery. Each high
note makes him rise a little out of his seat and sends a whisper through a row.
He stands bolt upright at the chorus. The entire house gets up behind him in
two beats. The breaks turn that ovation into bows, first down the aisles,
then across the stalls in pairs, finally from both ends towards the middle."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "messiah", "artist": "", "bpm": 177.45, "seconds": 136}
SWATCHES = {"velvet": "#9b164a", "robe": "#ff7506", "gold": "#ffca1a",
            "linen": "#ffebcc", "rose": "#ff5773"}
KNOBS = {"Bow depth": Knob(1., .1, 1.35), "Row delay": Knob(1., .25, 1.6)}
PADS = {"Stand": Pad("fire", "gold"), "Encore": Pad("toggle", "rose")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Viewed clockwise from the king's box. The gallery wraps all four walls.
    side = np.abs(x) > np.abs(z)
    along = np.where(side, np.where(x<0, 3-z, 7+z), np.where(z>0, 1-x, 5+x))
    i = np.flatnonzero(cube.rails & (z>-.71))
    chair = along[i]*3
    j = np.flatnonzero(cube.posts & ((z>0)|(np.abs(x)>1.15)))
    k = np.flatnonzero(cube.corners)
    aisle = np.where(z>0, np.where(x>0,0,1),np.where(x<0,2,3))
    return dict(score=Score(), hero=Hero("lead", 500, 1140),
                rail=i, row=(chair.astype(int)%24), slot=chair%1-.5,
                upper=(y[i]>0), raised=(np.abs(y[i])>1.15)==(y[i]>0),
                post=j, aisle=aisle[j], height=(y[j]+1)*.5, outer=z[j]>1.15,
                box=k, balcony=aisle[k], high=y[k]>0, lace=cube.diagonals[k],
                lip=(y[k] + np.where(y[k]>0,-1.15,1.15)).astype(np.float32),
                tick=0., kick=8., clap=8., word=8., stand=99., seat=0, turn=0,
                low=0., base=0, voices=np.zeros(4), wave=0., line=0)


def paint(rgb, i, colour, amt):
    j = np.flatnonzero(amt>.012)
    if len(j):
        rgb[i[j]] += colour * amt[j,None].astype(np.float32)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(tick=0., kick=8., clap=8., word=8., stand=99., seat=0, turn=0,
                 low=0., base=0, wave=0., line=0, hero=Hero("lead",500,1140))
        v["voices"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("tick","kick","clap","word","stand"):
        v[key] += b
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["clap"],v["turn"] = 0.,1-v["turn"]
    if s.drop or f.pad["Stand"].pressed:
        v.update(stand=0.,base=e.beats,kick=0.)
    v["voices"] *= np.exp(-b/.58)
    if h.note or (h.on and abs(h.pitch-v["wave"])>.16 and v["word"]>.28):
        v.update(word=0.,wave=h.pitch,seat=int(5.99*h.pitch),line=1-v["line"])
        v["voices"][v["line"]] = 1.
    n = e.beats-v["base"]
    act = (n//32 + int(f.pad["Encore"].active) + max(0,s.drops-1))%3
    reply = n//8%2
    age = v["stand"]
    ovation = min(1.,max(0.,(12-age)/3))
    go = max(ovation,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    bass = min(1.,v["low"])
    kick = max(0.,1-v["kick"]/.87)
    clap = max(0.,1-v["clap"]/.85)
    call = max(h.level*.77,np.exp(-v["word"]/.55))
    delay = f.knob["Row delay"]
    alive = min(1.,.23+3*f.energy)
    # The bass bends the audience at the waist. The kick brings them
    # straight back to their feet, the king's train following behind.
    order = np.arange(4)
    if act==1:
        order = order%2*2
    elif act==2:
        order = np.array([0,1,1,0])
    if reply and not ovation:
        order = 3-order
    up = np.clip((age-.47*delay*order)*5+.2,0,1)
    beat = v["tick"] if age>=16 else age
    bow = .5+.5*np.cos(np.pi*(beat-.69*order*delay)/(2 if act==0 else 1))
    reach = np.clip(.26+.49*bass+.36*kick-.49*bow*f.knob["Bow depth"],.12,1.)
    reach = reach*go + (1-go)*(.08+.24*v["voices"])
    if not s.drops and age>16:
        reach *= .66
    reach = np.maximum(reach,ovation*(1-(.11+.36*min(1.,max(0.,(age-2)/2)))*bow))*up
    royal = int((act==1 or (act==2 and reply)) and age>12 and s.drops>0)
    reach[royal] = max(reach[royal], .09+.46*call, ovation)
    i,a,y = v["post"],v["aisle"],v["height"]
    king = a==royal
    u = np.where(king,1-y,y)
    if act==2 and age>12 and s.drops:
        u = np.abs(2*y-1)
    elif act==1 and age>12 and s.drops:
        u = np.where(king,1-y,1-np.abs(2*y-1))
    gap = reach[a]-u
    coat = (gap>=0)*(.45+.38*bass+.16*ovation)*np.where(a<2,1.,.61)
    paint(rgb,i,c["velvet"],coat*(~king))
    paint(rgb,i,c["robe"],coat*king)
    paint(rgb,i,c["linen"],(~king)*coat*((gap<.13) | ((go>.45)&v["outer"])))
    paint(rgb,i,c["gold"],king*(gap>=0)*(.34+.4*call+.42*ovation))
    step = np.abs(u-1.3*v["kick"])
    paint(rgb,i,c["linen"],(step<.19)*kick*go*.92)
    # Six places in each row. The row physically moves from the low
    # chord to the high one. A clap runs along the gallery like applause.
    i,r = v["rail"],v["row"]
    section = r//6
    spot = r%6
    high = v["upper"]
    rising = age > delay*(.07*r+.31*(~high))
    if age>12:
        rising = ((reach[section]+.19*kick)>.27+.09*spot) ^ (high & bool(reply))
    shift = (v["raised"]==rising)
    seat = np.abs(v["slot"]-.09*np.sin(.85*beat-.8*r))
    group = (seat<.214+.072*bass)*shift
    paint(rgb,i,c["velvet"],group*(.51+.32*go))
    paint(rgb,i,c["rose"],group*(.21+.66*bass)*go*(~high))
    paint(rgb,i,c["linen"],group*rising*ovation*.88)
    clap_pos = np.where(v["turn"],spot,5-spot)
    sweep = np.abs(clap_pos-8*v["clap"])<1.12
    paint(rgb,i,c["linen"],sweep*high*clap**.55*(.3+.66*go))
    # Corner boxes. A staggered standing wave opens the balcony fronts.
    i,a,high = v["box"],v["balcony"],v["high"]
    fringe = v["lace"]
    facing = np.where(a<2,1.,.58)
    crease = v["lip"]+.15-.3*reach[a]
    box = (np.abs(crease)<.055)&(~fringe)&((a<2)|(ovation>.4))
    foot = (a<2)&(a%2==((n//2)%2))&(~high)
    paint(rgb,i,c["velvet"],box*facing*(.38+.58*go))
    paint(rgb,i,c["rose"],fringe*foot*kick*go*.84)
    paint(rgb,i,c["linen"],fringe*(a<2)*(a%2==v["turn"])*high*clap*go*.73)
    paint(rgb,i,c["linen"],fringe*up[a]*ovation*facing*.64*(a<3))
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))*(.8+.2*go)
    # The singer gets a single gilded seat across the front, and the
    # king leans over the rail towards it. The crown is last to go dark.
    gold = (a==royal)&high
    tip = v["lip"]>.09-.18*call
    paint(rgb,i,c["gold"],gold*(fringe | tip)*(.63+.4*call)*s.hero_light)
    paint(rgb,i,c["linen"],gold*(~fringe)*tip*call*.73*s.hero_light)
    i = v["rail"]
    note = (r<6)&(np.abs(spot-v["seat"])<=1)&(v["upper"] | (call>.6 and bool(v["line"])))
    paint(rgb,i,c["gold"],note*(seat<.39)*(.42+.64*call)*s.hero_light)
    paint(rgb,i,c["linen"],(r==v["seat"])*call*s.hero_light)
    rgb *= alive
