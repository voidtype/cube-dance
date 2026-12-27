"""One mouthful is never enough. Silver bubbles curl up in staggered
strings and fence in a school of mint herring. Every syllable turns a
bright fish broadside. Kicks release fresh air, bass gathers the school
and the clap sends it skittering across the surface. Three black mouths
burst through the shoal, climbing on pleated pink throats, clap shut at
the roof and sink trailing silver. They hunt abreast, then in canon,
then from opposite sides of a tightening net."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "I Just Can't Get Enough (H & F's 2Risque Vox)", "artist": "Herd & Fitz",
        "bpm": 127.02, "seconds": 478}
SWATCHES = {"fish": "#00ff9b", "deep": "#00897d", "pearl": "#d7fff1",
            "air": "#49cdde", "throat": "#f31857", "lip": "#ff89a3"}
KNOBS = {"shoal": Knob(1., .45, 1.5), "bubbles": Knob(1., .35, 1.65)}
PADS = {"gulp": Pad("fire","lip"), "frenzy": Pad("hold","fish")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    trim = np.flatnonzero(cube.corners)
    beams = np.flatnonzero(cube.rails)
    # Signed distance from centre front around both waterlines.
    u = np.where(abs(z)>abs(x),np.where(z>0,x,np.sign(x)*(4-abs(x))),np.sign(x)*(2-z))
    bank = np.where(z>0,x>0,2+(x<0)).astype(int)
    lane = (g.lane-.5).astype(np.float32)
    return dict(hero=Hero("voice",355,1180),score=Score(),
                post=post,trim=trim,beams=beams,u=u[beams],high=y[beams]>0,
                cross=lane[beams],gleam=abs(y[beams])>.92,sector=bank[post],
                y=(y[post]+.86)/1.72,rod=lane[post],rim=abs(x[post])>.91,
                side=x[trim]>0,roof=y[trim]>0,close=z[trim]>0,lace=cube.diagonals[trim],
                t=0.,start=0,since=999.,bite=99.,kick=9.,clap=9.,note=9.,pitch=.5,
                call=0,drive=0.,turn=0,fish=0.,target=0.,air=0.,pack=0.,in_hook=False,last=-1)


def dab(rgb,i,col,power):
    lit = np.flatnonzero(power>.009)
    if lit.size:
        rgb[i[lit]] += power[lit,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",355,1180),t=0.,start=0,since=999.,bite=99.,
                 kick=9.,clap=9.,note=9.,pitch=.5,call=0,drive=0.,turn=0,
                 fish=0.,target=0.,air=0.,pack=0.,in_hook=False,last=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["bite"] += dt
    # The drums return a full phrase before the first chorus. Wait
    # for the hook itself rather than biting on that early bass return.
    deck = f.track if f.track and f.track.phrase else None
    chorus = bool(deck and deck.phrase.kind=="chorus")
    v["since"] += dt
    if not chorus:
        v["in_hook"] = False
    hook = s.drop if not deck else (chorus and not v["in_hook"] and
            (s.drop or e.kick or e.beat or (f.audio.beat<.35 and f.energy>.13)))
    v["kick"] = 0. if e.kick or hook else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["note"] += dt
    if hook:
        v.update(start=e.beats,turn=s.drops,bite=0.,last=0,fish=0.,target=0.,since=0.,in_hook=True)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    mirror, split = n//8%2,n//16%2
    scene = (s.scene+v["turn"])%4
    big = np.clip((11-v["since"])/3,0,1)
    go = max(s.drive,big)
    frenzy = f.pad["frenzy"].held
    t,k,a = v["t"],v["kick"],v["clap"]
    v["drive"] += (max(e.rumble,f.audio.bass)-v["drive"])*(1-np.exp(-dt/.095))
    bass = min(1.,v["drive"])
    # Listen to each syllable and to pitch jumps across one sustained sound.
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["note"]>.3):
        v.update(note=0.,pitch=h.pitch,call=v["call"]+1)
        v["target"] = (1-2*mirror)*(.12+1.04*h.pitch)*(-1 if v["call"]%2 else 1)
    v["fish"] += (v["target"]-v["fish"])*(1-np.exp(-dt/.15))
    voice = max(h.level*.75,np.exp(-v["note"]/.44))
    taut = max(e.lift,bass*.67,float(frenzy))
    v["pack"] += (taut-v["pack"])*(1-np.exp(-dt/.38))
    v["air"] += dt*(.33+.48*go+.38*bass+.27*e.thump)
    # Later in each chorus a single hunter breaks formation on a kick.
    hunt = bool(v["turn"] and (chorus if deck else s.storm>.55) and go>.42)
    period = (16,8,16,12)[scene]
    answer = n>0 and n%32==0 and e.beat
    if f.pad["gulp"].pressed or (hunt and v["bite"]>6 and
                               (answer or (e.kick and n-v["last"]>=period and n%32<26))):
        v.update(bite=0.,last=n)
    age = v["bite"]
    turn = (max(1,v["turn"])-1)%3
    order = ((0.,.32,.64),(.0,1.38,2.76),(.78,.78,0.))[turn]
    if mirror:
        order = (order[1],order[0],order[2])
    # The black gap between the lips widens on the climb and pinches
    # shut against the ceiling. Water drains more slowly than it rose.
    local = age-np.array(order)
    rise = np.clip(local/1.55,0,1)
    sink = np.clip((local-2.25)/2.5,0,1)
    top = .08+1.14*rise**.78-1.55*sink**1.45
    jaw = .045+(.49+.15*bass)*np.sin(np.pi*rise)**.68
    live = (local>=0)&(local<4.8)
    shut = np.clip(1-abs(local-1.85)/.68,0,1)
    # On the two front posts the bubbles are larger and the open
    # mouths erase them completely. The third rises behind the centre.
    i = v["post"]
    b,y,lane = v["sector"],v["y"],v["rod"]
    front = b<2
    idx = np.minimum(b,2)
    depth = np.where(front,1.,.42)
    drift = .19*lane*np.sin(t*1.45+y*4.5)
    stream = y*(3.25+1.18*(scene%2)) - v["air"] + .33*b + drift + .32*lane
    if split:
        stream += .37*np.sin(y*3.3+t*1.25+b)
    bead = abs(stream-np.rint(stream))
    wide = (.075+.053*go+.038*y)*f.knob["bubbles"]
    active = front|(((b-2)==mirror)&(go>.5))|(big>.01)
    bubbles = (bead<wide)*active*depth*(.55+.34*go)
    pearl = (bead<wide*.42)*v["rim"]*active*depth
    if k<1.12:
        swell = abs(y-.95*k-.07*lane)
        bubbles += (swell<.095+.065*bass)*depth*(.3+.66*go)
    if a<1.15:
        pearl += (abs(y-1+.93*a+.15*lane)<.078)*depth*go*(b%2==mirror)
    if age<8:
        d = top[idx]-y+.09*lane
        mouth = (d>-.062)&(d<jaw[idx])&live[idx]
        pleat = (d-jaw[idx])*(4.5-.85*bass)+lane*.33
        cut = abs(pleat-np.rint(pleat))
        throat = live[idx]&(d>jaw[idx])&(d<jaw[idx]+.72)&(cut<.32)
        lip = live[idx]&((abs(d)<.072)|(abs(d-jaw[idx])<.048))
        bubbles *= ~mouth & ~throat
        pearl *= ~mouth & ~throat
        dab(rgb,i,c["throat"],throat*depth*(.83+.33*big))
        dab(rgb,i,c["lip"],lip*depth)
        falling = (sink[idx]>0)&(y>top[idx])&live[idx]
        pearl += falling*(bead<.145)*depth
    dab(rgb,i,c["air"],bubbles)
    dab(rgb,i,c["pearl"],pearl*.76)
    # A net of herring. Dark notches separate the tails from their
    # flanks. One school bends round the sides, its answer splits in two.
    i,u,high = v["beams"],v["u"],v["high"]
    direction = 1-2*mirror
    wag = np.sin(t*(.68+.2*(scene==3)))
    centre = .53*wag+.44*v["fish"]
    if split:
        centre = np.where(high,centre,-centre)
    shoal = u-centre
    if scene==2 or frenzy:
        shoal = abs(u)-.53-.36*wag
    breadth = (.82+.56*go+.25*big-.49*v["pack"])*f.knob["shoal"]
    spread = abs(shoal+.15*v["cross"])<breadth
    phase = direction*shoal*(2.4+.78*v["pack"])+.37*v["cross"]-.56*v["air"]
    stripe = phase-np.floor(phase)
    shape = (stripe<.47)|((stripe>.62)&(stripe<.78)&v["gleam"])
    surface = high==bool((scene+mirror)%2) if v["pack"]<.64 else high
    school = spread*shape*np.where(surface,1.,.44)*(.56+.32*go+.26*big)
    # The clap flings the top school apart. The low net tightens
    # from both sides with each kick and stays taut on the bass.
    fleck = high*(abs(abs(u)-a*2.51)<.36)*(a<1.14)*go
    ring = (~high)*(abs(abs(u)-1.78+1.71*min(k,1.))<.20+.16*bass)*(k<1.12)*go
    if live[2]:
        # The middle whale opens a wide hole in the lower shoal.
        space = abs(u)
        width = .31+.93*max(0.,1-abs(local[2]-1.)/1.4)
        bite = (space<width)&(high==(local[2]>1.42))
        school[bite] = 0.
        ring[bite] = 0.
        dab(rgb,i,c["lip"],((abs(space-width)<.19)&(high==(local[2]>1.42)))*.97)
        dab(rgb,i,c["throat"],(space<.87)*high*shut[2])
    dab(rgb,i,c["deep"],ring)
    dab(rgb,i,c["fish"],school)
    dab(rgb,i,c["pearl"],fleck*.78)
    # Crossed lacing closes like baleen. Only one corner exhales at
    # a time between lunges, with a second answering on the offbeat.
    i = v["trim"]
    q = v["side"].astype(int)
    close = v["close"]
    roof = v["roof"]
    side = q==int((n//2+mirror)%2)
    lace = v["lace"]
    hat = max(0.,1-4.6*abs(f.audio.beat-.52))*min(1.,e.air*3)
    dab(rgb,i,c["air"],(~roof)*close*side*(lace|(k<.34))*(.35+.48*bass))
    dab(rgb,i,c["pearl"],roof*close*lace*hat)
    dab(rgb,i,c["fish"],roof*close*(~side)*(~lace)*(.24+.52*voice))
    if age<8:
        dab(rgb,i,c["lip"],roof*close*shut[q])
        dab(rgb,i,c["throat"],(~roof)*close*live[q]*(local[q]<1.03)*.97)
    # Three open jaws on the front sill before the hunters separate.
    if age<1.35:
        i,u = v["beams"],v["u"]
        radius = abs(abs(u)-.59)
        gap = np.minimum(radius,abs(u))
        floor = (~v["high"]) & (abs(u)<.89)
        edge = .075+.14*min(1.,age*1.4)
        rgb[i[floor]] *= .07
        dab(rgb,i,c["throat"],floor*(gap>edge)*.92)
        dab(rgb,i,c["lip"],floor*(abs(gap-edge)<.043))
    togo = s.togo
    if deck and not chorus and deck.next_phrase and deck.next_phrase.kind=="chorus":
        if deck.next_phrase_in is not None:
            togo = deck.next_phrase_in/s.span
    rgb *= s.light*(.18+.82*np.clip(togo/8,0,1))*(1+.25*big)
    # One bright broadside per call, with its own black outline.
    i = v["beams"]
    here = high==bool(v["call"]%2 or v["pack"]>.72)
    if age<1.35:
        here = high
    at = (u-v["fish"]*.74)*direction
    mark = here & (abs(at)<.31)
    rgb[i[mark]] *= 1-.87*voice
    flash = mark & ((abs(at)<.17)|((at<-.21)&v["gleam"]))
    dab(rgb,i,c["pearl"],flash*voice*s.hero_light)
    rgb *= .18+.82*min(1.,3.5*f.energy)
