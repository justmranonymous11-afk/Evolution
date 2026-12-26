#!/usr/bin/env python3
# Reads wave_next. usage: an_next.py frame FILE... | lift FILE... | lumps FILE... | worth FILE [TICK] [group=all|mus|mid|mid_mus|top|bed|gutbed|bite|swim]
import csv, sys, collections, math
def rows(f): return list(csv.DictReader(open(f), delimiter='\t'))
def frame(f):
    r = rows(f); F = lambda x, k: float(x[k])
    print(f)
    for g in ('0', '0.3', '1', '3', '9.81'):
        v = [x for x in r if x['g'] == g]; n = len(v)
        med = lambda k: sorted(F(x, k) for x in v)[n // 2]
        print(f'  gravity {g}: plans {n}, upside down {sum(F(x,"down") for x in v)/n:.2f} of the time, angle of own up against up: median {med("tip"):.0f} deg, right hands of both frames agree (cosine) {sum(F(x,"agree") for x in v)/n:.2f}')
        for a, b, name in (('own_right', 'own_left', 'told right, turns right about its own axis      '), ('level_right', 'level_left', 'told right, turns right as seen from above      '), ('level_to', 'level_away', 'towards-brain, side felt in the level frame (engine)'), ('true_to', 'true_away', 'towards-brain, side felt in the true frame          ')):
            lim = 0.1 if 'own' in a or a == 'level_right' else 0.002
            d = [F(x, a) - F(x, b) for x in v]; w = sum(1 for q in d if q > lim); l = sum(1 for q in d if q < -lim)
            fam = collections.defaultdict(list)
            for x, q in zip(v, d):
                if abs(q) > lim: fam[x['kin']].append(q > 0)
            fs = [sum(q) / len(q) for q in fam.values()]
            print(f'    {name} yes {w:4d}  neither {n-w-l:4d}  no {l:4d}   share yes of those that move {w/max(1,w+l):.2f}   way or turn, mean {sum(d)/n:+.4f}')
def worth(f, tick=None, group='all'):
    r = rows(f); ts = sorted({int(x['t']) for x in r}); tick = tick or ts[-1]
    G = {'all': lambda x: True, 'mid': lambda x: x['place'] == '2', 'bed': lambda x: x['place'] == '1', 'top': lambda x: x['place'] == '0', 'bite': lambda x: x['bite'] == '1', 'mus': lambda x: float(x['muscle']) > 0.02, 'mid_mus': lambda x: float(x['muscle']) > 0.02 and x['place'] == '2', 'gutbed': lambda x: float(x['gut']) >= 0.03 and x['place'] == '1', 'swim': lambda x: x['swam'] == '1'}[group]
    by = collections.defaultdict(dict)
    for x in r:
        if int(x['t']) == tick and G(x): by[x['id']][int(x['kind'])] = x
    by = {i: d for i, d in by.items() if len(d) == 8}
    names = ['nothing', 'up', 'down', 'to light', 'from light', 'to food patch', 'to nearest body', 'random sideways']
    print(f'{f} tick +{tick} group {group}: {len(by)} bodies, {len({d[0]["cell"] for d in by.values()})} cells')
    if not by: return
    val = {'income': lambda x: int(x['fixed']) + int(x['ing']), 'eaten': lambda x: int(x['ing']), 'young': lambda x: int(x['births']), 'alive': lambda x: int(x['alive'])}
    base = {k: sum(g(d[0]) for d in by.values()) / len(by) for k, g in val.items()}
    print('   nothing:', ' '.join(f'{k} {v:.3f}' for k, v in base.items()))
    def eff(k, a, b=0):
        c = collections.defaultdict(list); g = val[k]
        for d in by.values(): c[d[0]['cell']].append(g(d[a]) - g(d[b]))
        n = len(by); m = sum(sum(v) for v in c.values()) / n
        return m, math.sqrt(sum((sum(v) - m * len(v)) ** 2 for v in c.values())) / n
    for a in range(1, 8):
        o = []
        for k in ('income', 'eaten', 'young', 'alive'):
            m, s = eff(k, a)
            o.append(f'{k} {100*m/base["income"]:+6.1f} % (se {100*s/base["income"]:.1f})' if k in ('income', 'eaten') else f'{k} {m:+.3f} (se {s:.3f})')
        up = sum(float(d[a]['up']) - float(d[0]['up']) for d in by.values()) / len(by); car = sum(float(d[a]['carried']) for d in by.values()) / len(by)
        m, s = eff('income', a, 7)
        print(f'   {names[a]:16s}', ' | '.join(o), f'| against random {100*m/base["income"]:+5.1f} % (se {100*s/base["income"]:.1f}) | carried {car:.2f} m, higher {up:+.3f} m')
def lift(f):
    # rates in mm/s over 512 ticks (16 s); gain = up-brain against strokes without turning
    r = list(csv.DictReader(open(f), delimiter='\t')); print(f)
    med = lambda v: sorted(v)[len(v) // 2] if v else float('nan')
    for g in ('0.3', '1', '9.81'):
        v = [x for x in r if x['g'] == g]; k = 1000 / 16
        d = lambda a, b: [(float(x[a]) - float(x[b])) * k for x in v]
        up, st, ud = d('up', 'straight'), d('straight', 'still'), d('up', 'down')
        n = max(1, len(v)); fam = {}
        for x, u in zip(v, up): fam.setdefault(x['kin'], []).append(u)
        print(f'  gravity {g}: plans {len(v)} ({len(fam)} lines), still body rises {med([float(x["still"]) * k for x in v]):+.1f} mm/s; strokes alone add {med(st):+.2f} (median); up-brain adds to that {med(up):+.2f}, over 5 mm/s in {sum(u >= 5 for u in up) / n:.2f}, under -5 in {sum(u <= -5 for u in up) / n:.2f}; up minus down {med(ud):+.2f}, right sign in {sum(u > 0 for u in ud) / n:.2f}; own path {med([float(x["way"]) * k for x in v]):.1f} mm/s')


def lumps(f):
    # umol per body from the lumps of the book; arms 0 sit, 1 random way, 2 to the nearest lump; every body once in each arm; se by cells
    r = rows(f); inc = {x['id']: int(x['real']) for x in r if int(x['real']) >= 0}; real = sum(inc.values()) / max(1, len(inc)); print(f, f'real income of these bodies in the same time {real:.1f} umol (those alive at the end)')
    for sp in sorted({x['speed'] for x in r}):
        d = collections.defaultdict(dict)
        for x in r:
            if x['speed'] == sp: d[x['id'], x['cell']][int(x['arm'])] = float(x['got'])
        n = len(d); m = [sum(v[a] for v in d.values()) / n for a in range(3)]
        def diff(a, b):
            c = collections.defaultdict(list)
            for (i, k), v in d.items(): c[k].append(v[a] - v[b])
            q = m[a] - m[b]; return q, math.sqrt(sum((sum(v) - q * len(v)) ** 2 for v in c.values())) / n
        o = [f'{name} {100*x/real:+.1f} % (se {100*s/real:.1f})' for name, (x, s) in (('aim minus random', diff(2, 1)), ('aim minus sitting', diff(2, 0)), ('random minus sitting', diff(1, 0)))]
        print(f'   {float(sp)*1000:.0f} mm/s: sit {m[0]:.1f}, random {m[1]:.1f}, aim {m[2]:.1f} umol; share of bodies that get any {sum(v[0]>0 for v in d.values())/n:.2f} {sum(v[1]>0 for v in d.values())/n:.2f} {sum(v[2]>0 for v in d.values())/n:.2f};', '; '.join(o), 'of the real income')


if sys.argv[1] == 'lumps':
    for f in sys.argv[2:]: lumps(f)
elif sys.argv[1] == 'lift':
    for f in sys.argv[2:]: lift(f)
elif sys.argv[1] == 'frame':
    for f in sys.argv[2:]: frame(f)
else:
    a = [x for x in sys.argv[2:]]; g = [x[6:] for x in a if x.startswith('group=')]; t = [int(x) for x in a if x.isdigit()]
    for f in a:
        if f.endswith('.tsv'): worth(f, t[0] if t else None, g[0] if g else 'all')
