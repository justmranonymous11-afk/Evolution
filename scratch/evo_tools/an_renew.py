"""Does an honest, paid stroke pay? By where the body lives. usage: an_renew.py BASE ARM [R2BASE R2ARM]
Files of `payoff ride ... base` and `... drive` (TREAT=mus, WARM and SKIP set). The class comes from the untouched run:
surface or bed most of the time, anchored, or in mid-water. Net = carbon fixed minus the carbon the strokes burnt.
Bodies that lived through nearly the whole count in both runs; "with the dead counted" takes all of them, each for the
time it lived. Standard errors: whole cells drawn again."""
import sys, numpy as np, pandas as pd
UJ = 150000.0  # energy per umol of carbon burnt
rd = lambda f: pd.read_csv(f, sep='\t').set_index('id')
CL = {'surface': lambda x: x.surff > .8, 'bed': lambda x: x.bedf > .95, 'anchored': lambda x: x.anchf > .5,
      'mid-water': lambda x: (x.surff <= .8) & (x.bedf <= .95) & (x.anchf <= .5), 'all': lambda x: x.bedf > -1}
def pair(b, a):
    j = a[a.treated == 1].join(b, rsuffix='_b', how='inner'); j['cls'] = ''
    base = j[[c for c in j if c.endswith('_b')]].rename(columns=lambda c: c[:-2])
    for k in ('surface', 'bed', 'anchored', 'mid-water'): j.loc[CL[k](base), 'cls'] = k
    return j
def boot(j, f, n=400):
    g = np.random.default_rng(1); ix = [np.where(j.cell_b.values == c)[0] for c in np.unique(j.cell_b)]
    v = j.to_dict('series'); v = {k: np.asarray(x) for k, x in v.items() if k != 'cls'}
    at = lambda s: f({k: x[s] for k, x in v.items()})
    return at(np.arange(len(j))), np.std([at(np.concatenate([ix[i] for i in g.integers(0, len(ix), len(ix))])) for _ in range(n)])
net = lambda v: 100 * ((v['fixed'].sum() - v['paid'].sum() / UJ) / max(v['fixed_b'].sum() - v['paid_b'].sum() / UJ, 1e-9) - 1)
gross = lambda v: 100 * (v['fixed'].sum() / max(v['fixed_b'].sum(), 1e-9) - 1)
allin = lambda v: 100 * ((v['fixed'].sum() + v['ing'].sum() - v['paid'].sum() / UJ) / max(v['fixed_b'].sum() + v['ing_b'].sum() - v['paid_b'].sum() / UJ, 1e-9) - 1)
young = lambda v: 100 * v['births'].sum() / max(v['births_b'].sum(), 1)
T = int(rd(sys.argv[1]).ticks.max()); J = pair(rd(sys.argv[1]), rd(sys.argv[2])); K = pair(rd(sys.argv[3]), rd(sys.argv[4])) if len(sys.argv) > 4 else None
print(f'{sys.argv[2]} against {sys.argv[1]}, {T} ticks counted')
for k in ('surface', 'bed', 'anchored', 'mid-water', 'all'):
    a = J if k == 'all' else J[J.cls == k]; w = a[(a.ticks >= .94 * T) & (a.ticks_b >= .94 * T)]
    if len(w) < 20: print(f'  {k:9s} n {len(w)}: too few'); continue
    n, g, i, y, d = boot(w, net), boot(w, gross), boot(w, allin), boot(a, young), boot(a, net); r2 = ''
    if K is not None:
        c = K if k == 'all' else K[K.cls == k]; c = c[(c.ticks >= .94 * T) & (c.ticks_b >= .94 * T)]
        if len(c) >= 20: h = boot(c, gross); q = 100 * ((1 + n[0] / 100) / (1 + h[0] / 100) - 1); r2 = f' | r2 pair {h[0]:+.1f} se {h[1]:.1f} -> against it {q:+.1f} se {np.hypot(n[1], h[1]):.1f}'
    print(f'  {k:9s} n {len(w):4d} cells {w.cell_b.nunique():4d} | lasting {1e3 * w.lasting_b.median():.2f} -> {1e3 * w.lasting.median():.2f} mm/s, slip {1e3 * w.slip_b.median():.1f} -> {1e3 * w.slip.median():.1f}, at surface {w.surff_b.mean():.2f} -> {w.surff.mean():.2f}'
          f' | light carbon {g[0]:+.1f} % se {g[1]:.1f}, net of strokes {n[0]:+.1f} se {n[1]:.1f}{r2} | with food, net {i[0]:+.1f} se {i[1]:.1f} | net with the dead counted {d[0]:+.1f} se {d[1]:.1f}'
          f' | young of {len(a)}: {a.births_b.sum()} -> {a.births.sum()} = {y[0]:.0f} % se {y[1]:.0f}, alive {a.alive_b.mean():.3f} -> {a.alive.mean():.3f}')
