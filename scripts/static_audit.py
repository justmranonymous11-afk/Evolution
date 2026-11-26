#!/usr/bin/env python3
"""Static regression checks on the authoritative Rust sources and workspace profiles."""
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CRATES=('protocol','sim-world','sim-geo','sim-life','sim-patho','world-server')
# Includes source outside src/lib.rs and deliberately excludes verification fixtures.
RULES=[
    ('hardcoded body plans',r'\b(?:enum\s+(?:BodyPlan|Taxon)|struct\s+(?:Predator|Herbivore))\b','all'),
    ('directed scripted behavior',r'(?i)\b(?:move_?towards|flee_?from|kill_fraction|send_signal)\s*\(','all'),
    ('linear segment-only body',r'(?i)\b(?:body|segments)\s*:\s*Vec\s*<\s*Segment\s*>','all'),
    ('direct propulsion',r'\b(?:pos|position)\s*\+=\s*(?:forward|forward_dir)\s*\*','sim'),
    ('rectified propulsion',r'\b(?:force|thrust)\s*=\s*(?:forward|forward_dir)\s*\*\s*(?:abs\s*\(|\w+\.abs\s*\()','sim'),
    ('geological mortality',r'\b(?:kill_fraction|cull|extinct|mortality_rate)\b','sim-geo'),
    ('scripted flood notification',r'"Flood!"','sim'),
    ('sea level assignment',r'\bsea_level\s*=(?!=)','sim'),
    ('unimplemented authoritative function',r'\b(?:todo|unimplemented)!\s*\(|\bTODO\b','all'),
    ('unordered state collection',r'\bHashMap\b','sim'),
    ('native target or fast math',r'target-cpu=native|fast-math','config'),
]
identity=re.compile(r'\b(?:entity_id|species|emitter_id|target_id|position|coordinates|is_land|is_probe|user_cue)\b')
violations=[]
scanned=[]
counts={key:0 for key,*_ in RULES}

def check(key,ok,detail):
    if not ok:
        violations.append({'rule':key,'detail':detail})

for crate in CRATES:
    base=ROOT/crate/'src'
    check('authoritative crate sources present',base.is_dir() and any(base.rglob('*.rs')),crate)
    for file in base.rglob('*.rs'):
        text=file.read_text()
        rel=str(file.relative_to(ROOT));scanned.append(rel)
        for rule,pattern,scope in RULES:
            if scope=='config' or scope not in ('all',crate) and not(scope=='sim' and crate.startswith('sim-')):
                continue
            for match in re.finditer(pattern,text):
                counts[rule]+=1
                violations.append({'rule':rule,'file':rel,'line':1+text.count('\n',0,match.start()),'match':match.group()})

for file in [ROOT/'Cargo.toml',ROOT/'.cargo/config.toml',ROOT/'scripts/heavy']:
    text=file.read_text()
    for rule,pattern,scope in RULES:
        if scope=='config':
            for m in re.finditer(pattern,text):
                counts[rule]+=1
                violations.append({'rule':rule,'file':str(file.relative_to(ROOT)),'line':1+text.count('\n',0,m.start()),'match':m.group()})

manifest=tomllib.loads((ROOT/'Cargo.toml').read_text())
profile=manifest['profile']['release']
for name,value in [('panic','unwind'),('lto','thin'),('codegen-units',16),('debug','line-tables-only')]:
    check('release profile',profile.get(name)==value,f'{name} must be {value!r}')
config=tomllib.loads((ROOT/'.cargo/config.toml').read_text())
check('build jobs',config.get('build',{}).get('jobs')==4,'four Cargo workers')
contract=(ROOT/'protocol/src/lib.rs').read_text()
local=re.search(r'pub\s+struct\s+LocalSensoryInput\s*\{([^{}]*)\}',contract,re.S)
check('sensory contract',bool(local),'LocalSensoryInput type absent')
if local:
    check('local-only sensory fields',not identity.search(local[1]),'nonlocal field in LocalSensoryInput')

def selftest():
    seeded={
        'hardcoded body plans':'enum Taxon { Worm }',
        'directed scripted behavior':'moveTowards(food)',
        'linear segment-only body':'segments: Vec<Segment>',
        'direct propulsion':'pos += forward*speed',
        'rectified propulsion':'force=forward_dir*actuator.abs(',
        'geological mortality':'fn cull(',
        'scripted flood notification':'"Flood!"',
        'sea level assignment':'g.sea_level = h',
        'unimplemented authoritative function':'todo!()',
        'unordered state collection':'HashMap',
        'native target or fast math':'-Ctarget-cpu=native',
    }
    return all(re.search(p,seeded[k]) for k,p,_ in RULES)
check('audit positive controls',selftest(),'one or more forbidden samples went undetected')
report={'type':'source and configuration pattern audit','files':sorted(scanned),'rules':[r[0] for r in RULES],
        'matches':counts,'violations':violations,'pass':not violations,
        'limitations':['Pattern checks can detect specified constructs. They cannot establish complex model behavior, absence of indirect recursion or physical causation.']}
import os
path=Path(os.environ.get('GENESIS_EVIDENCE_DIR',ROOT/'artifacts'))/'static_audit.json' 
temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(path)
print(f'{len(scanned)} Rust files checked; {len(violations)} static violations')
for v in violations:print(json.dumps(v))
sys.exit(bool(violations))
