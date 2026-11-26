"""Evaluate original gates without substituting an available proxy for a hard clause."""
import argparse
import json
import math
import tomllib
from pathlib import Path
import numpy as np
from scipy import signal, stats
import diptest
from blake3 import blake3

ROOT=Path(__file__).resolve().parents[1]
FROZEN='b04c382b83ccf0bbb3de93e2c1bc5d8646718d8b6de6369f88756cb0917e11fc'

def read(p):
    return json.loads(p.read_text())
def save(p, value):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def ratio(a,b):
    return float(a/b) if b!=0 else None

def planetary(d):
    yy=d['samples']
    # Use the last 80% of annual samples to exclude initial conditions. Frequencies
    # are cycles per orbital equivalent year. Resolution is one periodogram bin.
    last=yy[len(yy)//5:];x=np.array([q['ice_umol'] for q in last],dtype=float)
    orbital_step=last[1]['orbital_year']-last[0]['orbital_year']
    hz,power=signal.periodogram(x,fs=1./orbital_step,window='hann',detrend='linear')
    peaks={}
    for period in [23000,41000]:
        k=int(np.argmin(np.abs(hz-1/period)))
        background=np.r_[power[max(1,k-24):k-3],power[k+4:k+25]]
        # A local maximum must exist within a single frequency bin of the driver.
        center=int(np.argmax(power[k-1:k+2]))+k-1
        prominence=ratio(power[center],np.median(background))
        peaks[str(period)]={'power_relative_to_local_median':prominence,
                            'period_orbital_years':float(1/hz[center]),
                            'interior_peak':bool(power[center]>max(power[center-1],power[center+1]) and np.ptp(x)>0)}
    stat,p=diptest.diptest(np.array(d['final_elevations_m']))
    area,length=np.array(d['mouth_area_length_m']).T
    fit=stats.linregress(np.log(area),np.log(length))
    return {'years':d['model_years'],'geological_years':d['geologic_years'],'orbital_years':d['orbital_years'],
            'assembly_breakup_crossings':len(d['crossing_pairs']),'young_oceanic_area_fraction':d['young_oceanic_area_fraction'],
            'dip':float(stat),'dip_p':float(p),'hack_h':float(fit.slope),'hack_r_squared':float(fit.rvalue**2),'river_mouths':len(area),
            'ice_spectrum':peaks,'post_transient_model_years':len(last),'nonzero_annual_ice_after_transient':int(np.count_nonzero(x)),
            'atomic_drift':d['atomic_drift'],'wall_seconds':d['wall_seconds']}

def impact_lip(e):
    series={k:v['series'] for k,v in e['cataclysm'].items()};c,i,l=[series[k] for k in ['control','impact','lip']]
    def npp(a,b):return (b['gross_fixed']-a['gross_fixed'])-(b['autotrophic_respired']-a['autotrophic_respired'])
    # Fixed early interval and late interval. Avoid selecting a nearly zero control bin.
    end=next(j for j,q in enumerate(i) if q['tick']-i[0]['tick']>=16384)
    early=ratio(npp(i[0],i[end]),npp(c[0],c[end])) if npp(c[0],c[end])>0 else None
    late=ratio(npp(i[-9],i[-1]),npp(c[-9],c[-1])) if npp(c[-9],c[-1])>0 else None
    dt=np.array([p['temperature_k']-q['temperature_k'] for p,q in zip(l,c)])
    return {'impact':{'npp_ratio_first_day':early,'npp_ratio_last_day':late,
                'npp_umol_first_day':[npp(i[0],i[end]),npp(c[0],c[end])],
                'npp_umol_last_day':[npp(i[-9],i[-1]),npp(c[-9],c[-1])],
                'dust_tau_last_day_start':i[-9]['dust_tau'],'end_ir_umol':i[-1]['ir_sediment'],
                'cumulative_excess_deaths':i[-1]['deaths']-c[-1]['deaths'],
                'max_absolute_par_error':max(abs(q['par']-math.exp(-q['dust_tau']/0.7)) for q in i)},
            'lip':{'minimum_delta_temperature_k':float(min(dt)), 'final_delta_temperature_k':float(dt[-1]),
                   'peak_sulfate_tau':max(p['sulfate_tau'] for p in l),
                   'final_delta_air_co2':l[-1]['co2_air']-c[-1]['co2_air'],'final_delta_air_o2':l[-1]['o2_air']-c[-1]['o2_air'],
                   'final_delta_calcite_saturation':l[-1]['omega_proxy']-c[-1]['omega_proxy'],
                   'final_delta_biomass':l[-1]['biomass']-c[-1]['biomass']}}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--report',type=Path,default=ROOT/'verification/report');args=parser.parse_args()
    args.report.mkdir(parents=True,exist_ok=True)
    gates_bytes=(ROOT/'verification/gates.toml').read_bytes();assert blake3(gates_bytes).hexdigest()==FROZEN
    g=tomllib.loads(gates_bytes.decode())
    p=args.out; rows=[]
    def check(gate,name,ok,source):
        rows.append(dict(gate=gate,requirement=name,status='unverified' if ok is None else ('pass' if ok else 'fail'),evidence=source))
    def unit(name):
        return any(line.strip().endswith('::'+name+' ... ok') or line.strip()=='test '+name+' ... ok' for line in tests)
    tests=(p/'tests.log').read_text().splitlines()
    m=read(p/'mechanisms.json');e=read(p/'evolution_proof.json');v=read(p/'mutations.json')
    d=planetary(read(p/'deep_time.json'));sp=read(p/'spatial_diagnostics.json')
    static=read(p/'static_audit.json')
    check(1,'Eight integer invariants in canonical, control and geological experiment',
          all(int(x)==0 for a in [m['atomic_drift'],e['atomic_drift'],e['control_atomic_drift'],d['atomic_drift']] for x in a),'mechanisms.json, evolution_proof.json, deep_time.json')
    check(1,'Deterministic 1/4/16-thread state and pending plate computation',
          m['threads']==g['gate1']['threads'] and all(len(set(m[k]))==1 for k in ['state_5000','async_plate_commit']),'mechanisms.json')
    check(1,'L2 on/off coarse-state equality over ten model years',len(set(m['coarse_10_years']))==1,'mechanisms.json')
    check(1,'Observer labels independent at tick 5000',m['observer_5000']==m['state_5000'][0],'mechanisms.json')
    check(1,'Clock ladder and rejection of invalid configurations',unit('clocks'),'tests.log')
    check(1,'Rust and TypeScript little-endian golden bytes',unit('vectors') and 'typescript wire vectors passed' in tests,'tests.log')
    check(1,'Static ban audit',all(x==0 for x in static['matches'].values()),'static_audit.json')
    check(1,'Mutation trials in ledger, transport and sea-level inversion',v['executed']>=g['gate1']['targeted_mutants_min'] and v['kill_fraction']>=g['gate1']['mutation_kill_fraction_min'] and v['infrastructure_errors']==0,'mutations.json')
    for name,test in [('Radial and bilateral closed surface fixtures','radial_and_bilateral_hulls_have_one_closed_surface'),('Spent and stored ATP closure','living_subaccounts_and_atp_close'),('Contact impulse conservation and detachment fixture','sticking_contact_is_momentum_neutral_and_breaks'),('Buoyancy and water-loss formula','immersion_and_evaporation'),('Physical light, sound and electric receptor fixtures','photons_sounds_electric'),('Predictive learning and plasticity controls','periodic_learning_with_ablations'),('Efference-copy replay','efference_copy_in_unpredictable_replay'),('Rain, saturation and thermal hysteresis fixtures','baroclinic_forcing'),('Priority-Flood outlet balance','runoff_outlet_closure'),('Exact integral hypsometry','integer_sea_volume_residual'),('Intraplate distance preservation','geometry_and_rotation')]:
        check(1,name,unit(test),'tests.log')
    check(1,'Twenty-thousand-tick terrestrial fixture, above-water rain and runoff',read(p/'land_fixture.json')['exported'],'land_fixture.json')
    check(1,'Age–ridge Spearman correlation',sp['age_ridge_threshold_met'],'spatial_diagnostics.json')
    check(1,'Highest elevations near convergent margins',sp['peak_convergence_threshold_met'],'spatial_diagnostics.json')
    check(1,'Vent localization',sp['vent_cells']>0 and sp['vent_cells_within_one_edge_of_rift']/sp['vent_cells']>=0.8,'spatial_diagnostics.json')
    for missing in ['All eight developmental forms and 300 reachable quantized morphotypes',
        'Purcell scallop ablation, paid regrowth and full modal flora validation',
        'Embodied communication, magnetoreception and acoustic grid closure',
        'Molecular binding, immune evasion, viral gene transfer and affinity mutants',
        'Full subsystem 5-sigma ablation matrix and saturated per-phase CPU budget']:
        check(1,missing,None,'No complete qualifying experiment')
    a=e['canonical'];control=e['control'];initial=e['initial']
    r0=ratio(a['disparity'],initial['disparity']);rc=ratio(a['disparity'],control['disparity'])
    check(2,'Paired 200000-tick bootstrap from basal life',e['ticks']>=g['gate2']['a']['ticks'] and initial['max_nodes']==1 and control['mutations']==0,'evolution_proof.json')
    init_planet=e['initial_planet'];final_planet=e['final_planet']
    budgets=['o2_ocean','methane_air','co2_ocean','np_ocean']
    deltas={k:final_planet[k]-init_planet[k] for k in budgets}
    check(2,'Oxygen, methane, carbon dioxide and nutrient inventories change',all(v!=0 for v in deltas.values()),'evolution_proof.json')
    check(2,'Articulation and active neural variance',a['max_nodes']>=3 and a['neural_variance']>0,'evolution_proof.json')
    check(2,'Autotrophs coexist with >50% ingested-carbon organisms',min(a['autotroph_count'],a['heterotroph_count'])>0,'evolution_proof.json')
    check(2,'Six-trait disparity relative to founders and control',None if None in [r0,rc] else r0>=3 and rc>=2,'evolution_proof.json')
    check(2,'Two distinct body-plan clusters',False if a['max_nodes']<=1 else None,'evolution_proof.json; no differentiated shapes if all are single nodes')
    check(2,'Active motility and taxis versus shuffled sensors',None,'No controlled assay establishes positive taxis')
    check(2,'Three reproductively isolated clades',None,'Clonal reproduction cannot establish prezygotic isolation')
    check(2,'20k model years and assembly/breakup',d['years']==20000 and d['assembly_breakup_crossings']>=1,'deep_time.json')
    check(2,'Hypsometry dip significance and oceanic age distribution',d['dip_p']<0.01 and d['young_oceanic_area_fraction']>=0.95,'science_metrics.json')
    check(2,'Hack exponent in [0.45, 0.70]',0.45<=d['hack_h']<=0.70,'science_metrics.json')
    check(2,'Sustained orbital ice-volume spectral peak',any(x['interior_peak'] and (x['power_relative_to_local_median'] or 0)>=5 for x in d['ice_spectrum'].values()),'science_metrics.json')
    check(2,'Viral coevolution and substitution-ratio experiment',None,'A population-compartment comparison has no substitution data')
    causal=impact_lip(e);ip=causal['impact'];lip=causal['lip']
    check(2,'Impact NPP drops by 50% during first day',ip['npp_ratio_first_day'] is not None and ip['npp_ratio_first_day']<=0.5,'science_metrics.json')
    check(2,'Recovery of positive NPP after clearing vs positive twin',ip['dust_tau_last_day_start']<0.5 and (ip['npp_ratio_last_day'] or 0)>0,'science_metrics.json')
    check(2,'Impact extinction of light and finite Ir deposition',ip['end_ir_umol']>0 and ip['max_absolute_par_error']<0.02,'science_metrics.json')
    check(2,'LIP cooling, warming, carbon, oxygen and calcite response',lip['minimum_delta_temperature_k']<0<lip['final_delta_temperature_k'] and lip['final_delta_air_co2']>0 and lip['final_delta_air_o2']<0 and lip['final_delta_calcite_saturation']<0,'science_metrics.json')
    reps=read(p/'paired_replicates.json');delta=[r['lip']['biomass']-r['control']['biomass'] for r in reps]
    sigma=ratio(abs(np.mean(delta)),np.std(delta,ddof=1))
    check(2,'LIP paired biomass effect exceeds five between-pair standard deviations',sigma is not None and sigma>5,'paired_replicates.json')
    rec=read(p/'recovery.json');soak=read(p/'soak.json')
    for item,res in rec['measurement_checks'].items():check(3,item.replace('_',' '),res,'recovery.json')
    for item,res in soak['measurement_checks'].items():check(3,item.replace('_',' '),res,'soak.json')
    check(3,'Forked molecular-virus stream and infected-host microscopy',None,'Tissue and fixed SIRS observables available')
    check(3,'Drill-core layer, fossils, isotope and phylogeny inspection',None,'Historical surface and impact marker available')
    anc=p/'ancestry.json';check(3,'Ancestral competition on a private historical clone',True if anc.exists() and read(anc).get('tested') is True else None,'ancestry.json')
    names=[x['name'] for x in read(p/'qa_checkpoints/index.json')];check(3,'All seven requested checkpoint exports',set(names)==set(g['gate3']['checkpoint_names']),'qa_checkpoints/index.json')
    check(3,'Tier-1 stored quantized globe and Tier-2 full-state history',unit('two_tier_atomic_history') and anc.exists() and read(anc).get('quantized_timeline_verified') is True,'ancestry.json, tests.log')
    summary={str(n):'pass' if all(r['status']=='pass' for r in rows if r['gate']==n) else 'not_passed' for n in range(1,4)}
    save(p/'science_metrics.json',dict(deep_time=d,disparity_vs_initial=r0,disparity_vs_control=rc,cataclysm=causal,
                biomass_twin_effect={'pairs':len(reps),'mean_difference':float(np.mean(delta)),'sample_sd':float(np.std(delta,ddof=1)),'abs_mean_over_sd':sigma}))
    e['measured_proofs']=read(p/'science_metrics.json')
    e['environmental_stock_deltas_umol']=deltas
    e['report_only']={
        'natural_viral_escape':'unmeasured; no molecular evolution model',
        'land_biomass_at_200k':'marine founders and descendants; terrestrial assay is a separate fork',
        'acoustic_mutual_information':None,'prop_grasp_frequency':None,'predictive_error_trend':None,
        'virus_epitope_substitution_ratio':None,'red_queen_lag':None,'virulence_trend':None,
        'survivor_trait_odds':None,'survivor_trait_note':'No clade-level comparative odds estimated. Endpoint biomass and populations are retained for each twin.',
        'short_year_snowball_with_life':None,'snowball_fixture_protocol':'reduced luminosity with standard calendar'}
    qa_request=g['gate3']['checkpoint_names']
    save(p/'qa_checkpoints/availability.json',{'requested':qa_request,'exported':names,
        'missing':[k for k in qa_request if k not in names],'endpoint_manifest':'index.json'})
    e['raw_experiments']={'annual_planet_history':'deep_time.json','independent_lip_twins':'paired_replicates.json','terrestrial_fixture':'land_fixture.json','clonal_competition':'ancestry.json'}
    save(p/'evolution_proof.json',e)
    save(args.report/'subsystems.json',dict(gates_blake3=FROZEN,gates=summary,certified=all(v=='pass' for v in summary.values()),checks=rows))
    print(json.dumps(summary))
    return 0 if all(v=='pass' for v in summary.values()) else 1
if __name__=='__main__':raise SystemExit(main())
