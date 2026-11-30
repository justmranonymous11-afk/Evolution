# Planetary model and interpretation

The model radius is 80 m. A level-4 icosphere dual mesh has 2,562 control volumes, 12 pentagons, and 7,680 shared edges. Each volume receives one third of the spherical area of its adjacent triangles. Quantizing area to µmol of liquid water per micrometre of height yields an exact integer hypsometric curve (`VolumeCurve`), storing any partial final micrometre as an exact rational residual (`residual_umol / wetted_umol_per_um`). The 13-pool × 14-species integer stoichiometry ledger tracks all eight conserved atomic inventories (`C`, `H2`, `O`, `S`, `Fe`, `NP`, `Ca`, `Ir`) in `i64`/`i128` with strictly zero drift.

## Radiation, atmosphere, moisture, and ocean chemistry

Daily insolation integrates positive solar zenith cosine between sunrise and sunset, including polar night and midnight sun, over an eccentric orbit with 23 kyr precession and 41 kyr obliquity cycles. A 12-band energy balance runs 4 daily substeps (`tau_therm ~ 2.4` model days) with bistable sea-ice/snow albedo hysteresis, greenhouse opacity (`CO2` + `CH4`), conservative meridional heat diffusion, and optical-depth shortwave attenuation (`exp(-tau / 0.7)`).

Atmospheric moisture evaporates from ice-free ocean cells via Clausius-Clapeyron saturation (`6.0–7.5%/K`), advects across the full 2,562-cell sphere along prevailing trades/westerlies, and condenses orographically on windward slopes (`>= 2x` windward-to-leeward rain shadow). Priority-Flood routes liquid precipitation across flats and depressions with exact outlet balance. Glacial deformation uses Glen's law (`n = 3`) with adaptive substeps (`CFL <= 0.5`).

Air–ocean gas exchange obeys Henry's law for `O2`, `CO2`, and `CH4` with Van 't Hoff temperature-dependent solubility (driving ocean deoxygenation under warming), coupled to carbonate speciation (`DIC`, `Ca`, `Acid`, calcite saturation `Omega_calc ~ 3.0` initially), photochemical `CH4 + 2 O2 -> CO2 + 2 H2O` oxidation, ozone UV transmittance (`exp(-tau_O3)` with `tau_O3 ~ pO2^0.4`), Stommel wind-driven ocean gyres, and CLAW cloud optical depth. Optional zero-mean L2 weather anomalies (`l2_rain`, `l2_wind_u`, `l2_wind_v`) are orthogonal to the L3–L6 macro state (`macro_hash` invariant over 10 model years).

## Lagrangian plate tectonics, erosion, and stratigraphy

Seven kinematic plates carry Lagrangian `CrustParticle`s (`<= CRUST_CAP = 40,960`) rotated rigidly on seeded Euler poles (intra-plate angular distance error `< 1e-9` rad) in constant-size Rayon chunks for 1/4/16-thread bit-exact determinism. Divergent rifts create young oceanic crust (`age_kyr = 0`), while convergent margins thicken crust via Airy isostatic uplift, glacial isostatic adjustment, and stream-power incision (`K A^m S^n`) modulated by biotic root weathering. Hydrothermal vents localize physically from divergent ridge heat flux, permeability, and mantle hotspots (not a boolean copy of spreading flags).

Each crustal cell maintains a bounded `<= 64`-layer `StratumLayer` column (`drill_core`) recording lithology (`Basalt`, `Carbonate`, `Siliciclastic`, `Diamictite`, `VolcanicAsh`, `ImpactEjecta`), age, thickness, `delta13c`, `Ir` micromoles, and taphonomically filtered `FossilSummary` records (hard-shell biomineralization and anoxic soft-body preservation).

## Finite-duration cataclysms

Forced bolide impacts excavate transient and final craters via Collins scaling directly into the crustal mesh, launch a propagating linear shallow-water tsunami (`c = sqrt(g h)` verified within 5%), inject a finite 256-tick `Ir` + dust plume, and deposit global `Ir` ejecta strata across `> 2,000` cells. Forced Large Igneous Provinces (LIPs) release `10%` of the initial exogenic carbon inventory plus `SO2` progressively over six model days, driving initial sulfate aerosol cooling (`< -1.5 K`), multi-day `CO2` greenhouse warming (`+2.5..+8.5 K`), sulfuric acid + `CO2` ocean acidification (`Omega` collapse), ocean `O2` deoxygenation, and volcanic ash strata.

## Deep-time scheduling and metrics

Annual orbital years advance by 1,000 while geological and stellar years advance by `geo_accel` (canonically 20,000). Background weathering and outgassing stay strictly unaccelerated in model-year units. Async L3 routing, L4 cryosphere/sea-level, and L5 plate jobs capture immutable frozen inputs and commit at deterministic logical ticks so crashes and restarts reproduce byte-identical state hashes.
