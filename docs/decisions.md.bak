# Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-05 | Use BioTIME 2.0 (Zenodo v4, 15 April 2025) | Largest assemblage time-series database, covers 2000-2023 |
| 2026-11-18 | Main realm: Terrestrial; Freshwater as replication | Land drivers match the novelty; marine coverage collapses after 2009 |
| 2026-11-18 | Window 2000-2019, periods 2000-2009 vs 2010-2019 | Coverage falls to near zero after 2019 (reporting lag + COVID) |
| 2026-11-18 | Tropics not reported separately | Tropical share < 3% of eligible assemblages |
| 2026-11-18 | Study dominance handled by study-clustered CIs, study-grouped cross-fitting, leave-one-study-out test | Top-5 studies hold ~85% of terrestrial assemblages |
| 2026-11-18 | Cluster and cross-fit by PROGRAM (title-based), not STUDY_ID | Several study IDs share one monitoring program (e.g. Swedish Bird Survey 634/635) |
| 2026-11-18 | Primary outcome log rarefied richness; abundance only for count/density studies | Some studies record presence or calling indices, not counts |
| 2026-11-18 | Sample-based rarefaction to min samples/year, 30 repeats, seed 42 | Equal effort per year within each assemblage |
| 2026-11-18 | Joint model gives direct effect of temperature; separate total-effect model | Temperature can cause forest loss (DAG) |
| 2026-11-18 | Abundance excluded for study 693 (NAAMP) | Calling/detection index, not counts |
| 2026-11-18 | Benchmark calibrated to real within-site SD, AR1 and noise | Within-site share of variance is only 2.8% (terrestrial) and 11% (freshwater) |
| 2026-11-18 | Temperature effect = effect of anomalies; also report 3-yr moving average | Site + year effects identify weather-scale variation (weather vs climate) |
| 2026-11-22 | Excluded 3 cells with missing drivers | Greenland, outside Hansen coverage; no values invented |
| 2026-11-22 | Hansen GFC 2025 v1.13, lossyear unmasked to 0, land-only mean | Masked lossyear gave share-of-loss instead of share-of-land (bug found in test) |
| 2026-11-22 | Drivers lagged 1 yr; climate also 3-yr mean; land cover 3-yr mean (min 1 yr for land cover, so 2002 uses 2001 only) | Drivers must precede outcome; MODIS year-to-year flicker; land data start 2001 |
| 2026-11-22 | Forest driver = cumulative loss share since 2001 | Biodiversity responds to habitat amount; Hansen gain not annual so not used |
| 2026-11-22 | Population: GPW 5-yearly, linear interpolation on log scale | Only 5-yearly data available; effect expected to be weakly identified |
| 2026-11-22 | Outcome years 2002-2019 | First year with all lagged drivers |
| 2026-11-22 | Treatments: temp_3y, prec_3y, cumloss_lag1, crop_3y + temp_3y x cumloss_lag1 | Enough within-site variation; within-site correlations all < 0.2 except overlapping temp specs |
| 2026-11-22 | temp_lag1, prec_lag1 as robustness specs | 3-yr means closer to climate (weather vs climate critique) |
| 2026-11-22 | Urban and population as controls only, not treatments | Urban unchanged in 90% of sites; population is interpolated (no usable within variation) |
| 2026-11-22 | Cropland effect reported with caveats | No change in 45% of terrestrial sites; MODIS flicker adds measurement error (attenuation) |
| 2026-11-22 | Spatial confounder = 50% driver-based + 50% independent random field | Benchmark must not be tailored to the method's spatial features |
| 2026-11-22 | Our method M6: within-site targets + distributional Mundlak features + kNN spatial lags of driver shocks + program x space clustering | Econometric CRE-DML (M5) biased when ~97% of variance is between sites |
| 2026-11-22 | Quick benchmark: 7 scenarios x 5 repeats; LightGBM nuisance; 5 folds grouped by program | Check before full run |
| 2026-11-23 | M6 v2: + deviation features, interaction-aware spatial context, 3x repeated cross-fitting, t(G-1) critical values | v1 had false interaction and low coverage |
| 2026-11-23 | Added M7 predict-then-explain (4 feature sets, SHAP + finite differences) | Tests whether predictive accuracy implies causal accuracy (RQ0) |
| 2026-11-23 | Added S8 trending regional confounder | Realistic confounders trend; tests change scores |
| 2026-11-23 | LightGBM 150 trees, lr 0.1 for all methods | Runtime on CPU; same for every method |
| 2026-11-23 | Benchmark: main 8 scen x 20 reps; predict 3 x 10; ablation 3 x 10 | Resume-safe; can add repeats later |
| Day 7 | Real-data main analysis: M1-M6 on terrestrial richness; M6 with 5 repeated cross-fits | Final estimates need stable cross-fitting |
| Day 7 | Effects reported per typical within-site change, per natural unit, and as % richness | Readable for ecologists |
| Day 8 | Heterogeneity = best linear projection on standardized site traits; subgroups need >=50 sites and >=3 programs | Avoid unstable small-group estimates |
| Day 8 | Lag model: annual temperature and annual forest loss at t-1..t-4, outcome years 2005-2019 | Climate data start 2000, forest loss 2001 |
| Day 8 | Placebo (circular time shift within site, 30 rounds) to calibrate M6 CIs; factor >= 1 only | Few dominant programs can make clustered CIs too narrow |
| Day 8 | Interaction claimed only if M6 and two-way FE agree in sign and both CIs exclude 0 | Benchmark showed a small positive interaction bias in M6 |
| Day 8 | Heterogeneity = best linear projection on standardized site traits; subgroups need >=50 sites and >=3 programs | Avoid unstable small-group estimates |
| Day 8 | Lag model: annual temperature and annual forest loss at t-1..t-4, outcome years 2005-2019 | Climate data start 2000, forest loss 2001 |
| Day 8 | Placebo (circular time shift within site, 30 rounds) to calibrate M6 CIs; factor >= 1 only | Few dominant programs can make clustered CIs too narrow |
| Day 8 | Interaction claimed only if M6 and two-way FE agree in sign and both CIs exclude 0 | Benchmark showed a small positive interaction bias in M6 |

## 2026-11-27 — Day 9A: inference under program dominance
- Effective number of programs (rows) = 3.4 of 114; top-3 programs = 85% of terrestrial rows.
- Main M6 inference switched to program cluster-jackknife (CV3) with t(G-1). Reason: two-way cluster SEs were
  1.5-1.9x too small (jackknife and placebo agree).
- Fixed cluster_vcov fallback (non-PSD two-way -> larger one-way matrix): src/analysis/inference.py.
- Taxon/biome subgroup results withdrawn: each subgroup is dominated by one program.
- Placebo results: see results/day9/tables/placebo_cyclic_jackknife.csv and placebo_lead_test.csv.
