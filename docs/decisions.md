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
