# Causal DAG — DRAFT v0.1 (2026-11-18), needs ecologist review

## Diagram

```mermaid
graph LR
  SITE[Fixed site traits<br/>elevation, soil, biome] --> TEMP & FOREST & LAND & B
  REGION[Regional trends<br/>economy, policy] --> FOREST & LAND & HUMAN & B
  YEAR[Common year shocks] --> TEMP & B
  HUMAN[Human pressure<br/>population] --> FOREST & LAND & B
  PA[Protected status] --> FOREST & LAND & B
  TEMP[Temperature] --> FOREST
  TEMP --> B[Biodiversity<br/>rarefied richness]
  PREC[Precipitation] --> B
  FOREST[Forest loss] --> B
  LAND[Cropland + urban] --> B
  TEMP --> GREEN[Greenness NDVI]
  FOREST --> GREEN --> B
  B --> SAMPLED((Site sampled))
  FOREST --> SAMPLED
```

## Variables and roles

| Variable | Role | How we handle it |
|---|---|---|
| Temperature, precipitation, forest loss, cropland+urban | Drivers (treatments), lagged | Estimated jointly with DML |
| Human pressure (population) | Driver AND confounder of land drivers | Driver in joint model; adjusted when estimating land drivers |
| Fixed site traits | Confounder (time-invariant) | Assemblage fixed effects (within-site design) |
| Regional trends | Confounder (spatially varying) | Spatial embeddings x time in nuisance models |
| Common year shocks | Confounder | Year effects |
| Protected status | Confounder (measured before driver) | Adjusted, lagged |
| Greenness (NDVI) | MEDIATOR | Never adjusted |
| Site sampled | COLLIDER / selection | Not adjusted; balanced-panel robustness check |
| Sampling effort | Measurement bias | Rarefaction |
| Biome, taxon, baseline temp, baseline forest | Effect modifiers | Used for heterogeneity (CATE) |

## Key note: temperature and forest loss
Temperature can cause forest loss (drought, fire). So:
- Effect of forest loss: adjust for temperature (confounder).
- Effect of temperature in the joint model is a *direct* effect (not through forest loss).
- We also report the *total* effect of temperature from a model that does not adjust for forest loss.

## Open questions for the ecologist
1. Is population density a good proxy for human pressure here?
2. Which lags are plausible per driver (1 year? 3-year mean?)
3. Missing confounders? (e.g. invasive species, pesticide use: unmeasured -> sensitivity analysis)
