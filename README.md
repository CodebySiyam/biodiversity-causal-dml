# Beyond change scores

**Spatiotemporal double machine learning for causal attribution of interacting drivers of biodiversity change**

> Status: work in progress (Step 1: data feasibility check)

## What this project does

Most global studies of biodiversity change use two steps: compute a trend per site,
then regress the trends on environmental drivers. This approach has known causal
problems. This project estimates the causal effects of several interacting drivers
(climate, land use, forest loss, nitrogen deposition, human footprint) directly from
yearly biodiversity values, using double machine learning with spatial confounding
control and heterogeneous effects.

## Data

- **BioTIME 2.0** (Dornelas et al. 2025, *Global Ecology and Biogeography*,
  doi:10.1111/geb.70003). Download from Zenodo: https://zenodo.org/records/15222193
- Raw data is NOT stored in this repo. Notebook 01 downloads it to `data/raw/`.

## Project structure

    configs/      settings (years, thresholds, grid size)
    data/         raw/ (never edited), processed/, drivers/   [not tracked by git]
    docs/         dag.md (causal diagram), decisions.md (choices log)
    notebooks/    one notebook per step
    src/          reusable code
    tests/        tests on small fake data
    outputs/      tables and figures                         [not tracked by git]

## How to run

    conda create -n biocausal python=3.11
    conda activate biocausal
    pip install pandas numpy matplotlib h3 pyreadr pyarrow tabulate jupyter
    jupyter notebook   # open notebooks/01_step1_data_check.ipynb

## Roadmap

- [ ] 1. Data feasibility check
- [ ] 2. Fix the research question
- [ ] 3. Causal DAG
- [ ] 4. Data pipeline (gridding, rarefaction, drivers)
- [ ] 5. Baselines
- [ ] 6. Spatiotemporal DML method
- [ ] 7. Semi-synthetic benchmark
- [ ] 8. Results + sensitivity analysis
- [ ] 9. Paper

## Citation

Paper in preparation. Please cite BioTIME 2.0 if you use the data.

## License

Code: MIT. Data: see BioTIME license (CC BY 4.0).
