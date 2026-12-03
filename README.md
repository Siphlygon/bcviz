# bcviz
GIS visualisations and spatial analysis of breast cancer data for Greater Manchester

## Description

![Map of age-standardised breast cancer incidence in females for each MSOA in Greater Manchester, 2018-2022, with the ten districts outlined and named](msoa_asr.png)

*Breast cancer incidence across Greater Manchester, made with `bcviz`. The incidence notebook in [`notebooks/`](notebooks/) shows how. Contains NDRS and ONS data (see [Data sources](#data-sources)).*

`bcviz` is a Python project aimed at enabling visualisations of the spatial structure of breast cancer statistics, primarily in Greater Manchester.

There is a wealth of evidence linking breast cancer to a range of factors, including ethnicity, socioeconomic status (SES) or deprivation, obesity/BMI, and pollution, to name a few. Some of these may increase the risk of developing breast cancer, while others may be linked to worse outcomes, such as a later stage at diagnosis, which is indicative of the chance of long-term survival.

These factors are not evenly distributed across a population, and especially not over a large geographical area. While there are a lot of published statistics on how outcomes vary between the regions of England, these factors often vary significantly over far smaller areas, such as within the Greater Manchester metropolitan area, but at a resolution that can be hard to understand without dedicated mapping.

Spatial analysis and visualisation provide a way to probe the spatial structure of breast cancer statistics and these risk factors, including any spatial dependence between the two. This can help to build understanding of their contributions to a neighbourhood's measured breast cancer risk, and thereby aid clinicians and policy makers in targeting interventions to the communities who need them the most.

## Status

`bcviz` is in early development. So far it can download breast cancer incidence, deprivation and boundaries for Greater Manchester, join them together, and draw choropleth maps such as the one above, including deprivation next to incidence. Other risk factors are next, along with spatial analysis of how they relate to breast cancer.

## Installation

`bcviz` needs Python 3.11 or later.

```bash
git clone https://github.com/Siphlygon/bcviz.git
cd bcviz
pip install -e .
playwright install chromium
```

`playwright install chromium` is only needed to download NDRS data, which has no API and is downloaded through its dashboard with a headless browser. If you want to develop `bcviz`, use `pip install -e ".[test]"` instead, which also installs `pytest` for running the unit tests.

## Usage

`bcviz` is a set of small building blocks for downloading data, preparing it and mapping it (see [Project structure](#project-structure)). The notebooks in [`notebooks/`](notebooks/) put them together into complete analyses, such as the map above (see [`notebooks/incidence.ipynb`](notebooks/incidence.ipynb)) and deprivation mapped next to incidence (see [`notebooks/deprivation.ipynb`](notebooks/deprivation.ipynb)). Downloaded data is kept in a `data/` folder, which is not part of the repository.

## Project structure

```
bcviz/
├── acquire/   downloading data, e.g. from the ONS Open Geography Portal and NDRS
├── data/      geographies, boundaries, and preparing data and joining it to boundaries
├── viz/       colour scales, maps, and plots of how measures relate (e.g. scatters)
└── utils/     logging
notebooks/     worked analyses, e.g. breast cancer incidence
tests/         unit tests
```

## Testing

With the `test` extras installed (see [Installation](#installation)):

```bash
pytest              # standard usage
pytest --cov=bcviz  # if you want to see coverage statistics (pytest-cov)
```

The tests run offline: they never download anything or open a browser, and don't need the `data/` folder. No end-to-end tests are currently made nor planned so double-check any full pipelines/processes.

## Data sources

The data used so far, with the attribution statements required when reproducing it:

- **Breast cancer incidence:** the [National Disease Registration Service (NDRS)](https://nhsd-ndrs.shinyapps.io/incidence_and_mortality/) incidence and mortality dashboard, NHS England.
- **Boundaries:** Middle layer Super Output Areas (December 2021) and Local Authority Districts (December 2021) boundaries from the [ONS Open Geography Portal](https://geoportal.statistics.gov.uk/).\
  Source: Office for National Statistics licensed under the Open Government Licence v.3.0.\
  Contains OS data © Crown copyright and database right 2022, 2025.
- **Postcode lookup:** Postcode to OA (2021) to LSOA to MSOA to LAD (May 2026) Best Fit Lookup in the UK, from the ONS Open Geography Portal.\
  Contains OS data © Crown copyright and database right 2026.\
  Contains Royal Mail data © Royal Mail copyright and database right 2026.\
  Source: Office for National Statistics licensed under the Open Government Licence v.3.0.
- **Deprivation:** the [English Indices of Deprivation 2025](https://www.gov.uk/government/statistics/english-indices-of-deprivation-2025), File 7, from the Ministry of Housing, Communities and Local Government. Each MSOA's score is the population-weighted mean of its LSOAs' scores, calculated by `bcviz`.\
  Contains public sector information licensed under the Open Government Licence v3.0.

## Licence

`bcviz` is licensed under the GNU General Public License v3.0; see [LICENSE](LICENSE).
