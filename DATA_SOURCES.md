# Observation and ancillary data sources

Exact input export IDs, collection versions, classifier thresholds, date filters, processing masks, grid and nodata metadata require confirmation.

| Data family | Role | Provider / source |
|---|---|---|
| Landsat optical imagery, 30 m archived snow-candidate flags | QA-filtered optical fraction and observation correction | USGS Landsat: https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands |
| Sentinel-2 optical, 20 m archived snow-candidate flags | QA-filtered optical fractions and correction | ESA/Copernicus Data Space: https://dataspace.copernicus.eu/ |
| MODIS MOD10A1 / MYD10A1 | Terra/Aqua snow-index predictor at native 500 m footprints | NASA NSIDC DAAC: https://nsidc.org/data/mod10a1/versions/61 (product family; actual archive version to confirm) |
| MODIS MOD11A1 / MYD11A1 | Terra/Aqua daily day/night surface-temperature predictor at native 1 km footprints | NASA Earthdata: https://www.earthdata.nasa.gov/ |
| ERA5-family hourly meteorology | Daily weather and snow-balance forcing; exact ERA5 versus ERA5-Land archive/export identification pending | Copernicus Climate Data Store: https://cds.climate.copernicus.eu/ ; ERA5 https://doi.org/10.1002/qj.3803 ; ERA5-Land https://doi.org/10.5194/essd-13-4349-2021 |
| GHSL built-up surface and height | Built-up fraction (2015/2020 epochs; 2020 for multiwinter maps), building context | European Commission JRC: https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA ; https://doi.org/10.2905/85005901-3A49-48DD-9D19-6261354F56FE |
| WorldCover 2020/2021 | Land mask and cover fractions | ESA WorldCover: https://esa-worldcover.org/ |
| Copernicus GLO-30 DSM | Elevation/slope controls; surface model rather than bare-earth topography | Copernicus Data Space: https://dataspace.copernicus.eu/ |
| Summer Sentinel-2 NDVI | Vegetation contextual control | Copernicus Data Space: https://dataspace.copernicus.eu/ |
| VIIRS summer radiance | Archive integrity audit, not a selected recurrent predictor | Earth Observation Group, VIIRS night lights; product ID/version to confirm |
| GHCN-Daily (SNWD) | Candidate station snow depth, provisional diagnostic only | NOAA NCEI: https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt ; https://doi.org/10.1175/JTECH-D-11-00103.1 |

No passive microwave product is designated independent ground truth. Exact original collection identifiers and snow-candidate thresholds must be recovered before writing a raw-input download/export script for this study; a new download recipe would not necessarily reproduce the archived inputs.
