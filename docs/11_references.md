<div dir="ltr">

# Key methodological references

Sources underlying the documentation, organized by subject. See the thesis bibliography for the full list.

- ✅ = Citation details confirmed in the researcher's records (check page numbers against the original before quoting).
- ⚠️ = verify details (number, or DOI, or citation format) against the source before publication.

## Data and platform

| Reference | Use | Validation |
|---|---|---|
| Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, 202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031 | Processing platform | ✅ |
| Crawford, C. J., et al. (2023). The 50-year Landsat collection 2 archive. *Science of Remote Sensing, 8*, 100103. https://doi.org/10.1016/j.srs.2023.100103 | products Landsat Collection 2 Level 2 conversion coefficients | ⚠️ |
| Farr, T. G., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics, 45*(2), RG2004. https://doi.org/10.1029/2005RG000183 | Elevation model SRTM | ✅ |
| Pesaresi, M., & Politis, P. (2023). *GHS-BUILT-S R2023A – GHS built-up surface grid, derived from Sentinel2 composite and Landsat, multitemporal (1975–2030)*. European Commission, Joint Research Centre. | Training seeds from GHSL | ⚠️ |
| Yamazaki, D., Ikeshima, D., Sosa, J., Bates, P. D., Allen, G. H., & Pavelsky, T. M. (2019). MERIT Hydro: A high-resolution global hydrography map based on latest topography dataset. *Water Resources Research, 55*(6), 5053–5073. https://doi.org/10.1029/2019WR024873 | Wadi corridors (contributing area) | ✅ |
| Nobre, A. D., et al. (2011). Height Above the Nearest Drainage – a hydrologically relevant new terrain model. *Journal of Hydrology, 404*(1–2), 13–29. https://doi.org/10.1016/j.jhydrol.2011.03.051 | index HAND for flood buffers | ✅ |

## Spectral indices and classification

| Reference | Use | Validation |
|---|---|---|
| Rouse, J. W., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. *NASA Special Publication, 351*, 309–317. | NDVI | ✅ |
| Zha, Y., Gao, J., & Ni, S. (2003). Use of normalized difference built-up index in automatically mapping urban areas from TM imagery. *International Journal of Remote Sensing, 24*(3), 583–594. https://doi.org/10.1080/01431160304987 | NDBI | ✅ |
| Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing, 27*(14), 3025–3033. https://doi.org/10.1080/01431160600589179 | MNDWI | ✅ |
| Rikimaru, A., Roy, P. S., & Miyatake, S. (2002). Tropical forest cover density mapping. *Tropical Ecology, 43*(1), 39–47. | BSI | ⚠️ |
| Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics, 9*(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076 | Seed threshold for GHSL | ✅ |
| Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324 | Random forests and permutation importance | ✅ |
| Belgiu, M., & Drăguţ, L. (2016). Random forest in remote sensing: A review of applications and future directions. *ISPRS Journal of Photogrammetry and Remote Sensing, 114*, 24–31. https://doi.org/10.1016/j.isprsjprs.2016.01.011 | Random forests in remote sensing | ✅ |
| Mellor, A., Boukir, S., Haywood, A., & Jones, S. (2015). Exploring issues of training data imbalance and mislabelling on random forest performance for large area land cover classification using the ensemble margin. *ISPRS Journal of Photogrammetry and Remote Sensing, 105*, 155–168. https://doi.org/10.1016/j.isprsjprs.2015.03.014 | Class balancing and blind review | ✅ |
| Stehman, S. V., & Wickham, J. D. (2011). Pixels, blocks of pixels, and polygons: Choosing a spatial unit for thematic accuracy assessment. *Remote Sensing of Environment, 115*(12), 3044–3055. https://doi.org/10.1016/j.rse.2011.06.007 | Majority rule and assessment unit | ✅ |
| Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. | library scikit-learn | ⚠️ |

## Validation and accuracy assessment

| Reference | Use | Validation |
|---|---|---|
| Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881 | Block spatial validation | ✅ |
| Ploton, P., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications, 11*, 4540. https://doi.org/10.1038/s41467-020-18321-y | Spatial validation | ✅ |
| Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment, 148*, 42–57. https://doi.org/10.1016/j.rse.2014.02.015 | Independent assessment and error-adjusted areas | ✅ |
| Pontius, R. G., Jr., & Millones, M. (2011). Death to Kappa: Birth of quantity disagreement and allocation disagreement for accuracy assessment. *International Journal of Remote Sensing, 32*(15), 4407–4429. https://doi.org/10.1080/01431161.2011.552923 | Quantity and allocation disagreement | ✅ |
| Foody, G. M. (2020). Explaining the unsuitability of the kappa coefficient in the assessment and comparison of the accuracy of thematic maps obtained by image classification. *Remote Sensing of Environment, 239*, 111630. https://doi.org/10.1016/j.rse.2019.111630 | Limitations of Kappa | ✅ |

## Growth modeling and validation

| Reference | Use | Validation |
|---|---|---|
| Kamusoko, C., & Gamba, J. (2015). Simulating urban growth using a Random Forest–Cellular Automata (RF-CA) model. *ISPRS International Journal of Geo-Information, 4*(2), 447–470. https://doi.org/10.3390/ijgi4020447 | Hybrid model RF–CA | ✅ |
| White, R., & Engelen, G. (1993). Cellular automata and fractal urban form: A cellular modelling approach to the evolution of urban land-use patterns. *Environment and Planning A, 25*(8), 1175–1199. https://doi.org/10.1068/a251175 | Stochastic term in cellular automata | ✅ |
| Santé, I., García, A. M., Miranda, D., & Crecente, R. (2010). Cellular automata models for the simulation of real-world urban processes: A review and analysis. *Landscape and Urban Planning, 96*(2), 108–122. https://doi.org/10.1016/j.landurbplan.2010.03.001 | Cellular automata design | ✅ |
| Aburas, M. M., Ho, Y. M., Ramli, M. F., & Ash'aari, Z. H. (2016). The simulation and prediction of spatio-temporal urban growth trends using cellular automata models: A review. *International Journal of Applied Earth Observation and Geoinformation, 52*, 380–389. https://doi.org/10.1016/j.jag.2016.07.007 | Growth drivers | ✅ |
| Liu, X., et al. (2017). A future land use simulation model (FLUS) for simulating multiple land use scenarios by coupling human and natural effects. *Landscape and Urban Planning, 168*, 94–116. https://doi.org/10.1016/j.landurbplan.2017.09.019 | Future scenarios | ✅ |
| Wilson, E. H., Hurd, J. D., Civco, D. L., Prisloe, M. P., & Arnold, C. (2003). Development of a geospatial model to quantify, describe and map urban growth. *Remote Sensing of Environment, 86*(3), 275–285. https://doi.org/10.1016/S0034-4257(03)00074-9 | Contiguous and leapfrog growth | ✅ |
| Pontius, R. G., Jr., Huffaker, D., & Denman, K. (2004). Useful techniques of validation for spatially explicit land-change models. *Ecological Modelling, 179*(4), 445–461. https://doi.org/10.1016/j.ecolmodel.2004.05.010 | Multiresolution agreement and resolution of agreement | ✅ |
| Pontius, R. G., Jr., et al. (2008). Comparing the input, output, and validation maps for several models of land change. *The Annals of Regional Science, 42*(1), 11–37. https://doi.org/10.1007/s00168-007-0138-2 | index FoM | ✅ (verify values of FoM against the original paper's table before quoting) |
| Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804 | Data leakage prevention | ✅ |
| De Reu, J., et al. (2013). Application of the topographic position index to heterogeneous landscapes. *Geomorphology, 186*, 39–49. https://doi.org/10.1016/j.geomorph.2012.12.015 | driver TPI (Step 63) | ✅ |
| Snyder, J. P. (1987). *Map projections: A working manual* (USGS Professional Paper 1395). https://doi.org/10.3133/pp1395 | transform UTM inverse transform for geological map transfer (63a) | ✅ |
| Bisong, E. (2019). *Building machine learning and deep learning models on Google Cloud Platform*. Apress. https://doi.org/10.1007/978-1-4842-4470-8 | environment Google Colab | ✅ |

## Legislation

| Reference | Use | Validation |
|---|---|---|
| Egyptian Environmental Law No. 4 for the year 1994, Article 73, as amended (Law No. 9 for the year 2009) | coastal setback 200 m in planned growth scenario | ⚠️ (verify article number and wording after amendments) |

</div>
