# Material property sources

Property curves live in [`materials.json`](../materials.json) as temperature samples `T` (°C) with density `rho`
(kg/m³), specific heat `cp` (J/kg·K) and either conductivity `k` (W/m·K) or diffusivity `alpha` (m²/s).
The solver interpolates linearly between samples and holds the end values outside the tabulated range.

| Catalogue key | Role in the model | Source |
| --- | --- | --- |
| `geopolymer` | Cured storage block | Giannopoulou et al. (2025); cross-checked against Rahjoo et al. (2022) |
| `geopolymer_uncured` | Separator layers between blocks | As `geopolymer`, with slightly higher conductivity for the uncured state |
| `nichrome` | Heater rod (80/20 NiCr) | MatWeb (2024); ASM International (1990) |
| `brick_powder` | Heater bedding / contact filler | Fired-clay values from Çengel and Ghajar (2015), conductivity scaled to emulate a powder bed |
| `silica_blanket` | Ceramic-fibre blanket insulation | Morgan Thermal Ceramics (2010); RS Components calcium–magnesium silicate sheet datasheet |
| `rockwool`, `knauf_fkds_50mm` | Rock mineral-wool insulation | Knauf Insulation (2018) |
| `fibran_geo_b_570_ym` | Stone-wool board insulation | FIBRAN S.A. (2024): λ_D = 0.033 W/m·K, c = 1.03 kJ/kg·K |
| `stainless_steel` | Helical pipe in the pilot geometry | Incropera et al. (2007) |
| `air_gap` | Thin low-k layers emulating imperfect block contact | Air properties, Incropera et al. (2007) |

The FIBRAN datasheet does not report density; a representative 70 kg/m³ is used for both mineral-wool boards.

## References

- ASM International (1990). *ASM Handbook, Vol. 2: Properties and Selection: Nonferrous Alloys and
  Special-Purpose Materials*. Materials Park, OH: ASM International.
- Çengel, Y.A. and Ghajar, A.J. (2015). *Heat and Mass Transfer: Fundamentals and Applications*. 5th edn.
  McGraw-Hill Education.
- FIBRAN S.A. (2024). *FIBRANgeo B-570-YM: Technical Data Sheet*. https://www.fibran.gr
- Giannopoulou, I., Georgiou, L., Oikonomopoulou, K., Spanou, M., Michaelides, A. and Nicolaides, D. (2025).
  Study on the Design and Development of Advanced Inorganic Polymers for Thermal Energy Storage (TES) Systems.
  *Energies*, 18(12), 3107. https://doi.org/10.3390/en18123107
- Incropera, F.P., DeWitt, D.P., Bergman, T.L. and Lavine, A.S. (2007). *Fundamentals of Heat and Mass
  Transfer*. 6th edn. John Wiley & Sons.
- Kamseu, E. et al. (2012). Insulating behavior of metakaolin-based geopolymer materials assessed with heat flux
  meter and laser flash techniques. *Journal of Thermal Analysis and Calorimetry*, 108(3), 1189–1199.
- Knauf Insulation (2018). *Environmental Product Declaration: DP7–DP8 Multipurpose Rock Mineral Wool*.
  EPD-KNI-20170218-CBD1-EN, Institut Bauen und Umwelt e.V. https://epd-online.com
- MatWeb (2024). *Nichrome 80 (NiCr 80/20) Alloy*. MatWeb Material Property Data. https://www.matweb.com
- Morgan Thermal Ceramics (2010). *Kaowool Insulating Blanket*. Product datasheet.
- Rahjoo, M., Goracci, G., Martauz, P., Rojas, E. and Dolado, J.S. (2022). Geopolymer Concrete Performance Study
  for High-Temperature Thermal Energy Storage (TES) Applications. *Sustainability*, 14(3), 1937.
  https://doi.org/10.3390/su14031937
- RS Components. *Flame Retardant Calcium-Magnesium Silicate Thermal Insulation Sheet*, RS Stock No. 724-8912.
  Product datasheet.

## Background: thermal contact resistance

Joints between blocks, bedding and heater are modelled with explicit low-conductivity layers rather than an
interface conductance. The governing ideas (porous-to-solid contact, constriction resistance, effect of
interfacial pressure and filler) follow Incropera et al. (2007, ch. 3); Kamseu et al. (2012) report the heat-flow
behaviour of porous geopolymers used to bound the bedding and gap conductivities.
