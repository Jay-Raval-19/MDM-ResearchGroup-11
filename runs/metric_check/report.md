# Stage 0 metric check · 2026-11-23

2000 synthetic mixed-pixel patches (4x4, seed 0); provisional thresholds {'direction': 0.9, 'ratio_residual': 0.05, 'margin': 0.1, 'magnitude': 0.1}.

**11/12 functions classified correctly.**

| Function | Expected | Verdict | Direction | Margin [95% CI] | Ratio residual | All-band S | Own-pair S | Pass |
|---|---|---|---|---|---|---|---|---|
| NDVI (patch mean) | ratio:ND(nir,red) | ratio-type ND(nir,red) [NDVI family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| NDVI (of mean spectrum) | ratio:ND(nir,red) | ratio-type ND(nir,red) [NDVI family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| Simple ratio NIR/Red | ratio:ND(nir,red) | ratio-type ND(nir,red) [NDVI family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| NDWI | ratio:ND(green,nir) | ratio-type ND(green,nir) [NDWI family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| NDMI | ratio:ND(nir,swir1) | ratio-type ND(nir,swir1) [NDMI family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| NBR | ratio:ND(nir,swir2) | ratio-type ND(nir,swir2) [NBR family] | 1.000 | 0.293 [0.293, 0.293] | 0.000 | 1.000 | 1.000 | yes |
| NIR - Red | not-ratio | band(nir) | 0.963 | 0.093 [0.079, 0.105] | 0.565 | 0.345 | nan | yes |
| NIR alone | band(nir) | band(nir) | 1.000 | 0.293 [0.293, 0.293] | 1.000 | 0.000 | nan | yes |
| Brightness | broadband | broadband | 1.000 | 0.320 [0.313, 0.326] | 1.000 | -1.100 | nan | yes |
| SAVI | not-ratio | near-ratio: fails ratio residual (not ratio-type) | 0.931 | 0.014 [0.002, 0.031] | 0.394 | 0.510 | 0.450 | yes |
| EVI | not-ratio | near-ratio: fails ratio residual (not ratio-type) | 0.947 | 0.086 [0.076, 0.101] | 0.369 | 0.454 | 0.561 | yes |
| NDVI + 0.1*NIR | not-ratio | ratio-type ND(nir,red) [NDVI family] | 1.000 | 0.272 [0.271, 0.272] | 0.030 | 0.956 | 0.939 | NO |

## Detection limit for an NIR leak (NDVI + eps*NIR)

| eps | Ratio residual | Cosine to NDVI template |
|---|---|---|
| 0.0 | 0.0000 | 1.0000 |
| 0.002 | 0.0006 | 1.0000 |
| 0.005 | 0.0015 | 1.0000 |
| 0.01 | 0.0030 | 1.0000 |
| 0.02 | 0.0061 | 1.0000 |
| 0.05 | 0.0150 | 0.9999 |
| 0.1 | 0.0296 | 0.9996 |
| 0.2 | 0.0574 | 0.9984 |

Smallest leak caught at ratio-residual threshold 0.05: **eps = 0.2**.

## Aggregation on mixed patches

|mean(pixel NDVI) - NDVI(mean spectrum)|: median 0.0301, max 0.3033. Both are expected in the same ratio class.
