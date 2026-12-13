# Lunar SAR-to-optical image translation

SAR-to-Optical Image Translation for Permanently Shadowed Region Exploration and its Application

Inference-only PyTorch release for Lunar SAR-to-optical image translation.

This repository is trimmed to a single public demo pipeline:

`raw SAR .mat -> Preprocess.m -> SAR .png -> infer_BigRS.py -> optical output`


## Citation

If you use this repository, checkpoint, demo pipeline, or generated results in your research, please cite the following paper:
https://www.sciencedirect.com/science/article/pii/S0019103526002447
```text
Xia, T.; Liu, N.; Zheng, Y.; Jin, Y.-Q. LunarS2O: SAR-to-optical image translation for permanently shadowed region exploration and its application. Icarus 2026, 117178, doi:https://doi.org/10.1016/j.icarus.2026.117178.
```

## Repository contents

- `infer_BigRS.py`: tiled inference script
- `models/LunarS2OUNet.py`: inference network used in this release
- `models/blocks/conv_blocks.py`: shared convolution block used by the network
- `ckpt/CKPTv1.pth`: default checkpoint
- `data/Example input images/Preprocess.m`: converts one example raw SAR group from `.mat` to `.png`
- `data/Example input images/v1/`: public example raw SAR group and preprocessed PNGs
- `data/Example output images/`: generated optical outputs for the public example

## Environment

```bash
pip install -r requirements.txt
```
Tested inference environment: Python 3.8.19 in the local `pycnn` Conda environment.

## Demo pipeline

1. Preprocess the raw SAR `.mat` files in MATLAB:

```matlab
cd('data/Example input images')
Preprocess
```

By default, `Preprocess.m` converts the `v2/` group. If needed, edit `groupName` in the script.

2. Run inference:

```bash
python infer_BigRS.py --input "data/Example input images/v2" --output "data/Example output images/v2"
```

## Notes

- Input images are expected to be SAR images，with size at or above 600×600 pixel.
- Output images are saved as `{input_name}_rgb.{ext}`.
- This repository does not include training code.

## Data sources

We obtained the Mini-RF, LROC, and ShadowCam data through the [Lunar Orbital Data Explorer (ODE)](https://ode.rsl.wustl.edu/moon/mapsearch), operated by the [NASA Planetary Data System (PDS) Geosciences Node](https://pds-geosciences.wustl.edu/) at Washington University in St. Louis. We obtained the Kaguya data from the [Data Archives and Transmission System (DARTS)](https://darts.isas.jaxa.jp/en/missions/kaguya) at the Institute of Space and Astronautical Science (ISAS), Japan Aerospace Exploration Agency (JAXA).

| Data product | Mission and institutions | Use in the study |
| --- | --- | --- |
| [Mini-RF Stokes S1](https://pds-geosciences.wustl.edu/missions/lro/mrf.htm) | NASA Lunar Reconnaissance Orbiter (LRO), Johns Hopkins University Applied Physics Laboratory | SAR input for training and inference |
| [LROC Narrow Angle Camera (NAC) mosaics](https://ode.rsl.wustl.edu/moon/mapsearch) | NASA LRO, Arizona State University | Optical observations for training and evaluation |
| [LROC NAC digital terrain maps (SDNDTM)](https://ode.rsl.wustl.edu/moon/pagehelp/Content/Missions_Instruments/LRO/LROC/SDR/SDNDTM.htm) | NASA LRO, LROC team | Image registration and optical simulation |
| [Lunar Orbiter Laser Altimeter (LOLA) elevation models](https://pds-geosciences.wustl.edu/missions/lro/lola.htm) | NASA LRO, Goddard Space Flight Center | Elevation reference for terrain modeling |
| [Kaguya (SELENE) Multiband Imager](https://darts.isas.jaxa.jp/en/missions/kaguya) | ISAS/JAXA | Surface reflectance for optical simulation |
| [ShadowCam](https://ode.rsl.wustl.edu/moon/mapsearch) | NASA instrument aboard Danuri, operated by the Korea Aerospace Research Institute (KARI) | Comparison with optical observations in permanently shadowed regions |

Table 1 of our paper also credits the [U.S. Geological Survey (USGS)](https://www.usgs.gov/centers/astrogeology-science-center/data) as a source for the Mini-RF, LROC, and ShadowCam products.

The eight SAR examples in this repository come from Mini-RF product `LSZ_04868_2S1_OKU_83N026_V1`, available in the [NASA PDS archive](https://pds-geosciences.wustl.edu/lro/lro-l-mrflro-4-cdr-v1/lromrf_0003/data/sar/04800_04899/level2/).

## Cite

If you use LunarS2O, the pretrained weights, or the generated images in your research, please cite our paper in *Icarus*.

Xia, T., Liu, N., Zheng, Y., & Jin, Y.-Q. (2026). LunarS2O: SAR-to-optical image translation for permanently shadowed region exploration and its application. *Icarus, 457*, 117178. [https://doi.org/10.1016/j.icarus.2026.117178](https://doi.org/10.1016/j.icarus.2026.117178)

**BibTeX**

```bibtex
@article{Xia2026LunarS2O,
  author  = {Xia, Tong and Liu, Niutao and Zheng, Yi and Jin, Ya-Qiu},
  title   = {{LunarS2O}: {SAR}-to-optical image translation for permanently shadowed region exploration and its application},
  journal = {Icarus},
  volume  = {457},
  pages   = {117178},
  year    = {2026},
  doi     = {10.1016/j.icarus.2026.117178},
  url     = {https://doi.org/10.1016/j.icarus.2026.117178}
}
```
