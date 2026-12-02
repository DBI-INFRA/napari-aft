# napari-aft

[![PyPI](https://img.shields.io/pypi/v/napari-aft.svg)](https://pypi.org/project/napari-aft)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-aft)](https://napari-hub.org/plugins/napari-aft)
[![License](https://img.shields.io/pypi/l/napari-aft.svg)](https://github.com/DBI-INFRA/napari-aft/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24690093.svg)](https://doi.org/10.5281/zenodo.24690093)

napari-aft measures how well fibers are aligned in microscopy images. It brings
**AFT (Alignment by Fourier Transform)**
([Marcotti et al., 2021](https://doi.org/10.3389/fcomp.2021.745831)) to
[napari](https://napari.org).

AFT splits the image into small overlapping windows and finds the main fiber direction in each
one. It then compares each window with its neighbors. This allows it to measure
the **order parameter**, which describes how much neighboring windows agree on alignment.
When fibers point in random directions, it is 0 and it is 1 when they all point
the same way. napari-aft allows measuring this either per cell or for a whole
image.

<p align="center">
  <img src="https://raw.githubusercontent.com/DBI-INFRA/napari-aft/main/docs/img/overview.png" alt="napari-aft on an actin-stained fibroblast" width="800"/>
</p>

## What it does
napari-aft allows you to:

- Detect the **fiber direction per window**
- Measure the **order parameter per cell** or the whole image
- Perform **parameter searches** to understand how sensitive your measurements
  are to parameters
- Run in **batch mode**

<p align="center">
  <img src="https://raw.githubusercontent.com/DBI-INFRA/napari-aft/main/docs/img/scan.png" alt="Parameter search" width="800"/>
</p>

## How AFT works

https://github.com/user-attachments/assets/18694994-a0a4-4eba-b24c-3f96c2be4a00

## Installation

napari-aft needs Python 3.11 or later. If you already have napari installed,
install the plugin using:

```bash
pip install napari-aft
```

If you don't yet have napari installed, or if you also want to use
[Cellpose-SAM](https://github.com/DBI-INFRA/napari-cellposesam) for
segmentation, use:

```bash
# Also install napari:
pip install "napari-aft[all]"

# If you want to use Cellpose-SAM for segmentation:
pip install "napari-aft[cellpose]"
```

If you installed napari with conda (for example
`conda install -c conda-forge napari pyqt`), use `pip install napari-aft` without `[all]`.
The `[all]` extra adds a second copy of Qt from pip, and napari then fails to start.

## Quick start

1. Start napari and open *File > Open Sample > napari-aft > Actin-stained fibroblast*.
2. Open *Plugins > AFT (napari-aft)*.
3. Tick **Live preview** and play with the parameters to see their effect.
4. Once happy, click **Run AFT**.
5. To see the effect of parameters on the result more systematically, open the *Parameter search* tab and click **Scan** to compare window sizes.

To analyze your own images, open them in napari and pick them under *Input*.

https://github.com/user-attachments/assets/9ac05d2c-26f2-4968-a08d-7a6029490a99

## Documentation

For more detailed documentation, please refer to the [user guide](https://github.com/DBI-INFRA/napari-aft/blob/main/docs/usage.md).

## Citation

If you use napari-aft, please cite the software
([doi:10.5281/zenodo.24690093](https://doi.org/10.5281/zenodo.24690093)) and the AFT paper:

> Marcotti S, Belo de Freitas D, Troughton LD, Kenny FN, Shaw TJ, Stramer BM, Oakes PW (2021).
> *A Workflow for Rapid Unbiased Quantification of Fibrillar Feature Alignment in Biological Images.*
> Front. Comput. Sci. 3:745831. doi:10.3389/fcomp.2021.745831

The periodic plus smooth decomposition is from Moisan L. (2011), *Periodic plus smooth image
decomposition*, J Math Imaging Vis 39:161–179.

## License

See `LICENSE`. napari-aft re-implements AFT from
[OakesLab/AFT-Alignment_by_Fourier_Transform](https://github.com/OakesLab/AFT-Alignment_by_Fourier_Transform)
(MIT, Copyright (c) 2024 OakesLab).

Sample images were taken from the AFT paper's
[supplementary data](https://doi.org/10.6084/m9.figshare.15326472) (Marcotti et al., 2021),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
