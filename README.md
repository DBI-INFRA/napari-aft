# napari-aft

napari-aft measures how well fibres are aligned in microscopy images. It brings
**AFT (Alignment by Fourier Transform)**
([Marcotti et al., 2021](https://doi.org/10.3389/fcomp.2021.745831)) to
[napari](https://napari.org).

AFT splits the image into small overlapping windows and finds the main fibre direction in each
one. It then compares each window with its neighbours. This allows it to measure
the **order parameter**, which describes how much neighbouring windows agree on alignment.
When fibres point in random directions, it is 0 and it is 1 when they all point
the same way. napari-aft allows measuring this either per cell or for a whole
image.

<p align="center">
  <img src="docs/img/overview.png" alt="napari-aft on an actin-stained fibroblast" width="800"/>
</p>

## What it does
napari-aft allows you to:

- Detect the **fibre direction per window**
- Measure the **order parameter per cell** or the whole image
- Perform **parameter searches** to understand how sensitive your measurements
  are to parameters
- Run in **batch mode**

<p align="center">
  <img src="docs/img/scan.png" alt="Parameter search" width="800"/>
</p>

## How AFT works

This video shows how AFT gets from one image window to the order parameter.

https://github.com/user-attachments/assets/30fa44fe-e613-4e01-b8e8-d4892c60bb7b

## Installation

napari-aft needs Python 3.11 or later. If you already have napari installed,
install the plugin using:

```bash
pip install git+https://github.com/DBI-INFRA/napari-aft
```

If you don't yet have napari installed, or if you also want to use
[Cellpose-SAM](https://github.com/DBI-INFRA/napari-cellposesam) for
segmentation, use:

```bash
# Also install napari:
pip install "napari-aft[all] @ git+https://github.com/DBI-INFRA/napari-aft"

# If you want to use Cellpose-SAM for segmentation:
pip install "napari-aft[cellpose] @ git+https://github.com/DBI-INFRA/napari-aft"
```

## Quick start

1. Start napari and open *File > Open Sample > napari-aft > Actin-stained fibroblast*.
2. Open *Plugins > AFT (napari-aft)*.
3. Tick **Live preview** and play with the parameters to see their effect.
4. Once happy, click **Run AFT**.
5. To see the effect of parameters on the result more systematically, open the *Parameter search* tab and click **Scan** to compare window sizes.

To analyse your own images, open them in napari and pick them under *Input*.

## Documentation

For more detailed documentation, please refer to the [user guide](docs/usage.md).

## Citation

If you use napari-aft, please cite the AFT paper:

> Marcotti S, Belo de Freitas D, Troughton LD, Kenny FN, Shaw TJ, Stramer BM, Oakes PW (2021).
> *A Workflow for Rapid Unbiased Quantification of Fibrillar Feature Alignment in Biological Images.*
> Front. Comput. Sci. 3:745831. doi:10.3389/fcomp.2021.745831

The periodic plus smooth decomposition is from Moisan L. (2011), *Periodic plus smooth image
decomposition*, J Math Imaging Vis 39:161–179.

## Licence

See `LICENSE`. napari-aft re-implements the AFT maths of
[OakesLab/AFT-Alignment_by_Fourier_Transform](https://github.com/OakesLab/AFT-Alignment_by_Fourier_Transform)
(MIT, Copyright (c) 2024 OakesLab).

The fibroblast sample, the screenshots and the images in the video come from the AFT paper's
[supplementary data](https://doi.org/10.6084/m9.figshare.15326472) (Marcotti et al., 2021),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
