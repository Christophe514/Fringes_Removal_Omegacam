# OmegaCAM Fringe Removal

This project selects OmegaCAM observations, removes fringe
patterns from OmegaCAM MEF/FITS images, and evaluates the residual contrast.

## Scripts

- `data_distribution.py`: Load metadata, and plot feature distributions.
- `get_batch.py`: Select data products from ECSV metadata and export them to a batch ECSV file.
- `remove_fringes.py`: Apply a master fringe map to calibrated OmegaCAM images.
- `evaluate_fringe_removal.py`: Measure control-pair contrast before and after defringing and generate diagnostic plots.

## Installation

The project uses Python 3.14.8.

Use an environment containing the packages in `requirements.txt`, for example:

```powershell
python -m pip install -r requirements.txt
```

Run commands from the project directory unless absolute paths are used.

## Data Layout

```text
data/
  metadata/
  calibrated/
  fringe_map/
  batches/
  defringed/
  evaluation/
```

Typical input and output locations are:

- Metadata: `data/metadata/<dataset>/`
- Calibrated images: `data/calibrated/<batch>/`
- Master fringe map: `data/fringe_map/<filename>.fits`
- Selected batches: `data/batches/<filename>.ecsv`
- Defringed images: `data/defringed/<batch>/`
- Evaluation plots and JSON caches: `data/evaluation/<batch>/`

## 1. Explore Metadata

`data_distribution.py` loads one or more ECSV files or folders and plots
requested columns.

Use `--feature` to choose which features to plot. Use `--fix` to add constraints
that filter the rows before plotting. Multiple `--fix` conditions are combined
with AND.

List the available columns:

```powershell
python data_distribution.py -d omegacam_i-sdss_2011-2019 --list-cols
```

Relative `--data` paths are resolved under `data/metadata`. Absolute paths are
also accepted.

Plot a numeric feature:

```powershell
python data_distribution.py -d omegacam_i-sdss_2011-2019 `
  -f Airmass `
  --fix "Airmass < 1.5" `
  --no-show `
  -o plots/airmass.png
```

Available filter operators include `<`, `<=`, `>`, `>=`, `=`, `==`, `!=`,
`contains`, `not contains`, `is null`, and `is not null`. Chained intervals are
also supported, for example:

```text
1 < Airmass <= 2
```


The script can calculate these derived features:

- `Moon Center Altitude`
- `Moon Altitude`
- `Moon Illumination`
- `Star Density`

Example with Moon and star-density features:

```powershell
python data_distribution.py -d omegacam_i-sdss_2011-2019 `
  -f "Moon Altitude" "Star Density" `
  --fix "Moon Altitude < 0" `
  --fix "Star Density < 1" `
  --gaia-radius-arcmin 1.0 `
  --gaia-mag-limit 20 `
  --ncols 2 `
  --no-show `
  -o plots/moon_and_density.png
```

Star density uses Gaia DR4 through the ESA TAP service and falls back to the
ARI Gaia TAP mirror if the ESA request is unavailable.

Useful options:

```text
-d, --data             ECSV folder, file, or glob pattern
-f, --feature          Columns to plot
--fix                  Filter condition; may be repeated
--bins                 Histogram bin count
--parts                Equal-count interval count
--ncols                Number of histogram columns
-o, --output           Output image path
--no-show              Close the plot without opening a window
--list-cols            Print column names and data types
```

## 2. Create a Metadata Batch

`get_batch.py` loads metadata, applies filters, optionally save specified number of samples per month, and exports matching observations as ECSV.

```powershell
python get_batch.py `
  --metadata omegacam_i-sdss_2011-2019 `
  --fix "Airmass < 1.5" `
  --fix "Moon Altitude < 0" `
  --per-month 2 `
  --random-seed 42 `
  --output validation_batch.ecsv
```

Relative metadata and output paths are resolved under:

- Metadata: `data/metadata/<metadata>`
- Output: `data/batches/<output>`

The exported file is written to:

```text
data/batches/validation_batch.ecsv
```

Use `--per-month N` to select up to `N` random rows for each
`OBS START` year-month. `--random-seed` makes sampling reproducible.

## 3. Remove Fringes

`remove_fringes.py` processes every `*.fits.fz` file in a calibrated batch.

```powershell
python remove_fringes.py `
  -i moon-illu-high_airmass-low_KiDS `
  -m master_fringe_map_2011-2019_control_pairs.normalized_v3.fits `
  -b 5
```

Path resolution:

- `--input`: `data/calibrated/<input>/`
- `--fmap`: `data/fringe_map/<filename>`
- Output: `data/defringed/<input>/`

The script expects a 32-extension OmegaCAM MEF image and reads control-pair
coordinates from the fringe-map FITS headers. For each CCD, it calculates the
median scale factor from valid control pairs and writes:

```text
<original filename>.defringed.fits.fz
```

Set `--box` to `1` for direct pixel values or to a positive odd value such as
`3`, `5`, or `7` for median local-flux measurements.

## 4. Evaluate Defringing

`evaluate_fringe_removal.py` compares residual contrast with the original
fringe-map contrast for paired calibrated and defringed batches.

The output summary contains three plots:

- **Median contrast by CCD**: For each CCD extension, the top plot compares the median calibrated-frame contrast and median defringed residual contrast. The calibrated contrast is `D_calibrated(bright) - D_calibrated(dark)`, while the defringed residual contrast is `D_defringed(bright) - D_defringed(dark)`. This plot uses 25th-to-75th-percentile error bars for the median contrast across control pairs.
- **Median defringed contrast**: The middle plot shows the median residual contrast for each CCD. It includes an RMS value for the median residual contrast across CCDs. Values near zero indicate good fringe removal. Error bars are 95% bootstrap confidence intervals: the lower and upper bounds are calculated by repeatedly resampling the control-pair contrasts for each CCD and taking percentile intervals of the resulting median estimates.
- **Residual contrast versus fringe-map contrast**: The bottom plot compares each CCD's median fringe-map contrast `M(bright) - M(dark)` with its median defringed residual contrast `D(bright) - D(dark)`. Each label identifies the CCD extension and CCD ID. The fitted slope shows whether residual fringe contrast remains correlated with the original fringe-map contrast. The shaded confidence band is a 95% pointwise pairs-bootstrap confidence
band for the fitted line. The method repeatedly resamples the paired CCD observations, fits an ordinary least-squares line for each resample, and shows the percentile interval of fitted values at each x-position. It represents uncertainty in the fitted relationship.

```powershell
python evaluate_fringe_removal.py `
  -i moon-illu-high_airmass-low_KiDS `
  -m master_fringe_map_2011-2019_control_pairs.normalized_v3.fits `
  -b 5 `
  -o summary.png
```

Path resolution:

- `--input` selects the matching directories:
  `data/calibrated/<input>/` and `data/defringed/<input>/`.
- `--fmap` is resolved under `data/fringe_map/`.
- `--output` is saved under `data/evaluation/<input>/`.

Without `--output`, the summary plot is shown interactively.

Generate separate plots for every input image:

```powershell
python evaluate_fringe_removal.py `
  -i moon-illu-high_airmass-low_KiDS `
  -m master_fringe_map_2011-2019_control_pairs.normalized_v3.fits `
  --per-image `
  -o per_image_summary.png
```

Save control-pair measurements and per-CCD summaries:

```powershell
python evaluate_fringe_removal.py `
  -i moon-illu-high_airmass-low_KiDS `
  -m master_fringe_map_2011-2019_control_pairs.normalized_v3.fits `
  --save-data evaluation-data.json
```

Rebuild plots without reopening FITS images:

```powershell
python evaluate_fringe_removal.py `
  --load-data evaluation-data.json `
  -i moon-illu-high_airmass-low_KiDS `
  -o summary.png
```

`--save-data` and `--load-data` are mutually exclusive.

## Recommended Workflow

1. Use `data_distribution.py` to inspect metadata and derive selection features.
2. Use `get_batch.py` to create a filtered ECSV batch.
3. Place or identify the matching calibrated FITS files under
   `data/calibrated/<batch>/`.
4. Run `remove_fringes.py` with a master fringe map.
5. Run `evaluate_fringe_removal.py` to check residual contrast and produce plots.

## Notes

- OmegaCAM images are expected to contain 32 image extensions.
- Relative paths in this project are resolved from the project directory.
- Gaia star-density queries require network access.
- The evaluation JSON format is versioned and cache-compatible within this
  project.
