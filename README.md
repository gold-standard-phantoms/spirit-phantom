# Spirit Phantom library

Tools for analysing Gold Standard Phantoms (GSP) SPIRIT phantom data.

> [!NOTE]
> As with any QA tool, please validate results against your own reference before relying on them.

Typical use is a three-stage pipeline. Register the SPIRIT atlas to a high-resolution phantom scan. Transfer those labels onto a clinical image of interest. Then analyse using the atlas in that image's space.

```mermaid
flowchart LR
  atlas[SPIRIT atlas]
  hires[High-resolution phantom scan]
  registerCmd("register")
  transformed[Transformed atlas in high-res space]
  clinical[Clinical image of interest]
  transfer("map-mask")
  mapped[Atlas in clinical space]
  analyseCmd("analyse")

  atlas --> registerCmd
  hires --> registerCmd
  registerCmd --> transformed
  transformed --> transfer
  clinical --> transfer
  transfer --> mapped
  mapped --> analyseCmd
```

Skip `map-mask` when the clinical image is the registration target. `register` places the atlas on that grid, and `analyse vial-measurements` can use it directly. Use `analyse map-mask` when the scan of interest sits on another grid, such as a multi-echo series. `analyse eg-thermometry` maps the ethylene glycol vials onto that series and estimates their temperature.

## What you can do

- Register a scanner image and measure vials — `register`, `analyse vial-measurements`
- Transfer atlas labels onto another scan grid — `analyse map-mask`
- Measure NEMA wedge slice thickness — `register --analyse slice-thickness`, `analyse slice-thickness`; see [Interpreting outputs](docs/interpreting-outputs.md#slice-thickness)
- Estimate scanner geometric distortion at the SPIRIT fiducials — `register --analyse distortion`, `analyse distortion`; see [Scanner distortion](docs/scanner-distortion.md)
- Estimate ethylene glycol temperature from a multi-echo GRE series — `analyse eg-thermometry`; see [Interpreting outputs](docs/interpreting-outputs.md#ethylene-glycol-thermometry)
- Developer QC helpers — `developer dice`, `developer vials`; see [Developer tools](docs/developer-tools.md)

Commands, flags, and output paths are in [CLI usage](docs/cli.md). The matching Python functions are introduced under [Python API](#python-api).

## Installation

`spirit-phantom` supports Python 3.11–3.13. It is not published to a package index yet; install from GitHub with [uv](https://github.com/astral-sh/uv):

```bash
uv venv .venv --python=3.12
uv pip install 'git+https://github.com/gold-standard-phantoms/spirit-phantom'
```

## Command line

`spirit-phantom` is the command-line application. It has three groups:

- `register` — atlas-to-scanner registration
- `analyse` — `vial-measurements`, `slice-thickness`, `distortion`, `map-mask`, `eg-thermometry`
- `developer` — `dice` and `vials`; see [Developer tools](docs/developer-tools.md)

Every flag, combined workflow, and output path is documented in [CLI usage](docs/cli.md). That page is the command reference. `--help` prints the same options in the terminal:

```bash
uv run spirit-phantom --help
uv run spirit-phantom register --help
uv run spirit-phantom analyse --help
uv run spirit-phantom developer --help
```

Register the default SPIRIT atlas to a high-resolution scanner image, then measure vials and write checkerboard quality-control images:

```bash
uv run spirit-phantom register \
  path/to/scanner_image.nii.gz \
  --analyse vial-measurements \
  --generate-checkerboards
```

How to read the checkerboards, vial table, slice-thickness files, and thermometry figures: [Interpreting outputs](docs/interpreting-outputs.md).

## Python API

The same analyses are available as Python functions in the `spirit_phantom` package. Pass paths and settings as keyword arguments.

[Python API usage](docs/python-api.md) includes worked examples for the main workflows. One example is a vial-statistics table with and without erosion. The [API reference](docs/api/index.md) has the signature and docstring for every public function listed below. Serve that reference locally with `uv run mkdocs serve`, or open the hosted site under [Documentation](#documentation). The raw Markdown on GitHub does not include the generated docstrings.

### Package and commands

- `get_default_register_moving_image_path` — download and cache the default signal atlas
- `get_default_component_atlas_image_path` — download and cache the default component atlas
- `main` — start the command-line application (`spirit_phantom.main` and `spirit_phantom.cli.main`)

The Typer callables in `spirit_phantom.cli` are the same actions as the terminal commands. Their flags are in [CLI usage](docs/cli.md); their signatures are on the [CLI](docs/api/cli.md) reference page.

- `register`
- `analyse_vial_measurements`
- `analyse_map_mask`
- `analyse_eg_thermometry`
- `analyse_slice_thickness`
- `analyse_distortion`
- `developer_dice`
- `developer_vials`

`AnalysisMethod` and `ThermometryMethod` are the enums those commands accept.

### Registration

- `register_atlas` — rigid, then affine, then B-spline registration; returns `RegistrationResult`
- `run_registration_isolated` — the same registration in a child process, so the parent survives an elastix out-of-memory kill
- `compute_inverse_transform` — estimate the inverse of an elastix transform (`DisplacementMagnitudePenalty`)
- `ensure_inverse_transform` — reuse `Inverse_BSpline_Transform.txt`, or compute it when the file is missing
- `save_transform_parameter_file` — write an elastix parameter object, optionally chained to an initial transform
- `parameter_filename` — file name for a registration stage and parameter set
- `write_initial_flip_transform` — write the 180 ° Y rotation used when the phantom was scanned inverted
- `image_geometric_centre` — geometric centre of an ITK image, used by that flip

### Vial measurements

- `compute_vial_statistics_details` — mean intensity, standard deviation, and voxel count for vials A–V, with product code and description; returns `DetailedVialStatistic` rows
- `format_vial_statistics_details_table`, `print_vial_statistics_details_table`, `save_vial_statistics_details_table` — render that detailed table
- `format_vial_statistics_table`, `print_vial_statistics_table`, `save_vial_statistics_table` — render the shorter intensity table (label, mean, standard deviation, voxel count)
- `vial_id_for_segment_index` — vial letter for an atlas segment index
- `generate_dice_score_table` — per-vial Dice score between a manual segmentation and the atlas
- `generate_vial_segmentation_accuracy_table`, `format_vial_segmentation_accuracy_table` — per-vial overlap accuracy

`VialConfiguration` is the packaged description of one vial.

### Atlas transfer

- `coordinate_mapped_atlas_mask` — write every non-zero atlas label onto another scan (`analyse map-mask`)
- `default_mapped_atlas_mask_path` — default output path for that mask
- `nifti_path_stem` — NIfTI file stem with the compound suffix removed
- `transfer_atlas_labels_to_image_space` — in-memory nearest-neighbour transfer of labels onto a target grid
- `build_atlas_in_target_space` — the same transfer, always returning a 3-D array (`target_image.shape[:3]`)
- `save_labelled_mask_image` — write a labelled mask NIfTI

### Slice thickness

Slice thickness follows the wedge method of NEMA MS-5 2018. How to read the files and the acceptance checks: [Interpreting outputs](docs/interpreting-outputs.md#slice-thickness).

- `measure_slice_thickness_from_fixed_wedges` — both SPIRIT wedges from a registration (`analyse slice-thickness`); returns `WedgeThicknessResult`
- `map_wedge_corners_to_fixed_space` — wedge corners in scan space; returns `MappedWedgeCorners`
- `sample_rectangle_edge_response` — sample edge-response functions along a wedge rectangle
- `discard_wedge_edge_lines` — drop edge lines before the profile is built
- `build_wedge_profile_diagnostics`, `save_wedge_profile_diagnostics`, `save_wedge_profile_csv`, `save_wedge_profile_plot` — profile QC (`WedgeProfileDiagnostics`)
- `nema_slice_thickness` — thickness from an edge-response array you supply
- `calculate_slice_profile` — differentiate an edge response into a slice profile
- `full_width_half_maximum` — full width at half maximum of that profile
- `trilinear_sample` — sample a volume at continuous coordinates; the wedge profiles use this

Mean thickness across the two wedges, and the NEMA tilt check along y (MS-5 2018, Equation 6), are left to the caller of `nema_slice_thickness`.

### Scanner distortion

- `load_spirit_fiducials` — the 34 packaged SPIRIT fiducials (`Fiducial`)
- `evaluate_scanner_distortion` — distortion at those fiducials from the affine and B-spline stages, rigid pose excluded (`analyse distortion`); returns `DistortionResult`
- `build_affine_bspline_only_transform` — the transform chain with the rigid stage removed
- `compute_fiducial_distortions` — per-fiducial residual (`FiducialDistortion`)
- `summarise_distortions` — mean and maximum magnitude (`DistortionSummary`)
- `write_distortion_per_point_csv`, `write_distortion_summary_csv` — write those tables

Method and open doubts: [Scanner distortion](docs/scanner-distortion.md).

### Ethylene glycol thermometry

- `coordinate_ethylene_glycol_thermometry` — temperature in vials U and V from one or more multi-echo GRE series (`analyse eg-thermometry`); takes `EchoTrain` values and returns `EthyleneGlycolThermometryResult` (`VialTemperature` per vial)
- `coordinate_ethylene_glycol_vial_segmentation` — map labels 21 and 22, dilate, and keep voxels whose echo train exceeds a sum-of-absolute-differences (SAD) threshold
- `load_echo_times_seconds` — read a qmri echo-time file (seconds, one value per echo)
- `format_ethylene_glycol_temperature_table` — text table of vial temperatures
- `dilate_segmentation_mask` — dilate a binary mask by a number of iterations
- `binary_dilation_connectivity_one` — NumPy dilation using the centre voxel and its axis neighbours; `dilate_segmentation_mask` calls this

`ThermometryPackage` carries the segmentation, echo trains, and field strength passed to qmri.

### Checkerboards and points

- `visualise_checkerboard` — checkerboard PNGs on chosen axial slices
- `visualise_checkerboard_tranformix` — the same overlays, on axial slices taken from fiducial centres in a points file
- `load_points`, `save_points` — read and write elastix/transformix point files
- `parse_transformix_output` — read the points transformix writes
- `transform_points_with_transformix` — apply a transform to a point set
- `invert_points_through_transformix` — map atlas (moving) points into scan (fixed) space; `InversionMethod` selects elastix inversion or Picard iteration
- `nifti_world_to_itk_physical`, `itk_physical_to_nifti_world` — convert between NIfTI world and ITK physical coordinates

### Progress

- `format_duration` — render an elapsed time for the stage banners
- `print_cli_stage`, `print_cli_stage_done` — numbered stage lines with elapsed time
- `capture_logs_to_file` — copy library logs into a file for the duration of a block

## Documentation

Narrative guides are ordinary Markdown and can be read on GitHub:

- [CLI usage](docs/cli.md) — command reference
- [Python API usage](docs/python-api.md) — worked examples
- [API reference](docs/api/index.md) — signatures and docstrings (MkDocs or the hosted site)
- [Interpreting outputs](docs/interpreting-outputs.md)
- [Scanner distortion](docs/scanner-distortion.md)
- [Example pulse sequences](docs/example-pulse-sequences.md)
- [Developer tools](docs/developer-tools.md)

### How to read these docs

**On GitHub.** Follow the guide links above. The API reference pages need MkDocs before the docstrings appear.

**Full site (search, theme, live API docstrings).** From a clone:

```bash
uv sync
uv run mkdocs serve
```

Then open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). `uv sync` is required because MkDocs is a development dependency; `uv pip install` from git does not include it.

**Hosted.** Public: [https://gold-standard-phantoms.github.io/spirit-phantom/](https://gold-standard-phantoms.github.io/spirit-phantom/). On the office network or VPN, with a GSP sign-in: [http://docs.internal/spirit-phantom/](http://docs.internal/spirit-phantom/).

## Development

From a clone, run `uv sync`, then `uv run pytest`. Linting, type checking, Dice scoring (`developer dice`), and the other QC helpers are described in [Developer tools](docs/developer-tools.md).
