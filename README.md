# aca_line_imaging

Cleans ACA 7m spectral-line mosaics without the bright channels diverging, combines them with Total Power
(TP), and builds mosaics. It reproduces how BHR71 (ALMA 2024.1.00646.S) was imaged, and works for any line
or similar project, on one machine or many.

## The method

Bright, extended emission that fills the 7m field is poorly constrained by the 7m array alone, and a long,
deep clean of it tends to run away. So the clean is made cautious, and every channel is watched:

1. **First pass.** Multiscale clean (scales of 0, 1 and 3 beams) with `smallscalebias` 0.9, `cyclefactor` 2,
   `minpsffraction` 0.3 and automasking, inside pb >= 0.4, to about 4 sigma. The cube is cleaned 48 channels
   at a time in short steps; a channel is done once its model stops changing (by less than 2% twice in a row).
2. **Second pass.** One fixed mask per field and line covers all the emission found in the first pass
   (automasking misses faint emission next to bright structure). Cleaning continues inside it, more slowly
   (`cyclefactor` 3, `minpsffraction` 0.5), to 2 sigma. Each channel stops when it reaches the target or
   stops improving; a step that makes a channel much worse is undone.
3. **Acceptance.** A batch from the second pass is used only if it is at least as good as the first pass,
   so the second pass can never make a cube worse.
4. **Combination.** TP is feathered with each 7m field. The fields are smoothed to a common beam and joined
   into a mosaic weighted by their noise.

`RECIPE.md` lists every setting used for the delivered BHR71 cubes in one place.

## Requirements

- CASA 6 (run with 6.6.1), either as Python packages (`casatools`, `casatasks`) or as monolithic CASA
  (`casa`, optionally `mpicasa`). CASA's own Python already has everything else needed (numpy, scipy,
  astropy, matplotlib, PyYAML).
- Disk: about 10 times the size of one full cube, per line and field.

```
git clone https://github.com/UK-ARC-Node/BHR71_imaging.git
cd BHR71_imaging
python -m aca_line_imaging --help        # runs from here, no installation needed
```

To install it as the command `aca-line-imaging` instead: `pip install .` (or, without cloning,
`pip install git+https://github.com/UK-ARC-Node/BHR71_imaging.git`). Tests:
`python -m unittest discover -s tests`.

## Configuration

One YAML file describes the project, its fields and its lines. `configs/bhr71.yaml` is a complete example;
the cleaning settings default to the method above (see `aca_line_imaging/config.py`).

```yaml
project:
  name: BHR71
  work_dir: /data/bhr71/work          # working files; can be deleted at the end
  products_dir: /data/bhr71/products  # final FITS files and checks
  measurement_sets: "/data/raw/**/calibrated/{eb}_targets_line.ms"
  source_field: BHR71-1
  tp_cubes: "/data/raw/**/product/*.spw{tp_spw}.cube.I.sd.fits"   # leave out if there is no TP
  batch_channels: 48
  pb_limit: 0.2                       # image out to this primary-beam level
  pb_clean: 0.4                       # clean inside this level
  line_free_velocity: 100.0           # channels beyond +/- this (km/s) are free of emission
  beam_frequency: 220398684200.0      # the beams below are given at this frequency
  common_beam: [7.2arcsec, 6.3arcsec, 50deg]
  mosaic: {centre: "ICRS 12h01m35.26s -65d08m56.6s", size: [320, 720]}

imaging: {cell: 1.0arcsec, imsize: [216, 224], threshold: 0.2Jy}   # about 4 sigma
finish:  {threshold_sigma: 2.0}

fields:
  A: {phasecentre: "ICRS 12:01:44.158 -065.13.10.452",
      ebs: [uid___A002_X123d60b_X4a18, uid___A002_X123d60b_X53f6],
      beam: [6.25arcsec, 5.77arcsec, 56.2deg]}

lines:
  12CO:
    rest_frequency: 230538000000.0
    spw: 42                           # 7m spectral window
    tp_spw: 35                        # TP spectral window
    start: 230425137285.3Hz           # channel grid of the cube
    width: 244177.7Hz
    nchan: 955
    finish: {threshold_sigma: 4.0}    # see "Tips"
    tp_blank_velocity: [[90, 98]]     # km/s ranges removed from TP before combining
    overrides:                        # settings for named batches (by first channel) of one field
      - {field: D, first_channels: [432, 480],
         tclean: {cyclefactor: 3.0, minpsffraction: 0.5, scales: [0, 6]}}
```

- **Beams.** Every field is restored with a fixed beam so the batches join cleanly. Give the field beams
  and the common beam at `beam_frequency`; they are scaled to each line. Take the field beams from a quick
  clean of one batch, or from the pipeline images.
- **Settings at three levels.** `imaging`, `stage1` and `finish` at the top apply to every line; the same
  sections inside a line apply to that line; `overrides` apply to single batches of one field.
- **No TP?** Leave out `tp_spw`; only 7m products are made.

## Running on one machine

Run the steps in order. Each step is a set of jobs; a finished job is skipped next time, so any step can
be interrupted and restarted.

```
python -m aca_line_imaging plan     --config bhr71.yaml    # list every job and its state
python -m aca_line_imaging split    --config bhr71.yaml
python -m aca_line_imaging clean    --config bhr71.yaml --workers 4
python -m aca_line_imaging prepare  --config bhr71.yaml    # join batches, check them, build the masks
python -m aca_line_imaging finish   --config bhr71.yaml --workers 4
python -m aca_line_imaging assemble --config bhr71.yaml    # choose batches, join, feather, write FITS
python -m aca_line_imaging mosaic   --config bhr71.yaml
python -m aca_line_imaging qa       --config bhr71.yaml
```

Options for every step: `--line`, `--field` (restrict the jobs), `--job ID` (run one job), `--workers N`
(N jobs at once), `--casa PATH` (run each job under monolithic CASA), `--mpi N` (run it under
`mpicasa -n N`), `--list` (print the job commands instead of running them).

## Running across machines

Every job is a single command, so any machine that can see the data can run it. Write the jobs to a file
and hand them out with ssh, GNU parallel or a scheduler:

```
python -m aca_line_imaging clean --config bhr71.yaml --list --casa /opt/casa/bin/casa --mpi 8 > jobs.txt
sbatch --array=1-$(wc -l < jobs.txt) examples/slurm_array.sh jobs.txt
```

Jobs within a step are independent; finish one step everywhere before starting the next. A shared disk is
assumed. Finished jobs skip themselves, so a job file can simply be resubmitted after failures.

## Output

In `products_dir`:

- `mosaic/<project>_mosaic_<line>_7mTP.pbcor.fits` (and `_7m`): the mosaics, with maps of the expected
  noise (`.noise`, Jy/beam), the weight (`.weight`, the sum over fields of pb^2 / sigma^2; noise =
  1/sqrt(weight)) and the number of fields at each position (`.nfields`).
- `fields/<project>_<field>_<line>_7m+TP.feather.pbcor.fits`, `_7m.pbcor.fits`, `_7m.pb.fits`,
  `_7m.residual.fits`: each field at its own resolution.
- `qa/`: a check figure per field and per mosaic.

## Checking the results

- **Field check figure:** the flux spectra of the 7m, TP and combined cubes should agree, so the combined/TP
  flux ratio should be close to 1. It also shows the largest residual per channel, inside and outside the
  mask, in units of the noise.
- **Mosaic check figure:** look for seams between fields. The noise should be lower where fields overlap.
- **`audit_final.json`** (in `work_dir/field/<line>/<field>/`) labels every channel. Expect almost all to be
  `converged` or `blank`. `residual-limited` or `missed` means emission was left outside the mask.
- **`selection.json`** says which pass was used for each batch, and why. A rejected second pass is worth a
  look: usually the mask or the target needs adjusting for that field.
- The noise in empty channels should be the same after the first and second passes.

## Tips

- **Bright, extended lines** (12CO and 13CO for BHR71): set `finish: {threshold_sigma: 4.0}` on the line.
  Their result is limited by the flux the 7m array cannot measure, and cleaning deeper only adds risk.
- **A batch that diverges** in the first pass is marked `FAILED`. Add an override with `cyclefactor` 3 and
  `minpsffraction` 0.5; if it still diverges, also drop the largest scale.
- **Mask coverage:** `finish.mask_nsigma` (default 3) sets how faint the emission included in the mask can
  be. Lower values catch more but risk cleaning noise; check the mask against the image for one field
  before running every line.
- **Empty channels:** `line_free_velocity` must leave enough empty channels at both ends of the cube to
  measure the noise.
- **Time:** a bright 48-channel batch of a 216 x 224 image took 1-7 hours with 8 MPI processes; empty
  batches take minutes.
