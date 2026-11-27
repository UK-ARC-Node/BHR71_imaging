# The BHR71 recipe

Every setting used to make the delivered BHR71 cubes (ALMA 2024.1.00646.S), so the method can be repeated with
this code or by hand in CASA. All of it is already in `configs/bhr71.yaml` and the code defaults; this page just
lists it in one place. It starts from the calibrated 7m measurement sets and the delivered TP cubes.

## Cube layout

| Setting | Value |
|---|---|
| Channels | 244 kHz (0.33 km/s), LSRK, covering -163 to +154 km/s for every line (954 channels; 955 for 12CO) |
| Image | 216 x 224 pixels of 1", one image per field, centred on the field's phase centre |
| Weighting | Briggs, robust 0.5, `perchanweightdensity=True` |
| Gridder | `mosaic`, `mosweight=True`, `usepointing=False` |
| Primary beam | image to pb 0.2, clean only inside pb 0.4 (`pblimit=0.2`, `pbmask=0.4`) |
| Restoring beam | fixed per field and line, so batches join cleanly (`fields` and `beams` in the config) |

## First pass: cautious clean

Each field and line is cleaned in batches of 48 channels.

| Setting | Value |
|---|---|
| Deconvolver | `multiscale`, scales 0, 6, 18 pixels (0, 1 and 3 beams), `smallscalebias=0.9` |
| Major cycles | `cyclefactor=2`, `minpsffraction=0.3`, `maxpsffraction=0.8` |
| Mask | `auto-multithresh`: `sidelobethreshold=1.25`, `noisethreshold=5`, `lownoisethreshold=2`, `minbeamfrac=0.1`, `negativethreshold=0`, `growiterations=75`, `dogrowprune=True`, `minpercentchange=1` |
| Threshold | 0.2 Jy/beam (about 4 sigma), `nsigma=0` |

tclean is called repeatedly on the batch with `restart=True`, each call with `niter` = 167 x the number of
channels still changing (at least 500). After each call, a channel whose model flux changed by less than 2% (or
1 Jy) is "quiet"; after two quiet calls in a row it is done. The batch stops when every channel is done, when
tclean reaches the threshold, or after 24 calls.

**Exceptions:** three bright line-core batches still diverged and were rerun more slowly:

| Line | Field | Channels | Change |
|---|---|---|---|
| 12CO | A | 480-527 | `cyclefactor=3`, `minpsffraction=0.5` |
| 12CO | D | 432-527 | `cyclefactor=3`, `minpsffraction=0.5`, scales 0 and 6 only |
| 13CO | D | 432-479 | `cyclefactor=3`, `minpsffraction=0.5` |

## Second pass: finishing inside a fixed mask

1. **Mask.** One mask per field and line: the first-pass clean mask, plus everything above 3 sigma in the cube
   smoothed to twice the beam that also appears two channels away, in islands of at least one beam, grown by
   half a beam, inside pb 0.4.
2. **Clean.** Continue from the first-pass model inside this mask, with `cyclefactor=3` and `minpsffraction=0.5`
   (other settings as above), in calls of 300 iterations per active channel, at most 20 calls.
3. **Target.** 2 sigma for every line except 12CO and 13CO, which stop at 4 sigma. Sigma is each field's noise
   in line-free channels (|v| > 100 km/s).
4. **Per channel.** A channel stops when it reaches the target, or when it stalls: over three calls its largest
   residual and noise vary by less than 5% and its model by less than 1%. If a
   call makes any channel's largest residual more than 3 times its best so far, that call is undone and the
   channel frozen.
5. **Acceptance.** A batch replaces its first-pass version only if every channel reached the target (within 2%)
   or is no worse than in the first pass, measured on the same mask. Batches with no emission keep the first
   pass.

## Combining with TP and mosaicking

| Step | Setting |
|---|---|
| TP | the delivered TP cubes (TP spw = 7m spw - 7), combined by weight and regridded onto each field |
| Artefact | TP set to zero at +90 to +98 km/s for 12CO and 13CO only (a narrow negative feature) |
| Feather | TP x 7m primary beam, `feather` with `sdfactor=1` against the 7m image, then primary-beam corrected |
| Common beam | 7.2" x 6.3", PA 50 deg at 220.399 GHz, scaled by 220.399 GHz / line frequency (12CO: 6.8" x 6.1", PA 55 deg) |
| Mosaic | weights pb^2 / sigma^2 per field where pb >= 0.2; a pixel blank in one field's channel gets no weight there |

## Where each setting lives in the code

- Cube layout, first- and second-pass settings: `aca_line_imaging/config.py` (defaults), `configs/bhr71.yaml`
  (`imaging`, `stage1`, `finish`).
- The three exceptions: `overrides` under 12CO and 13CO in `configs/bhr71.yaml`.
- 4 sigma for 12CO and 13CO: `finish: {threshold_sigma: 4.0}` under those lines.
- Beams and TP blanking: `fields`, `beams`, `common_beam` and `tp_blank_velocity` in `configs/bhr71.yaml`.
