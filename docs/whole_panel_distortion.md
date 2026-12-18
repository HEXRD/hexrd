# Whole-panel distortion

`pixel_map_3d` stores physical pixel centers in a planar detector's local
frame. Refining the detector pose moves all tiles together.

## Build a mapped instrument

The calibrated tiles must cover the nominal panel exactly, without overlap.

```bash
python scripts/build_pixel_map.py nominal.hexrd composite.hexrd \
  --map map.npz --instrument mapped.hexrd
```

The exporter checks every pixel against a grid of tile corners. If the
error exceeds `1e-8` mm, reduce `--node-stride`. A stride of 1 keeps every
center. Use `--distortions-from` to import static corrections from matching tiles.

## Use the map

```python
from hexrd.core.instrument import HEDMInstrument

instr = HEDMInstrument('mapped.hexrd')
panel = next(iter(instr.detectors.values()))
raw_xy = panel.pixelToCart([[0, 0]])  # row, column
angles, gvecs = panel.cart_to_angles(raw_xy, tvec_s=instr.tvec, apply_distortion=True)
```

- Pass lab-frame origins to `panel.apply_distortion` and detector-local
  origins to `PixelMap3D.apply` and `apply_inverse`. All distances are in mm.
- Inverse mapping returns NaN for missing or ambiguous hits. Gaps can have
  finite coordinates, so use `panel.clip_to_panel(raw_xy)` to apply the buffer.
  Save 2D buffers as `.hexrd`. YAML preserves only names and border widths.
- Instruments embed grids up to 1 MiB. Keep larger grids and external dense
  maps with the instrument. Relative `map_file` paths resolve beside the
  instrument file. Pass `config_dir` when loading a dictionary.

The map assumes locally regular tiles. Solid angles and sensor corrections
still use nominal geometry.

## Compatibility

- Even without a pixel map, `Detector.interpolate_bilinear` now returns the
  fill value if a 2-D or named panel buffer masks any of the four source
  pixels. This can change bilinear spot intensities near gaps and bad pixels.
- Regenerate eta-omega maps for translated samples, even without distortion.
  Both orientation workflows now use the stage translation.
- Inherit from `DistortionABC` for the new defaults in custom distortions.
