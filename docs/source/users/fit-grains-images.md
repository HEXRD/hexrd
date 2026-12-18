# Detector image loading in fit-grains

The default configuration is

```yaml
fit_grains:
  image_cache:
    mode: auto
    max_size_mb: 8192
```

- **auto** shares frequently reused NPZ data and otherwise reads on demand.
  With at least two grains per worker and enough predicted frame reuse, uncropped FCH5 panels can share
  above-threshold pixels for nearest-neighbor spot summaries. Interpolation and full patches use the original data.
  FCH5 sharing requires multiple fork workers and stops if the first batch has more hits than a full image.
- **lazy** uses the same NPZ strategy. Other formats stay on demand.
- **eager** uses the original loading behavior.

Workers and panels divide the budget. Set it to `0` to disable in-memory frame retention in auto or lazy mode.
File readers, working arrays and mapped pages can use additional memory.

For NPZ, HEXRD estimates reuse from the first and last selected grains and the omega tolerance.
For one grain, it also accounts for repeated refinement passes. Workers and crops can share an
index of above-threshold and nonfinite pixels. The in-memory index is limited to the detector's
budget or half the available RAM, whichever is smaller. HEXRD maps the rest from a temporary file.
Spawned workers map the entire index. Set `TMPDIR` to fast local storage. If space runs low,
HEXRD warns and reads on demand. It removes the file after fitting.

Sorted FCH5 files support spot-row reads. Dense HDF5 supports spot-rectangle reads with caching disabled.
For tiled HDF5 integer images, compact spots can also be read directly when the full frame
is absent from the cache. Larger regions continue to use the frame cache.
Frame selections preserve spot access for both formats, NPZ and NumPy arrays.
Pixel processing, including dark subtraction, runs before sampling.
On uncropped, file-backed FCH5 panels, workers reserve cache space to reuse
a spot window when a later request falls entirely inside it.

Workers use the same detector file list throughout the fit. Edits to the Python `images` property carry
through to fitting and fresh eta/omega maps. Spawned workers receive a copy of materialized frames.
