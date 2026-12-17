# Detector image loading in fit-grains

The default configuration is

```yaml
fit_grains:
  image_cache:
    mode: auto
    max_size_mb: 8192
```

- **auto** reads on demand. With multiple fork workers,
  HEXRD uses the first and last selected grains to predict which NPZ panels to decode once and share.
  With at least two grains per worker and enough predicted frame reuse, uncropped FCH5 panels can share
  above-threshold pixels for nearest-neighbor spot summaries. If the first batch contains more
  foreground pixels than one full detector image, HEXRD skips the remaining batches and reads
  on demand. Interpolation and full patches use the original data.
- **lazy** always reads on demand. Each worker caches at most its share of the NPZ frame count,
  rounded down with a minimum of one frame if it fits the byte budget.
- **eager** uses the original loading behavior.

Workers and panels divide the budget. Set it to `0` to disable frame retention in auto or lazy mode.
File readers and working arrays use additional memory.

Sorted FCH5 files support spot-row reads. Dense HDF5 supports spot-rectangle reads with caching disabled.
For tiled HDF5 integer images, compact spots can also be read directly when the full frame
is absent from the cache. Larger regions continue to use the frame cache.
Frame selections preserve spot access for both formats, NPZ and NumPy arrays.
Pixel processing, including dark subtraction, runs before sampling.
On uncropped, file-backed FCH5 panels, workers reserve part of their cache for spot windows,
even when the row index for the full scan won't fit. A window is reused only when it contains
the entire request.

Workers use the same detector file list throughout the fit. Edits to the Python `images` property carry
through to fitting and fresh eta/omega maps. Spawned workers receive a copy of materialized frames.
