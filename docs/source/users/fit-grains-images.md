# Detector image loading in fit-grains

The default configuration is

```yaml
fit_grains:
  image_cache:
    mode: auto
    max_size_mb: 8192
```

- **auto** reads frames on demand and shares data when many spots need the same frames.
- **lazy** uses the same NPZ strategy as **auto**. Other formats stay on demand.
- **eager** uses the original loading behavior.

Workers and panels divide the budget. Set it to `0` to disable in-memory frame retention
in auto or lazy mode. File readers, working arrays and memory-mapped pages can use additional RAM.

## NPZ files

HEXRD estimates frame reuse from the first and last selected grains and the omega
tolerance. For one grain, it considers repeated refinement passes when the frames
may exceed the budget. Lightly used panels stay on demand.
When reuse is high, the log reports that HEXRD is reading the panel once before fitting.
For nearest-neighbor spot summaries, workers share a compact index of above-threshold pixels
and any nonfinite values. Crops of one detector share the index. Full patches and interpolation
still use the original pixels.

HEXRD keeps up to the detector's share of the budget or half the available RAM, whichever is
smaller. It maps the rest of the index from a temporary file. With multiple spawned workers
or a zero budget, it maps the whole index.
For large scans, set `TMPDIR` to a fast local directory with enough free space before
starting HEXRD. If temporary storage is unavailable, HEXRD warns and continues with
on-demand reads, which can be slower. The temporary file is removed after the fit.

## FCH5 and other formats

In auto mode, uncropped FCH5 panels can share above-threshold pixels for nearest-neighbor
spot summaries with multiple fork workers, at least two grains per worker and enough
predicted frame reuse. If the first batch contains more foreground pixels than one
full detector image, HEXRD skips the remaining batches and reads on demand.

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
