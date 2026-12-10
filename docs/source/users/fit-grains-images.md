# Detector image loading in fit-grains

`hexrd fit-grains` reads pixels as it measures diffraction spots. It can read
spot rows directly from row-sorted FCH5 caches. With frame caching disabled,
it can read just the rectangle around a spot on a dense HDF5 panel. Workers use
the same file list even if new detector files arrive during a run.
When a Python image series only selects or reorders frames from HDF5, a frame
cache, or a NumPy array, fitting reads the region around each spot from the
original frame.
Image operations such as dark subtraction still run before HEXRD samples the spot.
The cache grows on demand up to the configured limit. The default settings are

```yaml
fit_grains:
  image_cache:
    mode: lazy
    max_size_mb: 8192
```

Workers and panels share the total cache budget in MiB. Set it to `0` to disable
frame retention. Working arrays and the underlying readers use additional memory.
For NPZ panels, HEXRD also divides each panel's frame count by the number of
fitting workers. This per-worker frame limit rounds down, with a minimum of one.
Use `mode: eager` for the previous loading behavior when many grains revisit a small scan.

If you edit frames through the Python `images` property, HEXRD uses those
edited pixels when building fresh eta/omega maps and fitting grains. On systems that spawn workers, each worker receives
a copy of any frames you have already materialized.
