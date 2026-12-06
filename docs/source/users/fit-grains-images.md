# Detector image loading in fit-grains

`hexrd fit-grains` reads detector images as it needs them to measure predicted
diffraction spots. For row-sorted FCH5 frame caches, it can read just the rows
around a spot. For dense HDF5, it reads a configured panel crop directly and
can read a rectangular window when the full frame exceeds the cache budget.
For a list of detector files, each worker uses the file order recorded at startup.

Omitting `fit_grains.image_cache` from the analysis YAML applies these defaults.

```yaml
fit_grains:
  image_cache:
    mode: lazy
    max_size_mb: 8192
```

`max_size_mb` is the total lazy cache budget in MiB, divided among active fit
workers and detector panels. Set it to `0` to disable retention in this cache.
Working arrays and memory used by the underlying image readers are additional.

Use `mode: eager` to select the previous loading behavior. This can be faster
when a small scan fits in memory and many grains use the same frames.
