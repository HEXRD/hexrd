# Detector image loading in fit-grains

`hexrd fit-grains` reads pixels as it measures diffraction spots. It can read
spot rows directly from row-sorted FCH5 caches. With frame caching disabled,
it can read just the rectangle around a spot on a dense HDF5 panel. Workers use
the same file list even if new detector files arrive during a run.
The default settings are

```yaml
fit_grains:
  image_cache:
    mode: lazy
    max_size_mb: 8192
```

Workers and panels share the total cache budget in MiB. Set it to `0` to disable
frame retention. Working arrays and the underlying readers use additional memory.
Use `mode: eager` for the previous loading behavior when many grains revisit a small scan.

On uncropped, file-backed FCH5 panels, each worker can use spare cache space for
spot windows. A later request can reuse the pixels when it falls entirely
inside a cached window.

If you edit frames through the Python `images` property, HEXRD uses those
edited pixels when building fresh eta/omega maps and fitting grains. On systems that spawn workers, each worker receives
a copy of any frames you have already materialized.
