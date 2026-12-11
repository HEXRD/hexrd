# Detector image loading in fit-grains

The following YAML shows the defaults.

```yaml
fit_grains:
  image_cache:
    mode: auto
    max_size_mb: 8192
```

- **auto** reads on demand. With multiple fork workers and at least two grains
  per worker, the first and last selected grains help predict frame reuse.
  A frequently revisited NPZ panel can share one decoded copy across workers.
- **lazy** always reads on demand. Each worker can retain its share of the NPZ
  frames, rounded down to at least one, within its byte budget.
- **eager** uses the original loading behavior.

Workers and panels divide the budget. Set it to `0` to disable frame retention
in auto or lazy mode. Working arrays and file readers use additional memory.

Sorted FCH5 caches support spot-row reads. Dense HDF5 supports spot-rectangle
reads with caching disabled. Frame-only selections on HDF5, frame caches and
NumPy arrays preserve spot access. Processing such as dark subtraction runs
before sampling. Workers keep the same detector file list throughout a fit.

Edits through the Python `images` property carry through to fitting and fresh
eta/omega maps. Spawned workers receive a copy of materialized frames.
