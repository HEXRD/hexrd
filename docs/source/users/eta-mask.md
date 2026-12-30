# Eta mask

The eta mask excludes reflections within that many degrees of eta = ±90°,
where spots are smeared out in omega:

```yaml
find_orientations:
  eta:
    mask: 5  # degrees; null uses all eta values
```

In find-orientations, masked reflections do not count toward completeness.
The eta-omega maps and seed finding are not affected.

Fit-grains uses the same mask by default, so masked reflections are not fit.
To override it:

```yaml
fit_grains:
  eta_mask: 2  # degrees; null uses the find-orientations mask
```
