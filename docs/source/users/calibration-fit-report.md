# Calibration fit reports

After a calibration, `fit_report()` shows how well each Debye-Scherrer ring
fits. It is available on `StructurelessCalibrator` and `PowderCalibrator`, and
it is what the **Show Fit Report** button in HEXRDGUI uses.

Each ring is a `RingReport`. Its `angles` holds the (2θ, η) of the ring's
points on each detector, in degrees, with any tth distortion correction applied.
`material_tth` is the hkl 2θ that the residual is measured from:

```python
import numpy as np

# Structureless: passing plane data also matches each ring to its nearest hkl
rings = calibrator.fit_report(material.planeData)
# Powder: rings = powder_calibrator.fit_report()

for ring in rings:
    tth = np.hstack([a[:, 0] for a in ring.angles.values()])
    print(ring.hkl, f'offset: {tth.mean() - ring.material_tth:+.4f}°')
```

Structureless rings also have `fit_tth`, the fitted mean 2θ of the ring.
