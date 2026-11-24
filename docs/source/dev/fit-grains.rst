Fit-grains architecture
=======================

Fit-grains follows the independently callable stages used by find-orientations:

* ``experiment.py`` normalizes YAML into frozen Pydantic settings. It validates
  tolerance schedules, refit multipliers, image-cache settings, and subdivisions.
* ``fitgrains.py`` owns grain selection, input preparation, extraction/filtering,
  the tolerance/refit sequence, and scheduling. ``fit_grain`` is the numerical
  workflow for one grain, with explicit ``FitGrainsContext`` input and a
  ``GrainFitResult`` output. It runs identically in serial and in workers.
* ``fitting/grains.py`` owns the least-squares objective. Spot lists and text
  tables are converted by one ``reflection_data`` function. Detector transforms
  are fixed during a solve, so their configuration and affine arrays are built
  once rather than in every residual evaluation. Existing native transforms
  continue to do the geometric calculations.
* ``grain_data.py`` owns grain-table construction, postprocessing, and standard
  text/NPZ output. CLI imports remain available for existing clients.
* ``cli/fit_grains.py`` chooses initial estimates, invokes indexing when needed,
  applies CLI material exclusions, and handles logging/profiling and overwrite
  flags. It delegates the scientific work and file formats to library stages.
* The FCH5 adapter owns a bounded, thread-safe LRU shared by row offsets and
  decoded sparse frames. Ordered unique indices allow patch reads to decode
  only the relevant rows; other files retain the original full decoding and
  duplicate summation order. The experiment view delegates patch access rather
  than building a second complete frame list. Pickling clears the cache and
  recreates locks.

Only process workers use module state, to receive the shared typed context once
at process initialization. Serial fits do not initialize global state. Grain
rows are dispatched directly, with one grain per task, preserving grain IDs
and input order. Process context managers terminate and join workers on failure
and cancellation. No numerical state belongs to progress presentation.

Preserving numerical behavior
-----------------------------

The extraction interpolation, solver settings, residual summation order, angle
units, tolerance order, refit conditions, completeness convention, and output
writer remain unchanged. Refactoring deliberately retains the legacy raw
``PlaneData`` only at the existing instrument/solver boundary; it does not
substitute the orientation pipeline's crystallography snapshot, which has a
different interface and exclusions contract.

Input ownership now prevents fitting from changing the caller's grain table.
The previous Ruby integration comparison used a view of that mutated input as
its reference, making the test compare fitted values with themselves. The
replacement fixture in ``tests/data/fit_grains_pipeline/ruby.npz`` was generated
with the original workflow and solver at commit ``c40a4ab6`` and stores both the
unaltered input and independently fitted output. Tight cross-platform numerical
tolerances apply to that fixed reference. Local dataset comparisons additionally
check exact numeric equality, text bytes, NPZ arrays, and spot output.

Tests exercise schedule validation, selection, input ownership, low-reflection
exits, saturation/overlap handling, centroid refitting, empty outputs,
cancellation, process cleanup, and lazy/eager FCH5 equality, eviction, and
pickling. The scientific solver's existing tests remain in place.

Reproducing dataset comparisons
-------------------------------

Run the validator from the repository root using the project's Python
environment. It relocates the supplied configs, selects equally spaced input
rows, and compares the historical workflow and solver with the current code.
Output directories must be outside the input dataset directory.

.. code-block:: console

   python scripts/validate_fit_grains.py inconel --output /tmp/inconel-check --count 0 --workers 4
   python scripts/validate_fit_grains.py sven_dataset --output /tmp/sven-check --count 2 --workers 2

``--count 0`` fits every grain. ``--reference`` chooses the trusted Git revision
(default ``c40a4ab6``). ``--phase reference``, ``--phase candidate``, and
``--phase compare`` allow independent runs. The validator records input grain
IDs and timing in JSON. Its local spot-data artifacts use pickle solely for
comparison of results produced by that run; they are not interchange files.
The reference FCH5 reader decodes original frames independently with a small
cache so the historical workflow can run without loading the entire 42 GB
source. Production decoding is checked independently against eager FCH5 access
in the image-series tests.

The complete 1,690-grain Inconel comparison matches exactly in fitted values,
``grains.out`` bytes, every NPZ array, all spot-file bytes, and returned spot
data. A separate 16-grain solver benchmark preserved exact parameter values
while reducing detector-configuration and transform construction from 1,161
calls to 16. Timing depends on data access and machine load; geometry setup is
only one part of end-to-end fitting.

A five-frame check on the original Sven cache also compared partial reads with
independent complete-frame decoding. First patch reads took 0.50 seconds versus
0.89 seconds for complete frames; subsequent reads took 0.027 seconds while
retaining 174,520 bytes of row offsets. These are focused measurements, not an
end-to-end speed guarantee.

The full suite exposed an existing dashboard shutdown hang, reproduced with the
original experiment module: the workflow completed, but asyncio's executor
shutdown did not resume. The dashboard now runs its workflow in an owned thread
with the current context copied into it. Startup, cancellation, and navigation
checks exercise the change, including fresh-process default and spawn startup.

The two sampled Sven grains (IDs 0 and 2102) also match exactly in fits, grain
text, NPZ arrays, spot files, and returned spot data. The independent bounded
full-frame reference took 2,118.72 seconds; the optimized reader and workflow
took 448.12 seconds. The original and current solvers were additionally compared
on both grains using initial, fitted, and perturbed parameter states: all six
solves, chi-squared values, and simulated centroids matched exactly. This is
sampled Sven coverage, rather than a complete fit of all 2,103 grains.

Validation finished with 1,506 tests passing, one skipped, and 44 passing
subtests in the full-suite run. Subsequent image-reader and experiment checks
passed separately after the partial-reading additions. Type checking passes for
the workflow, configuration, grain data, solver, CLI, and frame-cache modules.
