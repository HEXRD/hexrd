Fitting grains
==============

Fit-grains refines each grain's orientation, centroid, and inverse stretch from
measured diffraction spots. It accepts the same ``HedmExperiment`` used by
find-orientations. The numerical sequence remains spot extraction, reflection
selection, least-squares fitting, and an optional centroid-based refit.

Library use
-----------

Start with a standard grain table, either an estimate or the ``grains.out``
written by find-orientations:

.. code-block:: python

   import numpy as np
   from hexrd.hedm.experiment import HedmExperiment
   from hexrd.hedm.fitgrains import fit_grains, write_results

   experiment = HedmExperiment('experiment.yml')
   initial = np.loadtxt('initial-grains.out', ndmin=2)
   fitted = fit_grains(experiment, initial, write_spots_files=False)
   write_results(fitted, experiment)

Each returned row is ``(grain_id, completeness, chisq, parameters)``. The twelve
parameters are an exponential map (three radians), centroid (three lengths in
instrument units), and inverse stretch (six Mandel-Voigt components). Input
arrays are copied. Rows remain in input order, and ``ids_to_refine`` selects
actual grain IDs, including noncontiguous IDs. Empty selections return an empty
result without loading images or material data.

With ``return_pull_spots_data=True``, the return value is ``(fitted, spots)``;
``spots[grain_id]`` contains the completeness flags and detector-to-spot mapping
from the last extraction. ``show_progress=True`` reports completed grains.
A ``check_if_canceled_func`` callback returns true to cancel fitting. Cancellation
returns ``None`` after terminating and joining worker processes; exceptions
propagate after worker cleanup.

Independent stages
------------------

For notebooks or applications that need to fit a single grain:

.. code-block:: python

   from hexrd.hedm.fitgrains import prepare_fit_grains, fit_grain

   context = prepare_fit_grains(experiment, write_spots_files=False)
   result = fit_grain(int(initial[0, 0]), initial[0, 3:15], context)
   print(result.grain_id, result.completeness, result.chisq, result.parameters)

``FitGrainsContext`` and ``GrainFitResult`` are Pydantic dataclasses. The context
holds the instrument, image series, material, and validated fitting settings.
It can be reused across grains. ``select_grains``,
``determine_valid_reflections``, and ``refine_valid_reflections`` expose selection
and reflection filtering independently.

Library calls preserve the supplied material's HKL selection. The CLI applies
its historical fit-specific selection with ``load_fit_material(experiment)``;
pass that material explicitly to reproduce the CLI's selection in library use.
Neither fitting nor preparing the context writes grain result files.
``write_results`` writes the established ``grains.out`` text format and all seven
``grains.npz`` arrays. ``GrainData`` is available from
``hexrd.hedm.grain_data`` and ``hexrd.hedm.fitgrains``; the former CLI import
continues to work.

Configuration and large images
-----------------------------

The existing YAML keys and angle units are preserved. A scalar tolerance still
means two identical passes. Lists must have the same nonzero length; missing
tolerances are allowed when configuring an indexing-only experiment, but must
be supplied before fitting. ``refit`` accepts a scalar or two nonnegative
multipliers, for pixel distances and omega frame width respectively.

HEDM fitting reads FCH5 data lazily by default. For ordered sparse indices,
patch access retains row offsets and reads only the relevant rows of pixel data.
Full-frame requests and files with unordered or duplicate indices use sparse
frame decoding. Both kinds of cached data share one byte budget. Configure it
as follows:

.. code-block:: yaml

   fit_grains:
     image_cache:
       mode: lazy
       max_size_mb: 1024

The budget applies to each image series in each process. A larger frame can be
read without retaining it; decoding a frame requires temporary memory beyond
the retained-cache budget. Zero disables retention. ``mode: eager`` restores
loading the whole frame cache. NPZ caches retain the existing shared eager
loading under fork. Spawned workers reopen image sources without serializing
cached frame data or locks.

Completeness and the initial fitting cutoff retain the historical definition:
they count detected reflections before saturation and overlap exclusions. The
optional refit cutoff counts the reflections retained by its distance filter.
An insufficient-reflection result has infinite chi-squared. Overlap tables are
selected by grain ID; standalone filtering requires ``grain_id`` if a table
exists.
