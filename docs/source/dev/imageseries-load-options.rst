.. _keyword-options:

Keyword Options for imageseries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Each type of imageseries has its own keyword options for loading and saving.

HDF5
++++++++++

The format name is ``hdf5``.

This is used at CHESS (Cornell High Energy Synchrotron Source). Raw data from
the Dexela detectors comes out in HDF5 format. We still will do the dark
subtraction and flipping.

**On Open.**

``path``
    (required) path to directory containing data group (data set is named
    `images`)

``dataname``
    name of data set, default = "images"; note that there is no actual
    write option for this.

**On Write.**

``path``
    (required) path to directory containing data group

``dataname``
    name of data set, default = "images"

``shuffle``
    (default=True) HDF5 write option

``gzip``
    (default=1) compression level

``chunk_rows``
    (default=all) sets HDF5 chunk size in terms of number of rows in image


Eiger Stream V2
++++++++++++++++

The format name is ``eiger-stream-v2``.

This is used for the dual-threshold Eiger detectors at CHESS. Each frame
contains two images: ``threshold_1`` counts photons above the lower energy
threshold, and ``threshold_2`` counts photons above the upper energy
threshold. Reading the compressed frames requires the
``dectris-compression`` package.

**On Open.**

``threshold_setting``
    (default="threshold_1") which image to return for each frame:

    - ``threshold_1``: the lower energy threshold image
    - ``threshold_2``: the upper energy threshold image
    - ``man_diff``: the difference ``threshold_1 - multiplier * threshold_2``,
      returned as float64

``multiplier``
    (default=1.0) the multiplier used for ``man_diff``; unused otherwise.
    The appropriate value depends on the experiment, and it may be greater
    or less than 1.

Both options may also be changed after opening with ``set_option()``:

.. code-block:: python

    ims = imageseries.open(path, 'eiger-stream-v2')
    ims.set_option('threshold_setting', 'man_diff')
    ims.set_option('multiplier', 0.9)

**Saturated pixels.** The detector writes saturated pixels as the maximum
value of the integer type, e.g. 2^32 - 1 (4294967295) for 32-bit data.
Panel gaps and bad pixels also have this value, and they should be excluded
with a panel buffer (such as ``chess-eiger-stream-v2``).

For ``man_diff``, a pixel that is saturated in either threshold is set to
that same saturated value in the result, rather than computed from the
expression. This way, it is still treated as saturated: pixels at or above
a detector's ``saturation_level`` (from the instrument config) are treated
as saturated, and fit-grains drops spots whose maximum intensity reaches it.
For this to work, ``saturation_level`` should be no higher than the
saturated value.

**On Write.**

There is no writer for this format.


Frame Cache
++++++++++++++++++++
The format name is ``frame-cache``.

The current format stores sparse frames and metadata in one NPZ or FCH5 file.
Legacy YAML descriptors reference an NPZ file and supply its metadata.

**On Open.**

Set ``style`` to ``npz`` (default), ``fch5``, or ``yaml`` for legacy descriptors.

**On Write.**

``threshold``
    (required) this is the main option; all data below the threshold is ignored;
    be careful because a too small threshold creates huge files; normally,
    however, we get a massive savings of file size since the images are
    usually over 99% sparse.

``output_yaml``
    (default=False) This is deprecated.


Image Files
+++++++++++++

The format name is ``image-files``.

**On Open.**

This is usually written by hand. It is a YAML-based format, so the options are
in the file, not passed as keyword arguments. The file defines a
list of image files. It could be a list of single images or a list of
multi-imagefiles.

YAML keywords are:

``image-files``
    dictionary defining the image files

    - ``directory``: the directory containing the images
    - ``files``:  the list of images; it is a space separated list of file
      names or glob patterns

``metadata``
    (required) it usually contains array data or string, but it can be empty

``empty-frames``
    (optional) number of frames to skip at the beginning of
    each multiframe file; this is a commonly used option

``max-total-frames``
    (optional) the maximum number of frames to make available in the
    imageseries; this option might be used for testing the data on a small
    number of frames

``max-file-frames``
    (optional) the maximum number of frames to read per file; this would
    be unusual

**On Write.**

There is actually no write function for this type of imageseries. It is
usually used to load image data to be sparsed and saved in another (usually
*frame-cache*) format.


Raw Image
++++++++++++++++++++
The format name is ``raw-image``.

**On Open.**

There is another YAML based format.

YAML keywords are:

``filename``
  name of the data file
``scalar``
  This defines the scalar details.

  - ``type``: can be "i", "f", "d", or "b" for integer, float, double or bool
  - ``bytes``: 1, 2, 4, or 8, for integer types only
  - ``signed``: true or false
  - ``endian``: can be ``big`` or ``little``

``shape``
  2-tuple of ints describing the shape

``skip``
  number of bytes to skip at the beginning of the file (in the header)

``meta``
  Optional metadata. HEDM uses the start and stop angles in degrees for each
  frame in ``omega``. Array paths are relative to the descriptor.

Here is an example that describes the GE format:

.. code-block:: YAML

    #
    # YAML example for raw image
    #
    # For scalar definition:
    #   "type": i -> int, f -> float, d -> double, b -> bool
    #    "bytes" and "signed" are only for int types
    #    "bytes": 1, 2, 4, or 8
    #    "signed": true | false
    #    "endian": use sys.byteorder to determine value for local system
    #
    filename: RUBY_4537.ge
    meta:
      omega: "! load-numpy-array omega.npy"
    shape: 2048 2048
    skip: 8192
    scalar:
      type: i
      bytes: 2
      signed: false
      endian: little

**On Write.**

Like the *image-files* format, there is no writer for this format.


Array
++++++

This loads a 3D numpy array and treats it as an imageseries.

**On Open.**

``data``
   The 3-dimensional numpy array data.
``metadata``
   The metadata dictionary.


**On Write.**

There is no writer for this format.
