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


Frame Cache
++++++++++++++++++++
The format name is ``frame-cache``.

NPZ and FCH5 files store sparse detector frames and metadata together.
Legacy YAML descriptors store the metadata alongside a reference to an NPZ file.

**On Open.**

``style``
    Use ``npz`` (default) for NumPy archives, ``fch5`` for HDF5 frame caches,
    or ``yaml`` for legacy YAML descriptors.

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
  Optional image-series metadata. For a HEDM scan, ``omega`` gives the start and
  stop angles in degrees for each frame. To load an array relative to the
  descriptor, use ``omega: "! load-numpy-array omega.npy"`` under ``meta``.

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
