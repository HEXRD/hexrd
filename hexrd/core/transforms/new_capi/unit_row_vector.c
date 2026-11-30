static PyObject *normalized_rows(PyObject *args, int min_rank)
{
    DoubleArray input = {"vecIn", min_rank, 2};
    if (!PyArg_ParseTuple(args, "O&", double_array, &input)) return NULL;
    PyArrayObject *array = input.array;
    npy_intp *shape = PyArray_DIMS(array);
    int rank = PyArray_NDIM(array);
    PyArrayObject *result = (PyArrayObject *)PyArray_EMPTY(rank, shape, NPY_DOUBLE, 0);
    if (!result) return NULL;

    const double *values = PyArray_DATA(array);
    double *out = PyArray_DATA(result);
    npy_intp rows = rank == 1 ? 1 : shape[0];
    npy_intp width = rank == 1 ? shape[0] : shape[1];
    for (npy_intp i = 0; i < rows; ++i, values += width, out += width) {
        double norm = 0.;
        for (npy_intp j = 0; j < width; ++j)
            norm += values[j] * values[j];
        norm = sqrt(norm);
        if (norm > DBL_EPSILON) {
            for (npy_intp j = 0; j < width; ++j)
                out[j] = values[j] / norm;
        } else {
            memcpy(out, values, width * sizeof(*out));
        }
    }
    return (PyObject *)result;
}

static PyObject *python_unitRowVector(PyObject *self, PyObject *args)
{
    return normalized_rows(args, 1);
}

static PyObject *python_unitRowVectors(PyObject *self, PyObject *args)
{
    return normalized_rows(args, 2);
}
