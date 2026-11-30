/* Preserve both ends of [0, 2pi], including the historical rounding at
 * wedge boundaries for angles outside a single revolution. */
static double positive_angle(double angle)
{
    while (angle < 0.) angle += 2. * M_PI;
    while (angle > 2. * M_PI) angle -= 2. * M_PI;
    return angle;
}

static PyObject *python_validateAngleRanges(PyObject *self, PyObject *args)
{
    DoubleArray angles = {"ang_list", 1, 1}, lower = {"start_ang", 1, 1}, upper = {"stop_ang", 1, 1};
    int ccw = 1;
    if (!PyArg_ParseTuple(args, "O&O&O&|p", double_array, &angles, double_array, &lower,
                          double_array, &upper, &ccw))
        return NULL;
    npy_intp ranges = PyArray_DIM(lower.array, 0);
    if (ranges != PyArray_DIM(upper.array, 0)) {
        PyErr_SetString(PyExc_RuntimeError, "'start_ang' and 'stop_ang' must have the same length.");
        return NULL;
    }

    PyArrayObject *result = (PyArrayObject *)PyArray_ZEROS(
        PyArray_NDIM(angles.array), PyArray_DIMS(angles.array), NPY_BOOL, 0);
    if (!result) return NULL;
    const double *values = PyArray_DATA(angles.array);
    const double *start = PyArray_DATA(ccw ? lower.array : upper.array);
    const double *stop = PyArray_DATA(ccw ? upper.array : lower.array);
    npy_bool *valid = PyArray_DATA(result);
    const double tolerance = 1.5e-8;
    npy_intp count = PyArray_DIM(angles.array, 0), remaining = count;
    for (npy_intp j = 0; j < ranges && remaining; ++j) {
        double span = positive_angle(stop[j] - start[j]);
        if (fabs(span) < tolerance || (fabs(span - 2. * M_PI) < tolerance && stop[j] > start[j])) {
            memset(valid, 1, count * sizeof(*valid));
            break;
        }
        for (npy_intp i = 0; i < count; ++i) {
            if (valid[i]) continue;
            double angle = positive_angle(values[i] - start[j]);
            if (angle >= -tolerance && angle <= span + tolerance) {
                valid[i] = 1;
                --remaining;
            }
        }
    }
    return (PyObject *)result;
}
