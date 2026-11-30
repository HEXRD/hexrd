/* Sample-to-lab rotation, R_x(chi) R_y(omega), for each frame. */
static PyObject *python_makeOscillRotMat(PyObject *self, PyObject *args)
{
    DoubleArray omega = {"ome", 1, 1};
    double chi;
    if (!PyArg_ParseTuple(args, "dO&", &chi, double_array, &omega)) return NULL;
    npy_intp shape[] = {PyArray_DIM(omega.array, 0), 3, 3};
    PyArrayObject *result = (PyArrayObject *)PyArray_EMPTY(3, shape, NPY_DOUBLE, 0);
    if (!result) return NULL;

    const double *angles = PyArray_DATA(omega.array);
    double *row = PyArray_DATA(result);
    double cx = cos(chi), sx = sin(chi);
    for (npy_intp i = 0; i < shape[0]; ++i, row += 9) {
        double cy = cos(angles[i]), sy = sin(angles[i]);
        row[0] = cy;       row[1] = 0.; row[2] = sy;
        row[3] = sx * sy;  row[4] = cx; row[5] = -sx * cy;
        row[6] = -cx * sy; row[7] = sx; row[8] = cx * cy;
    }
    return (PyObject *)result;
}
