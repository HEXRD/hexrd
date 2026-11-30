/*
 * %BEGIN LICENSE HEADER
 * %END LICENSE HEADER
 */
#define _USE_MATH_DEFINES
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <float.h>
#include <math.h>
#include <string.h>

/* HEDM rotation transforms consume native, aligned float64 arrays. The
 * Python wrappers supply contiguous inputs to the flat-buffer kernels. */
typedef struct {
    const char *name;
    int min_rank, max_rank;
    PyArrayObject *array;
} DoubleArray;

static int double_array(PyObject *obj, void *arg)
{
    DoubleArray *input = arg;
    if (PyArray_Check(obj)) {
        PyArrayObject *array = (PyArrayObject *)obj;
        int rank = PyArray_NDIM(array);
        if (PyArray_TYPE(array) == NPY_DOUBLE && PyArray_ISBEHAVED_RO(array)
                && rank >= input->min_rank && rank <= 13) {
            /* The legacy converter also accepts empty leading dimensions. */
            int i = 0;
            while (i < rank - input->max_rank && PyArray_DIM(array, i) == 0)
                ++i;
            if (i >= rank - input->max_rank) {
                input->array = array;
                return 1;
            }
        }
    }
    PyErr_Format(PyExc_ValueError, "'%s' argument does not match expected dimensions/types, "
                 "is aligned and is writeable if an output argument.", input->name);
    return 0;
}

#include "unit_row_vector.c"
#include "make_detector_rmat.c"
#include "make_sample_rmat.c"
#include "validate_angle_ranges.c"

#define METHOD(name) {#name, python_##name, METH_VARARGS, ""}
static PyMethodDef methods[] = {
    METHOD(unitRowVector), METHOD(unitRowVectors), METHOD(makeOscillRotMat),
    METHOD(makeDetectorRotMat), METHOD(validateAngleRanges), {NULL}
};

static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "transforms_c_api", NULL, -1, methods
};

PyMODINIT_FUNC PyInit_transforms_c_api(void)
{
    import_array();
    PyObject *module = PyModule_Create(&definition);
    if (!module) return NULL;
    /* Preserve legacy entry points while the implementations live in C++. */
    PyObject *cpp = PyImport_ImportModule("hexrd.core.extensions.transforms");
    if (cpp == NULL) { Py_DECREF(module); return NULL; }
    const char *aliases[][2] = {
        {"oscillAnglesOfHKLs", "oscillAnglesOfHKLs"},
        {"quat_distance", "quat_distance"}, {"detectorXYToGvec", "detectorXYToGvec"},
        {"makeEtaFrameRotMat", "makeEtaFrameRotMat"},
        {"rotate_vecs_about_axis", "rotate_vecs_about_axis"},
        {"gvecToDetectorXY", "projectGvecs"}, {"gvecToDetectorXYArray", "projectGvecsArray"},
    };
    for (size_t i = 0; i < sizeof(aliases)/sizeof(*aliases); ++i) {
        PyObject *function = PyObject_GetAttrString(cpp, aliases[i][1]);
        if (function == NULL || PyModule_AddObject(module, aliases[i][0], function) < 0) {
            Py_XDECREF(function);
            Py_DECREF(cpp);
            Py_DECREF(module);
            return NULL;
        }
    }
    Py_DECREF(cpp);

    return module;
}
