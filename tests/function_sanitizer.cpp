#include <pybind11/embed.h>
#include <pybind11/numpy.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include <numpy/arrayobject.h>

namespace py = pybind11;

namespace {

bool check_dispatcher() {
    const py::cpp_function add([](int x, int y) { return x + y; }, py::arg("x"), py::arg("y"));
    if (PyCFunction_GET_FLAGS(add.ptr()) != (METH_FASTCALL | METH_KEYWORDS)) {
        throw std::runtime_error("Expected a FASTCALL callback with keywords");
    }

    // Invoke the actual registered dispatcher with a caller Clang can instrument.
    // CPython's FASTCALL adapter passes only the number of positional arguments.
    auto callback
        = reinterpret_cast<PyCFunctionFastWithKeywords>(PyCFunction_GET_FUNCTION(add.ptr()));
    const py::int_ x(2), y(3);
    const py::tuple kwnames = py::make_tuple("y");
    PyObject *args[] = {x.ptr(), y.ptr()};
    auto result = py::reinterpret_steal<py::object>(
        callback(PyCFunction_GET_SELF(add.ptr()), args, 1, kwnames.ptr()));
    if (!result) {
        throw py::error_already_set();
    }
    return result.cast<int>() == 5;
}

extern "C" npy_bool checked_equiv_types(PyArray_Descr *lhs, PyArray_Descr *rhs) {
    return PyArray_EquivTypes(lhs, rhs);
}

extern "C" int checked_descr_converter(PyObject *value, PyArray_Descr **out) {
    return PyArray_DescrConverter(value, out);
}

static_assert(std::is_same_v<decltype(&checked_equiv_types), decltype(&PyArray_EquivTypes)>);
static_assert(
    std::is_same_v<decltype(&checked_descr_converter), decltype(&PyArray_DescrConverter)>);

void install_numpy_targets() {
    if (_import_array() < 0) {
        throw py::error_already_set();
    }

    // Copy through PyArray_SetBaseObject (282), the last slot read by npy_api
    // with the full CPython API. Use typed forwarding functions for the two
    // slots under test so Clang can check the actual pybind11 call sites.
    static std::array<void *, 283> slots;
    std::copy_n(PyArray_API, slots.size(), slots.begin());
    slots[174] = reinterpret_cast<void *>(&checked_descr_converter);
    slots[182] = reinterpret_cast<void *>(&checked_equiv_types);
    py::detail::import_numpy_core_submodule("multiarray").attr("_ARRAY_API")
        = py::capsule(slots.data());
}

bool check_numpy_equiv_types() {
    const auto np = py::module_::import("numpy");
    const auto ints = np.attr("empty")(0, "int64");
    const auto floats = np.attr("empty")(0, "float64");
    return py::isinstance<py::array_t<std::int64_t>>(ints)
           && !py::isinstance<py::array_t<std::int64_t>>(floats);
}

bool check_numpy_descr_converter() {
    const auto dtype = py::dtype("float64");
    if (dtype.kind() != 'f' || dtype.itemsize() != 8) {
        return false;
    }
    try {
        (void) py::dtype("invalid-dtype");
    } catch (const py::error_already_set &error) {
        return error.matches(PyExc_TypeError);
    }
    return false;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Pass the Python executable and dispatcher, numpy-equiv or numpy-converter\n";
        return 2;
    }
    const std::string_view test = argv[2];
    py::scoped_interpreter interpreter{true, 1, argv + 1};
    try {
        bool passed = false;
        if (test == "dispatcher") {
            passed = check_dispatcher();
        } else if (test == "numpy-equiv" || test == "numpy-converter") {
            install_numpy_targets();
            passed = test == "numpy-equiv" ? check_numpy_equiv_types()
                                           : check_numpy_descr_converter();
        } else {
            std::cerr << "Unknown test " << test << '\n';
            return 2;
        }
        std::cout << test << (passed ? " passed\n" : " failed\n");
        return passed ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << test << " failed: " << error.what() << '\n';
        return 1;
    }
}
