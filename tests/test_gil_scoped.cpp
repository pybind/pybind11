/*
    tests/test_gil_scoped.cpp -- acquire and release gil

    Copyright (c) 2017 Borja Zarco (Google LLC) <bzarco@google.com>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

#include <pybind11/functional.h>

#include "pybind11_tests.h"

#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#define CROSS_MODULE(Function)                                                                    \
    auto cm = py::module_::import("cross_module_gil_utils");                                      \
    auto target = reinterpret_cast<void (*)()>(PyLong_AsVoidPtr(cm.attr(Function).ptr()));

class VirtClass {
public:
    virtual ~VirtClass() = default;
    VirtClass() = default;
    VirtClass(const VirtClass &) = delete;
    virtual void virtual_func() {}
    virtual void pure_virtual_func() = 0;
};

class SlowInit {
public:
    explicit SlowInit(int) {}
};

static bool gil_held() {
#if defined(Py_LIMITED_API)
    // This is safe to call without an attached thread state.
    return PyThreadState_GetDict() != nullptr;
#elif defined(PYPY_VERSION) || defined(GRAALVM_PYTHON)
    return PyGILState_Check() != 0;
#else
    // CPython makes PyGILState_Check always return 1 after a subinterpreter was created.
    return py::detail::get_thread_state_unchecked() != nullptr;
#endif
}

class PyVirtClass : public VirtClass {
    void virtual_func() override { PYBIND11_OVERRIDE(void, VirtClass, virtual_func, ); }
    void pure_virtual_func() override {
        PYBIND11_OVERRIDE_PURE(void, VirtClass, pure_virtual_func, );
    }
};

TEST_SUBMODULE(gil_scoped, m) {
    m.attr("defined_THREAD_SANITIZER") =
#if defined(THREAD_SANITIZER)
        true;
#else
        false;
#endif

    m.def("intentional_deadlock",
          []() { std::thread([]() { py::gil_scoped_acquire gil_acquired; }).join(); });

    // The tests below return whether the GIL is held after the disarmed scope
    // ends. If disarm() does not work, they skip the cleanup to fail, not hang.
    m.def("test_release_disarm", []() {
        PyThreadState *tstate = PyThreadState_Get();
        {
            py::gil_scoped_release no_gil;
            no_gil.disarm();
        }
        bool held = gil_held();
        if (!held) {
            PyEval_RestoreThread(tstate);
        }
        return held;
    });

    m.def("test_acquire_disarm", []() {
        bool held = false;
        py::gil_scoped_release no_gil;
        // A new thread, so that the acquire creates the thread state.
        std::thread([&held]() {
            {
                py::gil_scoped_acquire gil;
                gil.disarm();
            }
            held = gil_held();
            if (held) {
                // Do the cleanup that the disarmed destructor skipped.
#if defined(PYBIND11_SIMPLE_GIL_MANAGEMENT)
                PyGILState_Release(PyGILState_UNLOCKED);
#else
                PyThreadState_DeleteCurrent();
#endif
            }
        }).join();
        return held;
    });

    py::class_<VirtClass, PyVirtClass>(m, "VirtClass")
        .def(py::init<>())
        .def("virtual_func", &VirtClass::virtual_func)
        .def("pure_virtual_func", &VirtClass::pure_virtual_func)
        .def("pure_virtual_func_gil_released",
             &VirtClass::pure_virtual_func,
             py::call_guard<py::gil_scoped_release>());

    m.def("test_pybind11_fail_gil_released", [](bool use_string) {
        py::gil_scoped_release no_gil;
        if (use_string) {
            py::pybind11_fail(std::string("pybind11_fail without GIL"));
        }
        py::pybind11_fail("pybind11_fail without GIL");
    });

    m.def("test_pybind11_fail_no_thread_state", []() {
        std::exception_ptr error;
        {
            py::gil_scoped_release no_gil;
            std::thread([&error]() {
                try {
                    py::pybind11_fail("pybind11_fail without thread state");
                } catch (const std::runtime_error &) {
                    error = std::current_exception();
                }
            }).join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    });

    m.def("test_pybind11_fail_other_thread_holds_gil", []() {
        std::exception_ptr error;
        {
            struct ClearPythonError {
                ~ClearPythonError() { PyErr_Clear(); }
            } clear_python_error;
            // Before CPython 3.12, an unattached thread can see this thread's state.
            PyErr_SetString(PyExc_ValueError, "main thread error");
            std::thread([&error]() {
                try {
                    py::pybind11_fail("pybind11_fail while another thread holds GIL");
                } catch (const std::runtime_error &) {
                    error = std::current_exception();
                }
            }).join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    });

    py::class_<SlowInit>(m, "SlowInit")
        .def(py::init([](int state) {
                 // Sleep to widen the window in which `init_instance` runs with the GIL
                 // released by the call_guard, making the instance-map race (without the
                 // `init_instance` GIL-acquire fix) much more likely to surface.
                 std::this_thread::sleep_for(std::chrono::milliseconds(1));
                 return std::unique_ptr<SlowInit>(new SlowInit(state));
             }),
             py::call_guard<py::gil_scoped_release>());

    m.def("test_callback_py_obj", [](py::object &func) { func(); });
    m.def("test_callback_std_func", [](const std::function<void()> &func) { func(); });
    m.def("test_callback_virtual_func", [](VirtClass &virt) { virt.virtual_func(); });
    m.def("test_callback_pure_virtual_func", [](VirtClass &virt) { virt.pure_virtual_func(); });
    m.def("test_cross_module_gil_released", []() {
        CROSS_MODULE("gil_acquire_funcaddr")
        py::gil_scoped_release gil_release;
        target();
    });
    m.def("test_cross_module_gil_acquired", []() {
        CROSS_MODULE("gil_acquire_funcaddr")
        py::gil_scoped_acquire gil_acquire;
        target();
    });
    m.def("test_cross_module_gil_inner_custom_released", []() {
        CROSS_MODULE("gil_acquire_inner_custom_funcaddr")
        py::gil_scoped_release gil_release;
        target();
    });
    m.def("test_cross_module_gil_inner_custom_acquired", []() {
        CROSS_MODULE("gil_acquire_inner_custom_funcaddr")
        py::gil_scoped_acquire gil_acquire;
        target();
    });
    m.def("test_cross_module_gil_inner_pybind11_released", []() {
        CROSS_MODULE("gil_acquire_inner_pybind11_funcaddr")
        py::gil_scoped_release gil_release;
        target();
    });
    m.def("test_cross_module_gil_inner_pybind11_acquired", []() {
        CROSS_MODULE("gil_acquire_inner_pybind11_funcaddr")
        py::gil_scoped_acquire gil_acquire;
        target();
    });
    m.def("test_cross_module_gil_nested_custom_released", []() {
        CROSS_MODULE("gil_acquire_nested_custom_funcaddr")
        py::gil_scoped_release gil_release;
        target();
    });
    m.def("test_cross_module_gil_nested_custom_acquired", []() {
        CROSS_MODULE("gil_acquire_nested_custom_funcaddr")
        py::gil_scoped_acquire gil_acquire;
        target();
    });
    m.def("test_cross_module_gil_nested_pybind11_released", []() {
        CROSS_MODULE("gil_acquire_nested_pybind11_funcaddr")
        py::gil_scoped_release gil_release;
        target();
    });
    m.def("test_cross_module_gil_nested_pybind11_acquired", []() {
        CROSS_MODULE("gil_acquire_nested_pybind11_funcaddr")
        py::gil_scoped_acquire gil_acquire;
        target();
    });
    m.def("test_release_acquire", [](const py::object &obj) {
        py::gil_scoped_release gil_released;
        py::gil_scoped_acquire gil_acquired;
        return py::str(obj);
    });
    m.def("test_nested_acquire", [](const py::object &obj) {
        py::gil_scoped_release gil_released;
        py::gil_scoped_acquire gil_acquired_outer;
        py::gil_scoped_acquire gil_acquired_inner;
        return py::str(obj);
    });
    m.def("test_multi_acquire_release_cross_module", [](unsigned bits) {
        py::set internals_ids;
        internals_ids.add(PYBIND11_INTERNALS_ID);
        {
            py::gil_scoped_release gil_released;
            auto thread_f = [bits, &internals_ids]() {
                py::gil_scoped_acquire gil_acquired;
                auto cm = py::module_::import("cross_module_gil_utils");
                auto target = reinterpret_cast<std::string (*)(unsigned)>(
                    PyLong_AsVoidPtr(cm.attr("gil_multi_acquire_release_funcaddr").ptr()));
                std::string cm_internals_id = target(bits >> 3);
                internals_ids.add(cm_internals_id);
            };
            if ((bits & 0x1u) != 0u) {
                thread_f();
            }
            if ((bits & 0x2u) != 0u) {
                std::thread non_python_thread(thread_f);
                non_python_thread.join();
            }
            if ((bits & 0x4u) != 0u) {
                thread_f();
            }
        }
        return internals_ids;
    });
}
