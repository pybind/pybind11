/*
    pybind11/detail/common-inl.h: Out-of-line definitions for common.h

    Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

// Every function defined here must start with PYBIND11_INLINE (or
// PYBIND11_NOINLINE_ATTR PYBIND11_INLINE). In the default header-only mode this file is
// included at the bottom of common.h; when PYBIND11_PRECOMPILED is defined it is only
// compiled into the pybind11 static library (see src/).

#pragma once

#include "common.h"

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)

#if !defined(NDEBUG)
PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_INLINE bool has_attached_thread_state() {
#    if defined(PYPY_VERSION) || defined(GRAALVM_PYTHON)
    // Check GIL ownership directly: on PyPy, Py_IsInitialized() acquires the GIL via cpyext.
    return PyGILState_Check() != 0;
#    else
    if (Py_IsInitialized() == 0) {
        return false;
    }
#        if defined(Py_LIMITED_API)
    // pybind11's limited API requires CPython 3.12+, with thread-local thread state.
    // This is safe to call without an attached thread state.
    return PyThreadState_GetDict() != nullptr;
#        elif PY_VERSION_HEX < 0x030C0000
    // Before CPython 3.12, the current thread state is shared across threads.
    auto *tstate = _PyThreadState_UncheckedGet();
    return tstate != nullptr && tstate == PyGILState_GetThisThreadState();
#        elif PY_VERSION_HEX < 0x030D0000
    return _PyThreadState_UncheckedGet() != nullptr;
#        else
    return PyThreadState_GetUnchecked() != nullptr;
#        endif
#    endif
}

PYBIND11_NAMESPACE_END(detail)
#endif

[[noreturn]] PYBIND11_NOINLINE_ATTR PYBIND11_INLINE void pybind11_fail(const char *reason) {
    assert(!detail::has_attached_thread_state() || PyErr_Occurred() == nullptr);
    throw std::runtime_error(reason);
}

[[noreturn]] PYBIND11_NOINLINE_ATTR PYBIND11_INLINE void pybind11_fail(const std::string &reason) {
    assert(!detail::has_attached_thread_state() || PyErr_Occurred() == nullptr);
    throw std::runtime_error(reason);
}

PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_INLINE bool check_python_version() noexcept {
#if !defined(Py_LIMITED_API)
    const char *compiled_ver
        = PYBIND11_TOSTRING(PY_MAJOR_VERSION) "." PYBIND11_TOSTRING(PY_MINOR_VERSION);
    const char *runtime_ver = Py_GetVersion();
    size_t len = std::strlen(compiled_ver);
    if (std::strncmp(runtime_ver, compiled_ver, len) != 0
        || (runtime_ver[len] >= '0' && runtime_ver[len] <= '9')) {
        PyErr_Format(PyExc_ImportError,
                     "Python version mismatch: module was compiled for Python %s, "
                     "but the interpreter version is incompatible: %s.",
                     compiled_ver,
                     runtime_ver);
        return false;
    }
#else
    // A stable-ABI module runs on every CPython from the Py_LIMITED_API version on (abi3).
    const unsigned long want_major = (Py_LIMITED_API) >> 24;
    const unsigned long want_minor = ((Py_LIMITED_API) >> 16) & 0xFF;
    if ((Py_Version >> 24) != want_major || ((Py_Version >> 16) & 0xFF) < want_minor) {
        PyErr_Format(PyExc_ImportError,
                     "Python version mismatch: module was compiled for the Python "
                     "%lu.%lu stable ABI, but the interpreter version is incompatible: "
                     "%s.",
                     want_major,
                     want_minor,
                     Py_GetVersion());
        return false;
    }
#endif
    return true;
}

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
