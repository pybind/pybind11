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

[[noreturn]] PYBIND11_NOINLINE_ATTR PYBIND11_INLINE void pybind11_fail(const char *reason) {
    assert(!PyErr_Occurred());
    throw std::runtime_error(reason);
}

[[noreturn]] PYBIND11_NOINLINE_ATTR PYBIND11_INLINE void pybind11_fail(const std::string &reason) {
    assert(!PyErr_Occurred());
    throw std::runtime_error(reason);
}

PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_INLINE bool is_python_version_compatible(const char *compiled_ver,
                                                  const char *runtime_ver) {
    const std::string compiled(compiled_ver != nullptr ? compiled_ver : "");
    const std::string runtime(runtime_ver != nullptr ? runtime_ver : "");
    return runtime.compare(0, compiled.size(), compiled) == 0
           && !(runtime.size() > compiled.size() && runtime[compiled.size()] >= '0'
                && runtime[compiled.size()] <= '9');
}

#if !defined(Py_LIMITED_API)
PYBIND11_INLINE bool check_python_version(const char *compiled_ver) {
    const char *runtime_ver = Py_GetVersion();
    if (!is_python_version_compatible(compiled_ver, runtime_ver)) {
        PyErr_Format(PyExc_ImportError,
                     "Python version mismatch: module was compiled for Python %s, "
                     "but the interpreter version is incompatible: %s.",
                     compiled_ver != nullptr ? compiled_ver : "<unknown>",
                     runtime_ver != nullptr ? runtime_ver : "<unknown>");
        return false;
    }
    return true;
}
#else
// A stable-ABI module runs on every CPython from the Py_LIMITED_API version on (abi3).
PYBIND11_INLINE bool check_python_version(unsigned long want_major, unsigned long want_minor) {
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
    return true;
}
#endif

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
