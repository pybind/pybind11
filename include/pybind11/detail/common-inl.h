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

PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
