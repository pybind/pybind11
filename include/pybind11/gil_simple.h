// Copyright (c) 2016-2025 The Pybind Development Team.
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#pragma once

#include "detail/common.h"

#include <cassert>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)

class gil_scoped_acquire_simple {
    PyGILState_STATE state;
    bool active = true;

public:
    gil_scoped_acquire_simple() : state{PyGILState_Ensure()} {}
    gil_scoped_acquire_simple(const gil_scoped_acquire_simple &) = delete;
    gil_scoped_acquire_simple &operator=(const gil_scoped_acquire_simple &) = delete;

    /// Skip the matching PyGILState_Release() on scope exit, for example
    /// during interpreter shutdown.
    ///
    /// \warning This can leave the thread state attached. If an enclosing
    /// release guard tries to restore its saved state while the thread is
    /// still attached, CPython aborts the process (3.13+) or deadlocks. When
    /// skipping cleanup during shutdown, also disarm any enclosing release
    /// guard that would otherwise restore a saved state.
    PYBIND11_NOINLINE void disarm() { active = false; }

    ~gil_scoped_acquire_simple() {
        if (active) {
            PyGILState_Release(state);
        }
    }
};

class gil_scoped_release_simple {
    PyThreadState *state;
    bool active = true;

public:
    // PRECONDITION: The GIL must be held when this constructor is called.
    gil_scoped_release_simple() {
#if !defined(Py_LIMITED_API) // PyGILState_Check is not part of the stable ABI
        assert(PyGILState_Check());
#endif
        state = PyEval_SaveThread();
    }
    gil_scoped_release_simple(const gil_scoped_release_simple &) = delete;
    gil_scoped_release_simple &operator=(const gil_scoped_release_simple &) = delete;

    /// Skip restoring the saved thread state on scope exit, for example
    /// when the interpreter may be shutting down.
    PYBIND11_NOINLINE void disarm() { active = false; }

    ~gil_scoped_release_simple() {
        if (active) {
            PyEval_RestoreThread(state);
        }
    }
};

PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
