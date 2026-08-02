// Copyright (c) 2024-2025 The Pybind Development Team.
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

// For background see the description of PR google/pybind11clif#30099.

#pragma once

#include <pybind11/attr.h>
#include <pybind11/pytypes.h>

#include "../cast.h"
#include "common.h"
#include "internals.h"

#include <cassert>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)
PYBIND11_NAMESPACE_BEGIN(detail)

struct function_record_PyObject {
#if !defined(PYBIND11_OPAQUE_PYOBJECT)
    PyObject_HEAD
#endif
    function_record *cpp_func_rec;
};

inline function_record_PyObject *function_record_data(PyObject *obj) {
    return type_data<function_record_PyObject>(obj);
}

PYBIND11_NAMESPACE_BEGIN(function_record_PyTypeObject_methods)
void tp_dealloc_impl(PyObject *self); // Defined in pybind11-inl.h
PYBIND11_NAMESPACE_END(function_record_PyTypeObject_methods)

PyTypeObject *get_function_record_PyTypeObject();

// This works across extension modules. Note that tp_name is versioned.
bool function_record_PyTypeObject_name_matches(PyTypeObject *obj_type);

bool is_function_record_PyObject(PyObject *obj);

function_record *function_record_ptr_from_PyObject(PyObject *obj);

// The `self` of cpp_function::dispatcher() is always the function_record_PyObject that was
// created for that dispatcher in cpp_function::initialize_generic(), so the type check can be
// skipped. is_function_record_PyObject() is deliberately not used here: it calls
// get_function_record_PyTypeObject(), which acquires the internals lock on every call.
inline function_record *function_record_ptr_from_dispatcher_self(PyObject *self) {
    assert(self != nullptr);
    assert(PyType_Check(self) == 0);
    assert(function_record_PyTypeObject_name_matches(Py_TYPE(self)));
    return function_record_data(self)->cpp_func_rec;
}

object function_record_PyObject_New();

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)

#ifndef PYBIND11_PRECOMPILED
#    include "function_record_pyobject-inl.h" // IWYU pragma: export
#endif
