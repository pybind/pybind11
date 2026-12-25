/*
    pybind11/detail/cpp_conduit-inl.h: Out-of-line definitions for cpp_conduit.h

    Copyright (c) 2024 The pybind Community.
*/

// Every function defined here must start with PYBIND11_INLINE (or
// PYBIND11_NOINLINE_ATTR PYBIND11_INLINE). In the default header-only mode this file is
// included at the bottom of cpp_conduit.h; when PYBIND11_PRECOMPILED is defined it is only
// compiled into the pybind11 static library (see src/).

#pragma once

#include "../conduit/pybind11_platform_abi_id.h"
#include "cpp_conduit.h"

#include <typeinfo>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)
PYBIND11_NAMESPACE_BEGIN(detail)

// True for types registered with these internals, and for types that derive from one and have
// been seen by all_type_info() already. The registry lookup is what every module sharing the
// internals agrees on; comparing tp_new against this module's pybind11_object_new would fail
// for types whose base was created by another module.
PYBIND11_INLINE bool type_is_managed_by_our_internals(PyTypeObject *type_obj) {
    return with_internals([type_obj](internals &internals) {
        auto it = internals.registered_types_py.find(type_obj);
        return it != internals.registered_types_py.end() && !it->second.empty();
    });
}

// True for types bound directly with these internals (`py::class_`), excluding Python subclasses
// whose base-type information is only cached here.
PYBIND11_INLINE bool type_is_directly_registered_in_our_internals(PyTypeObject *type_obj) {
    return with_internals([type_obj](internals &internals) {
        auto it = internals.registered_types_py.find(type_obj);
        return it != internals.registered_types_py.end() && it->second.size() == 1
               && it->second[0]->type == type_obj;
    });
}

PYBIND11_INLINE bool is_instance_method_of_type(PyTypeObject *type_obj, PyObject *attr_name) {
    auto descr = type_lookup(type_obj, attr_name);
    return descr && PYBIND11_INSTANCE_METHOD_CHECK(descr.ptr());
}

PYBIND11_INLINE object try_get_cpp_conduit_method(PyObject *obj) {
    if (PyType_Check(obj)) {
        return object();
    }
    PyTypeObject *type_obj = Py_TYPE(obj);
    str attr_name("_pybind11_conduit_v1_");
    bool assumed_to_be_callable = false;
    if (type_is_managed_by_our_internals(type_obj)) {
        if (!is_instance_method_of_type(type_obj, attr_name.ptr())) {
            return object();
        }
        assumed_to_be_callable = true;
    }
    PyObject *method = PyObject_GetAttr(obj, attr_name.ptr());
    if (method == nullptr) {
        PyErr_Clear();
        return object();
    }
    if (!assumed_to_be_callable && PyCallable_Check(method) == 0) {
        Py_DECREF(method);
        return object();
    }
    return reinterpret_steal<object>(method);
}

PYBIND11_INLINE void *
try_raw_pointer_ephemeral_from_cpp_conduit(handle src, const std::type_info *cpp_type_info) {
    object method = try_get_cpp_conduit_method(src.ptr());
    if (method) {
        capsule cpp_type_info_capsule(const_cast<void *>(static_cast<const void *>(cpp_type_info)),
                                      typeid(std::type_info).name());
        object cpp_conduit = method(bytes(PYBIND11_PLATFORM_ABI_ID),
                                    cpp_type_info_capsule,
                                    bytes("raw_pointer_ephemeral"));
        if (isinstance<capsule>(cpp_conduit)) {
            // The capsule name is the second layer of protection against C++ ABI mismatches
            // (see conduit/pybind11_conduit_v1.h): the pointer is only meaningful as
            // `cpp_type_info` if the producer labeled it with that type's name. Anything
            // else, including a capsule handed over by arbitrary Python code, is not it.
            void *raw_ptr = PyCapsule_GetPointer(cpp_conduit.ptr(), cpp_type_info->name());
            if (raw_ptr == nullptr) {
                PyErr_Clear();
            }
            return raw_ptr;
        }
    }
    return nullptr;
}

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
