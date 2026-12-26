/*
    pybind11/attr-inl.h: Out-of-line definitions for attr.h

    Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

// Every function defined here must start with PYBIND11_INLINE (or
// PYBIND11_NOINLINE_ATTR PYBIND11_INLINE). In the default header-only mode this file is
// included at the bottom of attr.h; when PYBIND11_PRECOMPILED is defined it is only
// compiled into the pybind11 static library (see src/).

#pragma once

#include "attr.h"

#include <string>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)
PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_NOINLINE_ATTR PYBIND11_INLINE type_record::type_record()
    : multiple_inheritance(false), dynamic_attr(false), buffer_protocol(false),
      module_local(false), is_final(false), release_gil_before_calling_cpp_dtor(false) {}

PYBIND11_INLINE void type_record::check_holder_compat(const type_info &base_info) const {
    // Check unique/non-unique pairs first to preserve the legacy diagnostic.
    bool this_has_unique_ptr_holder = (holder_enum_v == holder_enum_t::std_unique_ptr);
    bool base_has_unique_ptr_holder = (base_info.holder_enum_v == holder_enum_t::std_unique_ptr);
    if (this_has_unique_ptr_holder != base_has_unique_ptr_holder) {
        auto tname = clean_type_id(base_info.cpptype->name());
        pybind11_fail("generic_type: type \"" + std::string(name) + "\" "
                      + (this_has_unique_ptr_holder ? "does not have" : "has")
                      + " a non-default holder type while its base \"" + tname + "\" "
                      + (base_has_unique_ptr_holder ? "does not" : "does"));
    }

    // A derived binding can opt in to leaf-first migration from a shared-held base.
    if (allow_unsafe_holder_mismatch && holder_enum_v == holder_enum_t::smart_holder
        && base_info.holder_enum_v == holder_enum_t::std_shared_ptr) {
        return;
    }

    const auto holder_name = [](holder_enum_t holder) -> const char * {
        switch (holder) {
            case holder_enum_t::std_unique_ptr:
                return "std::unique_ptr";
            case holder_enum_t::std_shared_ptr:
                return "std::shared_ptr";
            case holder_enum_t::smart_holder:
                return "py::smart_holder";
            default:
                return nullptr;
        }
    };
    const char *this_holder = holder_name(holder_enum_v);
    const char *base_holder = holder_name(base_info.holder_enum_v);
    if (holder_enum_v != base_info.holder_enum_v && this_holder && base_holder) {
        pybind11_fail("generic_type: type \"" + std::string(name) + "\" uses " + this_holder
                      + " as its holder type while its base \""
                      + clean_type_id(base_info.cpptype->name()) + "\" uses " + base_holder);
    }
}

PYBIND11_NOINLINE_ATTR PYBIND11_INLINE void type_record::add_base(const std::type_info &base,
                                                                  void *(*caster)(void *) ) {
    auto *base_info = detail::get_type_info(base, false);
    if (!base_info) {
        std::string tname(base.name());
        detail::clean_type_id(tname);
        pybind11_fail("generic_type: type \"" + std::string(name)
                      + "\" referenced unknown base type \"" + tname + "\"");
    }

    check_holder_compat(*base_info);

    bases.append(reinterpret_cast<PyObject *>(base_info->type));

#if defined(Py_LIMITED_API)
    dynamic_attr |= type_dictoffset(base_info->type) != 0;
#elif defined(PYBIND11_BACKWARD_COMPATIBILITY_TP_DICTOFFSET)
    dynamic_attr |= base_info->type->tp_dictoffset != 0;
#else
    dynamic_attr |= (PyType_GetFlags(base_info->type) & Py_TPFLAGS_MANAGED_DICT) != 0;
#endif

    if (caster) {
        base_info->implicit_casts.emplace_back(type, caster);
    }
}

PYBIND11_INLINE void type_record::add_base(handle base) {
    if (base && PyType_Check(base.ptr())) {
        if (auto *base_info = get_type_info(reinterpret_cast<PyTypeObject *>(base.ptr()))) {
            check_holder_compat(*base_info);
        }
    }
    bases.append(base);
}

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
