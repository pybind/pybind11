// Copyright (c) 2022-2025 The pybind Community.
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#pragma once

#include "../pytypes.h"
#include "common.h"
#include "internals.h"

#include <cassert>
#include <string>
#include <typeindex>
#include <unordered_map>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)
PYBIND11_NAMESPACE_BEGIN(detail)

// This is a separate function only to enable easy unit testing.
inline std::string
native_enum_missing_finalize_error_message(const std::string &enum_name_encoded) {
    return "pybind11::native_enum<...>(\"" + enum_name_encoded + "\", ...): MISSING .finalize()";
}

// Internals for pybind11::native_enum; one native_enum_data object exists
// inside each pybind11::native_enum and lives only for the duration of the
// native_enum binding statement.
class native_enum_data {
public:
    native_enum_data(handle parent_scope_,
                     const char *enum_name,
                     const char *native_type_name,
                     const char *class_doc,
                     const native_enum_record &enum_record_)
        : enum_name_encoded{enum_name}, native_type_name_encoded{native_type_name},
          enum_type_index{*enum_record_.cpptype},
          parent_scope(reinterpret_borrow<object>(parent_scope_)), enum_name{enum_name},
          native_type_name{native_type_name}, class_doc(class_doc), export_values_flag{false},
          finalize_needed{false} {
        // Create the enum record capsule. It will be installed on the enum
        // type object during finalize(). Its destructor removes the enum
        // mapping from our internals, so that we won't try to convert to an
        // enum type that's been destroyed.
        enum_record = capsule(
            new native_enum_record{enum_record_},
            native_enum_record::attribute_name(),
            +[](void *record_) {
                auto *record = static_cast<native_enum_record *>(record_);
                with_internals([&](internals &internals) {
                    internals.native_enum_type_map.erase(*record->cpptype);
                });
                delete record;
            });
    }

    void finalize();

    native_enum_data(const native_enum_data &) = delete;
    native_enum_data &operator=(const native_enum_data &) = delete;

#if !defined(NDEBUG)
    // This dtor cannot easily be unit tested because it terminates the process.
    ~native_enum_data() {
        if (finalize_needed) {
            pybind11_fail(native_enum_missing_finalize_error_message(enum_name_encoded));
        }
    }
#endif

protected:
    void disarm_finalize_check(const char *error_context) {
        if (!finalize_needed) {
            pybind11_fail("pybind11::native_enum<...>(\"" + enum_name_encoded
                          + "\"): " + error_context);
        }
        finalize_needed = false;
    }

    void arm_finalize_check() {
        assert(!finalize_needed); // Catch redundant calls.
        finalize_needed = true;
    }

    std::string enum_name_encoded;
    std::string native_type_name_encoded;
    std::type_index enum_type_index;

private:
    object parent_scope;
    str enum_name;
    str native_type_name;
    std::string class_doc;
    capsule enum_record;

protected:
    list members;
    list member_docs;
    bool export_values_flag : 1; // Attention: It is best to keep the bools together.

private:
    bool finalize_needed : 1;
};

handle global_internals_native_enum_type_map_get_item(const std::type_index &enum_type_index);

bool global_internals_native_enum_type_map_contains(const std::type_index &enum_type_index);

object import_or_getattr(const std::string &fully_qualified_name,
                         const std::string &append_to_exception_message);

PYBIND11_NAMESPACE_END(detail)
PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)

#ifndef PYBIND11_PRECOMPILED
#    include "native_enum_data-inl.h" // IWYU pragma: export
#endif
