/*
    tests/test_local_bindings.cpp -- tests the py::module_local class feature which makes a class
                                     binding local to the module in which it is defined.

    Copyright (c) 2017 Jason Rhinelander <jason@imaginary.ca>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "local_bindings.h"
#include "pybind11_tests.h"

#include <cstdint>
#include <numeric>
#include <utility>

TEST_SUBMODULE(local_bindings, m) {
    // test_load_external
    m.def("load_external1", [](ExternalType1 &e) { return e.i; });
    m.def("load_external2", [](ExternalType2 &e) { return e.i; });
    m.def("load_external3", [](ExternalType3 &e) { return e.i; });

    struct SharedKeepAlive {
        std::shared_ptr<int> contents;
        int value() const { return contents ? *contents : -20251012; }
        long use_count() const { return contents.use_count(); }
    };
    py::class_<SharedKeepAlive>(m, "SharedKeepAlive")
        .def_property_readonly("value", &SharedKeepAlive::value)
        .def_property_readonly("use_count", &SharedKeepAlive::use_count);
    m.def("load_external2_shared", [](const std::shared_ptr<ExternalType2> &p) {
        return SharedKeepAlive{std::shared_ptr<int>(p, &p->i)};
    });
    m.def("load_external3_shared", [](const std::shared_ptr<ExternalType3> &p) {
        return SharedKeepAlive{std::shared_ptr<int>(p, &p->i)};
    });
    m.def("load_external1_unique", [](std::unique_ptr<ExternalType1> p) { return p->i; });
    m.def("load_external3_unique", [](std::unique_ptr<ExternalType3> p) { return p->i; });

    // Aspects of set_foreign_holder that are not covered:
    // - loading a foreign instance into a custom holder should fail
    // - we're only covering the case where the local module doesn't know
    //   about the type; the paths where it does (e.g., if both global and
    //   foreign-module-local bindings exist for the same type) should work
    //   the same way (they use the same code so they very likely do)

    // test_local_bindings
    // Register a class with py::module_local:
    bind_local<LocalType, -1>(m, "LocalType", py::module_local()).def("get3", [](LocalType &t) {
        return t.i + 3;
    });

    m.def("local_value", [](LocalType &l) { return l.i; });

    // test_cross_module_legacy_handle_base
    struct PolymorphicSibling : LegacyHandleBase {
        virtual ~PolymorphicSibling() = default;
    };
    // Defer the typed registration so Python can test the handle-bound child before
    // and after the new sibling changes the shared base's registration metadata.
    m.def("register_polymorphic_sibling",
          [m]() { py::class_<PolymorphicSibling, LegacyHandleBase>(m, "PolymorphicSibling"); });
    // Exercise the native subtype load directly, with conversion fallbacks disabled.
    m.def(
        "load_legacy_handle_base",
        [](const LegacyHandleBase &base) { return base.value; },
        py::arg("base").noconvert());

    // test_handle_child_registry_compatible_with_legacy_cleanup
    struct RegistryBase {
        int value = 42;
    };
    struct RegistryParent : RegistryBase {
        virtual ~RegistryParent() = default;
    };
    struct RegistryHandleChild : RegistryParent {};
    py::class_<RegistryBase, std::shared_ptr<RegistryBase>>(m, "RegistryBase");
    py::class_<RegistryParent, RegistryBase, std::shared_ptr<RegistryParent>> registry_parent(
        m, "RegistryParent");
    py::class_<RegistryHandleChild, std::shared_ptr<RegistryHandleChild>>(
        m, "RegistryHandleChild", py::handle(registry_parent))
        .def(py::init<>());

    m.def("retain_registry_child", [](const std::shared_ptr<RegistryHandleChild> &child) {
        auto *complete = child.get();
        auto *base = static_cast<RegistryBase *>(complete);

        // The older deallocator enters its base walk only for non-simple ancestry
        // and follows only registered casts with exact C++ type-info pointer keys.
        // Model that lookup on this fixture's two edges without using the current
        // traversal, since a newer traversal and cleanup can agree with each other.
        auto legacy_upcast = [](void *ptr,
                                const py::detail::type_info *from,
                                const py::detail::type_info *to) -> void * {
            for (const auto &cast : to->implicit_casts) {
                if (cast.first == from->cpptype) {
                    return cast.second(ptr);
                }
            }
            return nullptr;
        };
        auto *child_info = py::detail::get_type_info(typeid(RegistryHandleChild), true);
        auto *parent_info = py::detail::get_type_info(typeid(RegistryParent), true);
        auto *base_info = py::detail::get_type_info(typeid(RegistryBase), true);
        bool legacy_reaches_base = false;
        if (!child_info->simple_ancestors) {
            if (auto *parent = legacy_upcast(complete, child_info, parent_info)) {
                legacy_reaches_base = legacy_upcast(parent, parent_info, base_info) == base;
            }
        }

        // Keep the C++ object alive independently of the Python wrapper so the
        // two addresses remain valid to query after the wrapper is destroyed.
        auto owner = py::capsule(new std::shared_ptr<RegistryHandleChild>(child), [](void *p) {
            delete static_cast<std::shared_ptr<RegistryHandleChild> *>(p);
        });
        const bool base_has_offset
            = static_cast<const void *>(complete) != static_cast<const void *>(base);
        return py::make_tuple(std::move(owner), base_has_offset, legacy_reaches_base);
    });
    m.def("count_child_registry_entries", [](const py::capsule &owner) {
        auto *child = owner.get_pointer<std::shared_ptr<RegistryHandleChild>>()->get();
        const auto count_entries = [](void *ptr) {
            return py::detail::with_instance_map(
                ptr, [ptr](const py::detail::instance_map &map) { return map.count(ptr); });
        };
        return py::make_tuple(count_entries(child),
                              count_entries(static_cast<RegistryBase *>(child)));
    });

    // test_nonlocal_failure
    // The main pybind11 test module is loaded first, so this registration will succeed (the second
    // one, in pybind11_cross_module_tests.cpp, is designed to fail):
    bind_local<NonLocalType, 0>(m, "NonLocalType")
        .def(py::init<int>())
        .def("get", [](LocalType &i) { return i.i; });

    // test_duplicate_local
    // py::module_local declarations should be visible across compilation units that get linked
    // together; this tries to register a duplicate local.  It depends on a definition in
    // test_class.cpp and should raise a runtime error from the duplicate definition attempt.  If
    // test_class isn't available it *also* throws a runtime error (with "test_class not enabled"
    // as value).
    m.def("register_local_external", [m]() {
        auto main = py::module_::import("pybind11_tests");
        if (py::hasattr(main, "class_")) {
            bind_local<LocalExternal, 7>(m, "LocalExternal", py::module_local());
        } else {
            throw std::runtime_error("test_class not enabled");
        }
    });

    // test_stl_bind_local
    // stl_bind.h binders defaults to py::module_local if the types are local or converting:
    py::bind_vector<LocalVec>(m, "LocalVec");
    py::bind_map<LocalMap>(m, "LocalMap");
    // and global if the type (or one of the types, for the map) is global:
    py::bind_vector<NonLocalVec>(m, "NonLocalVec");
    py::bind_map<NonLocalMap>(m, "NonLocalMap");

    // test_stl_bind_global
    // They can, however, be overridden to global using `py::module_local(false)`:
    bind_local<NonLocal2, 10>(m, "NonLocal2");
    py::bind_vector<LocalVec2>(m, "LocalVec2", py::module_local());
    py::bind_map<NonLocalMap2>(m, "NonLocalMap2", py::module_local(false));

    // test_mixed_local_global
    // We try this both with the global type registered first and vice versa (the order shouldn't
    // matter).
    m.def("register_mixed_global", [m]() {
        bind_local<MixedGlobalLocal, 100>(m, "MixedGlobalLocal", py::module_local(false));
    });
    m.def("register_mixed_local", [m]() {
        bind_local<MixedLocalGlobal, 1000>(m, "MixedLocalGlobal", py::module_local());
    });
    m.def("get_mixed_gl", [](int i) { return MixedGlobalLocal(i); });
    m.def("get_mixed_lg", [](int i) { return MixedLocalGlobal(i); });

    // test_internal_locals_differ
    m.def("local_cpp_types_addr",
          []() { return (uintptr_t) &py::detail::get_local_internals().registered_types_cpp; });

    // test_stl_caster_vs_stl_bind
    m.def("load_vector_via_caster",
          [](std::vector<int> v) { return std::accumulate(v.begin(), v.end(), 0); });

    // test_cross_module_calls
    m.def("return_self", [](LocalVec *v) { return v; });
    m.def("return_copy", [](const LocalVec &v) { return LocalVec(v); });

    class Cat : public pets::Pet {
    public:
        explicit Cat(std::string name) : Pet(std::move(name)) {}
    };
    py::class_<pets::Pet>(m, "Pet", py::module_local()).def("get_name", &pets::Pet::name);
    // Binding for local extending class:
    py::class_<Cat, pets::Pet>(m, "Cat").def(py::init<std::string>());
    m.def("pet_name", [](pets::Pet &p) { return p.name(); });

    py::class_<MixGL>(m, "MixGL").def(py::init<int>());
    m.def("get_gl_value", [](MixGL &o) { return o.i + 10; });

    py::class_<MixGL2>(m, "MixGL2").def(py::init<int>());
}
