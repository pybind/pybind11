/*
    tests/test_class.cpp -- test py::class_ definitions and basic functionality

    Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

#if defined(__INTEL_COMPILER) && __cplusplus >= 201703L
// Intel compiler requires a separate header file to support aligned new operators
// and does not set the __cpp_aligned_new feature macro.
// This header needs to be included before pybind11.
#    include <aligned_new>
#endif

#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include "constructor_stats.h"
#include "local_bindings.h"
#include "pybind11_tests.h"

#include <utility>

PYBIND11_WARNING_DISABLE_MSVC(4324)
//     warning C4324: structure was padded due to alignment specifier

// test_brace_initialization
struct NoBraceInitialization {
    explicit NoBraceInitialization(std::vector<int> v) : vec{std::move(v)} {}
    template <typename T>
    NoBraceInitialization(std::initializer_list<T> l) : vec(l) {}

    std::vector<int> vec;
};

namespace test_class {
namespace pr4220_tripped_over_this { // PR #4227

template <int>
struct SoEmpty {};

template <typename T>
std::string get_msg(const T &) {
    return "This is really only meant to exercise successful compilation.";
}

using Empty0 = SoEmpty<0x0>;

void bind_empty0(py::module_ &m) {
    py::class_<Empty0>(m, "Empty0").def(py::init<>()).def("get_msg", get_msg<Empty0>);
}

} // namespace pr4220_tripped_over_this

namespace pr5396_forward_declared_class {
class ForwardClass;
class Args : public py::args {};
} // namespace pr5396_forward_declared_class

struct ConvertibleFromAnything {
    ConvertibleFromAnything() = default;
    template <class T>
    // NOLINTNEXTLINE(bugprone-forwarding-reference-overload,google-explicit-constructor)
    ConvertibleFromAnything(T &&) {}
};

template <int I>
struct NamedClass {};

template <int I, typename... Extra>
py::class_<NamedClass<I>>
bind_named_class(py::handle scope, const char *name, const Extra &...extra) {
    return py::class_<NamedClass<I>>(scope, name, extra...)
        .def(py::init<>())
        .def(
            "echo",
            [](NamedClass<I> &self) -> NamedClass<I> & { return self; },
            py::return_value_policy::reference);
}

} // namespace test_class

static_assert(py::detail::is_same_or_base_of<py::args, py::args>::value, "");
static_assert(
    py::detail::is_same_or_base_of<py::args,
                                   test_class::pr5396_forward_declared_class::Args>::value,
    "");
static_assert(!py::detail::is_same_or_base_of<
                  py::args,
                  test_class::pr5396_forward_declared_class::ForwardClass>::value,
              "");

// test_new_bypasses_init
struct NewNoInit {
    int m_data;
    explicit NewNoInit(int data) : m_data(data) {}
    NewNoInit(const NewNoInit &) = default;
    virtual ~NewNoInit() = default;
    int data() const { return m_data; }
    // Virtual on purpose: using a not-yet-constructed instance reads the vtable pointer out of
    // uninitialized storage, which segfaults rather than merely returning a garbage value.
    virtual int v_data() const { return m_data; }
};

// test_failed_old_style_init_does_not_leave_lazy_storage
struct OldStyleInit {
    int m_data;
    explicit OldStyleInit(int data) : m_data(data) {}
    virtual ~OldStyleInit() = default;
    int data() const { return m_data; }
    virtual int v_data() const { return m_data; }
};

#if !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON) && !defined(Py_LIMITED_API)
namespace {
// test_instance_allocation_failure
PyObject *call_with_failing_calloc(PyObject *type) {
    PyMemAllocatorEx orig;
    PyMem_GetAllocator(PYMEM_DOMAIN_MEM, &orig);
    PyMemAllocatorEx failing = orig;
    failing.calloc = [](void *, size_t, size_t) -> void * { return nullptr; };
    PyMem_SetAllocator(PYMEM_DOMAIN_MEM, &failing);
    PyObject *result = PyObject_CallObject(type, nullptr);
    PyMem_SetAllocator(PYMEM_DOMAIN_MEM, &orig);
    return result;
}

// test_type_info_cache_failure
PyObject *call_with_failing_object_alloc(PyObject *type) {
    PyMemAllocatorEx orig;
    PyMem_GetAllocator(PYMEM_DOMAIN_OBJ, &orig);
    PyMemAllocatorEx failing = orig;
    failing.malloc = [](void *, size_t) -> void * { return nullptr; };
    failing.calloc = [](void *, size_t, size_t) -> void * { return nullptr; };
    PyMem_SetAllocator(PYMEM_DOMAIN_OBJ, &failing);
    PyObject *result = PyObject_CallObject(type, nullptr);
    PyMem_SetAllocator(PYMEM_DOMAIN_OBJ, &orig);
    return result;
}
} // namespace
#endif

TEST_SUBMODULE(class_, m) {
    m.def("obj_class_name", [](py::handle obj) { return py::detail::obj_class_name(obj.ptr()); });

#if !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON) && !defined(Py_LIMITED_API)
    // test_instance_allocation_failure
    m.def("call_with_failing_calloc", [](py::handle type) {
        PyObject *result = call_with_failing_calloc(type.ptr());
        if (result == nullptr) {
            throw py::error_already_set();
        }
        return py::reinterpret_steal<py::object>(result);
    });

    // test_type_info_cache_failure
    m.def("call_with_failing_object_alloc", [](py::handle type) {
        PyObject *result = call_with_failing_object_alloc(type.ptr());
        if (result == nullptr) {
            throw py::error_already_set();
        }
        return py::reinterpret_steal<py::object>(result);
    });
    m.def("has_type_info_cache", [](py::handle type) {
        return py::detail::with_internals([type](py::detail::internals &internals) {
            return internals.registered_types_py.count(
                       reinterpret_cast<PyTypeObject *>(type.ptr()))
                   != 0;
        });
    });

#    if PY_VERSION_HEX >= 0x030D0000
    // Returns how many instances of `type` the interpreter saw created and destroyed.
    m.def("ref_events_with_failing_calloc", [](py::handle type) {
        struct Counts {
            PyTypeObject *type;
            int created;
            int destroyed;
        };
        Counts counts{reinterpret_cast<PyTypeObject *>(type.ptr()), 0, 0};
        void *orig_data = nullptr;
        PyRefTracer orig = PyRefTracer_GetTracer(&orig_data);
        PyRefTracer_SetTracer(
            [](PyObject *op, PyRefTracerEvent event, void *data) -> int {
                auto *c = static_cast<Counts *>(data);
                // op is null for PyRefTracer_TRACKER_REMOVED (3.15+)
                if (op != nullptr && Py_TYPE(op) == c->type) {
                    if (event == PyRefTracer_CREATE) {
                        ++c->created;
                    } else if (event == PyRefTracer_DESTROY) {
                        ++c->destroyed;
                    }
                }
                return 0;
            },
            &counts);
        PyObject *result = call_with_failing_calloc(type.ptr());
        PyErr_Clear();
        Py_XDECREF(result);
        PyRefTracer_SetTracer(orig, orig_data);
        return py::make_tuple(counts.created, counts.destroyed);
    });
#    endif
#endif

    // test_instance
    struct NoConstructor {
        NoConstructor() = default;
        NoConstructor(const NoConstructor &) = default;
        NoConstructor(NoConstructor &&) = default;
        static NoConstructor *new_instance() {
            auto *ptr = new NoConstructor();
            print_created(ptr, "via new_instance");
            return ptr;
        }
        ~NoConstructor() { print_destroyed(this); }
    };
    struct NoConstructorNew {
        NoConstructorNew() = default;
        NoConstructorNew(const NoConstructorNew &) = default;
        NoConstructorNew(NoConstructorNew &&) = default;
        static NoConstructorNew *new_instance() {
            auto *ptr = new NoConstructorNew();
            print_created(ptr, "via new_instance");
            return ptr;
        }
        ~NoConstructorNew() { print_destroyed(this); }
    };

    struct DynamicAttr {
        DynamicAttr() = default;
    };

    py::class_<NoConstructor>(m, "NoConstructor")
        .def_static("new_instance", &NoConstructor::new_instance, "Return an instance")
        .def_classmethod(
            "new_instance_seq_id",
            [](py::type &cls) {
                py::int_ seq_id = getattr(cls, "seq_id", py::int_(0));
                cls.attr("seq_id") = seq_id + py::int_(1);
                return NoConstructorNew::new_instance();
            },
            "Returns a new instance and then increment the seq_id")
        .def_classmethod(
            "new_instance_seq_id_arg",
            [](py::type &cls, int unused) {
                py::int_ seq_id = getattr(cls, "seq_id", py::int_(0));
                cls.attr("seq_id") = seq_id + py::int_(1);
                cls.attr("unused") = unused;
                return NoConstructorNew::new_instance();
            },
            py::arg("unused"),
            "Returns a new instance and then increment the seq_id");

    py::class_<NoConstructorNew>(m, "NoConstructorNew")
        .def(py::init([]() { return nullptr; })) // Need a NOOP __init__
        .def_static("__new__",
                    [](const py::object &) { return NoConstructorNew::new_instance(); });

    py::class_<DynamicAttr>(m, "DynamicAttr", py::dynamic_attr()).def(py::init<>());

    // test_pass_unique_ptr
    struct ToBeHeldByUniquePtr {};
    py::class_<ToBeHeldByUniquePtr, std::unique_ptr<ToBeHeldByUniquePtr>>(m, "ToBeHeldByUniquePtr")
        .def(py::init<>());
    m.def("pass_unique_ptr", [](std::unique_ptr<ToBeHeldByUniquePtr> &&) {});

    // test_inheritance
    class Pet {
    public:
        Pet(const std::string &name, const std::string &species)
            : m_name(name), m_species(species) {}
        std::string name() const { return m_name; }
        std::string species() const { return m_species; }

    private:
        std::string m_name;
        std::string m_species;
    };

    class Dog : public Pet {
    public:
        explicit Dog(const std::string &name) : Pet(name, "dog") {}
        std::string bark() const { return "Woof!"; }
    };

    class Rabbit : public Pet {
    public:
        explicit Rabbit(const std::string &name) : Pet(name, "parrot") {}
    };

    class Hamster : public Pet {
    public:
        explicit Hamster(const std::string &name) : Pet(name, "rodent") {}
    };

    class Chimera : public Pet {
        Chimera() : Pet("Kimmy", "chimera") {}
    };

    py::class_<Pet> pet_class(m, "Pet");
    pet_class.def(py::init<std::string, std::string>())
        .def("name", &Pet::name)
        .def("species", &Pet::species);

    /* One way of declaring a subclass relationship: reference parent's class_ object */
    py::class_<Dog>(m, "Dog", pet_class).def(py::init<std::string>());

    /* Another way of declaring a subclass relationship: reference parent's C++ type */
    py::class_<Rabbit, Pet>(m, "Rabbit").def(py::init<std::string>());

    /* And another: list parent in class template arguments */
    py::class_<Hamster, Pet>(m, "Hamster").def(py::init<std::string>());

    /* Constructors are not inherited by default */
    py::class_<Chimera, Pet>(m, "Chimera");

    m.def("pet_name_species",
          [](const Pet &pet) { return pet.name() + " is a " + pet.species(); });
    m.def("dog_bark", [](const Dog &dog) { return dog.bark(); });

    // test_automatic_upcasting
    struct BaseClass {
        BaseClass() = default;
        BaseClass(const BaseClass &) = default;
        BaseClass(BaseClass &&) = default;
        virtual ~BaseClass() = default;
    };
    struct DerivedClass1 : BaseClass {};
    struct DerivedClass2 : BaseClass {};

    py::class_<BaseClass>(m, "BaseClass").def(py::init<>());
    py::class_<DerivedClass1>(m, "DerivedClass1").def(py::init<>());
    py::class_<DerivedClass2>(m, "DerivedClass2").def(py::init<>());

    m.def("return_class_1", []() -> BaseClass * { return new DerivedClass1(); });
    m.def("return_class_2", []() -> BaseClass * { return new DerivedClass2(); });
    m.def("return_class_n", [](int n) -> BaseClass * {
        if (n == 1) {
            return new DerivedClass1();
        }
        if (n == 2) {
            return new DerivedClass2();
        }
        return new BaseClass();
    });
    m.def("return_none", []() -> BaseClass * { return nullptr; });

    // test_isinstance
    m.def("check_instances", [](const py::list &l) {
        return py::make_tuple(py::isinstance<py::tuple>(l[0]),
                              py::isinstance<py::dict>(l[1]),
                              py::isinstance<Pet>(l[2]),
                              py::isinstance<Pet>(l[3]),
                              py::isinstance<Dog>(l[4]),
                              py::isinstance<Rabbit>(l[5]),
                              py::isinstance<UnregisteredType>(l[6]));
    });

    struct Invalid {};

    // test_type
    m.def("check_type", [](int category) {
        // Currently not supported (via a fail at compile time)
        // See https://github.com/pybind/pybind11/issues/2486
        // if (category == 2)
        //     return py::type::of<int>();
        if (category == 1) {
            return py::type::of<DerivedClass1>();
        }
        return py::type::of<Invalid>();
    });

    m.def("get_type_of", [](py::object ob) { return py::type::of(std::move(ob)); });

    m.def("get_type_classic", [](py::handle h) { return py::type::handle_of(h); });

    m.def("as_type", [](const py::object &ob) { return py::type(ob); });

    // test_mismatched_holder
    struct MismatchBase1 {};
    struct MismatchDerived1 : MismatchBase1 {};

    struct MismatchBase2 {};
    struct MismatchDerived2 : MismatchBase2 {};

    m.def("mismatched_holder_1", []() {
        auto mod = py::module_::import("__main__");
        py::class_<MismatchBase1, std::shared_ptr<MismatchBase1>>(mod, "MismatchBase1");
        py::class_<MismatchDerived1, std::unique_ptr<MismatchDerived1>, MismatchBase1>(
            mod, "MismatchDerived1");
    });
    m.def("mismatched_holder_2", []() {
        auto mod = py::module_::import("__main__");
        py::class_<MismatchBase2, std::unique_ptr<MismatchBase2>>(mod, "MismatchBase2");
        py::class_<MismatchDerived2, std::shared_ptr<MismatchDerived2>, MismatchBase2>(
            mod, "MismatchDerived2");
    });

    // test_mismatched_smart_holder
    struct MismatchBaseShared {};
    struct MismatchDerivedSmart : MismatchBaseShared {};
    struct MismatchBaseSmart {};
    struct MismatchDerivedShared : MismatchBaseSmart {};

    m.def("mismatched_holder_shared_base_smart_derived", []() {
        auto mod = py::module_::import("__main__");
        py::class_<MismatchBaseShared, std::shared_ptr<MismatchBaseShared>>(mod,
                                                                            "MismatchBaseShared");
        py::class_<MismatchDerivedSmart, py::smart_holder, MismatchBaseShared>(
            mod, "MismatchDerivedSmart");
    });
    m.def("mismatched_holder_smart_base_shared_derived", []() {
        auto mod = py::module_::import("__main__");
        py::class_<MismatchBaseSmart, py::smart_holder>(mod, "MismatchBaseSmart");
        py::class_<MismatchDerivedShared,
                   std::shared_ptr<MismatchDerivedShared>,
                   MismatchBaseSmart>(mod, "MismatchDerivedShared");
    });

    // test_mismatched_holder_python_base
    struct MismatchBaseHandle {};
    struct MismatchDerivedHandle : MismatchBaseHandle {};
    m.def("mismatched_holder_python_base", []() {
        auto mod = py::module_::import("__main__");
        auto base = py::class_<MismatchBaseHandle, std::shared_ptr<MismatchBaseHandle>>(
            mod, "MismatchBaseHandle");
        py::class_<MismatchDerivedHandle, std::unique_ptr<MismatchDerivedHandle>>(
            mod, "MismatchDerivedHandle", base);
    });

    // test_mismatched_smart_holder_python_base
    struct MismatchBaseSharedHandle {};
    struct MismatchDerivedSmartHandle : MismatchBaseSharedHandle {};
    m.def("mismatched_smart_holder_python_base", []() {
        auto mod = py::module_::import("__main__");
        auto base
            = py::class_<MismatchBaseSharedHandle, std::shared_ptr<MismatchBaseSharedHandle>>(
                mod, "MismatchBaseSharedHandle");
        py::class_<MismatchDerivedSmartHandle, py::smart_holder>(
            mod, "MismatchDerivedSmartHandle", py::handle(base));
    });

    // test_cast_unregistered_type
    struct Unregistered {};
    m.def("cast_unregistered_type", []() { py::cast(Unregistered{}); });
    m.def("cast_unregistered_type_in_vector", []() { py::cast(std::vector<Unregistered>(1)); });
    m.def("append_unregistered_type", []() { py::list().append(Unregistered{}); });
    m.def("setattr_unregistered_type", [](const py::object &o) { o.attr("x") = Unregistered{}; });

    // test_cast_null_result
    m.def("cast_null_result", []() { py::cast(std::vector<py::object>(1)); });

    // test_override_static
    // #511: problem with inheritance + overwritten def_static
    struct MyBase {
        static std::unique_ptr<MyBase> make() { return std::unique_ptr<MyBase>(new MyBase()); }
    };

    struct MyDerived : MyBase {
        static std::unique_ptr<MyDerived> make() {
            return std::unique_ptr<MyDerived>(new MyDerived());
        }
    };

    auto my_base = py::class_<MyBase>(m, "MyBase");
    my_base
        .def_static("make", &MyBase::make)
        // test_classmethod_overload_and_override
        .def_classmethod("describe", [](const py::type &) { return "base"; })
        .def_classmethod("describe", [](const py::type &, int) { return "base int"; })
        .def_classmethod("instance_override", [](const py::type &cls) { return cls; })
        .def_classmethod("static_override", [](const py::type &cls) { return cls; })
        .def_classmethod("custom_classmethod", [](const py::type &cls) { return cls; })
        // test_bound_classmethod_is_cpp_function
        .def_classmethod("stateless_classmethod", +[](const py::type &cls) { return cls; });
    m.def("is_cpp_function", [](const py::function &f) { return f.is_cpp_function(); });
    m.def("call_with_my_derived", [](const std::function<py::type(const py::type &)> &f) {
        return f(py::type::of<MyDerived>());
    });
    m.def("add_custom_classmethod_overload", [my_base]() mutable {
        my_base.def_classmethod("custom_classmethod",
                                [](const py::type &, int value) { return value + 1; });
    });

    py::class_<MyDerived, MyBase>(m, "MyDerived")
        .def_static("make", &MyDerived::make)
        .def_static("make2", &MyDerived::make)
        .def_classmethod("describe", [](const py::type &) { return "derived"; })
        .def("instance_override", [](const MyDerived &, int value) { return value + 1; })
        .def_static("static_override", [](int value) { return value + 2; });

    // test_implicit_conversion_life_support
    struct ConvertibleFromUserType {
        int i;

        explicit ConvertibleFromUserType(UserType u) : i(u.value()) {}
    };

    py::class_<ConvertibleFromUserType>(m, "AcceptsUserType").def(py::init<UserType>());
    py::implicitly_convertible<UserType, ConvertibleFromUserType>();

    m.def("implicitly_convert_argument", [](const ConvertibleFromUserType &r) { return r.i; });
    m.def("implicitly_convert_variable", [](const py::object &o) {
        // `o` is `UserType` and `r` is a reference to a temporary created by implicit
        // conversion. This is valid when called inside a bound function because the temp
        // object is attached to the same life support system as the arguments.
        const auto &r = o.cast<const ConvertibleFromUserType &>();
        return r.i;
    });
    m.add_object("implicitly_convert_variable_fail", [&] {
        auto f = [](PyObject *, PyObject *args) -> PyObject * {
            auto o = py::reinterpret_borrow<py::tuple>(args)[0];
            try { // It should fail here because there is no life support.
                o.cast<const ConvertibleFromUserType &>();
            } catch (const py::cast_error &e) {
                return py::str(e.what()).release().ptr();
            }
            return py::str().release().ptr();
        };

        auto *def = new PyMethodDef{"f", f, METH_VARARGS, nullptr};
        py::capsule def_capsule(def,
                                [](void *ptr) { delete reinterpret_cast<PyMethodDef *>(ptr); });
        return py::reinterpret_steal<py::object>(
            PyCFunction_NewEx(def, def_capsule.ptr(), m.ptr()));
    }());

    // test_operator_new_delete
    struct HasOpNewDel {
        std::uint64_t i;
        static void *operator new(size_t s) {
            py::print("A new", s);
            return ::operator new(s);
        }
        static void *operator new(size_t s, void *ptr) {
            py::print("A placement-new", s);
            return ptr;
        }
        static void operator delete(void *p) {
            py::print("A delete");
            return ::operator delete(p);
        }
    };
    struct HasOpNewDelSize {
        std::uint32_t i;
        static void *operator new(size_t s) {
            py::print("B new", s);
            return ::operator new(s);
        }
        static void *operator new(size_t s, void *ptr) {
            py::print("B placement-new", s);
            return ptr;
        }
        static void operator delete(void *p, size_t s) {
            py::print("B delete", s);
            return ::operator delete(p);
        }
    };
    struct AliasedHasOpNewDelSize {
        std::uint64_t i;
        static void *operator new(size_t s) {
            py::print("C new", s);
            return ::operator new(s);
        }
        static void *operator new(size_t s, void *ptr) {
            py::print("C placement-new", s);
            return ptr;
        }
        static void operator delete(void *p, size_t s) {
            py::print("C delete", s);
            return ::operator delete(p);
        }
        virtual ~AliasedHasOpNewDelSize() = default;
        AliasedHasOpNewDelSize() = default;
        AliasedHasOpNewDelSize(const AliasedHasOpNewDelSize &) = delete;
    };
    struct PyAliasedHasOpNewDelSize : AliasedHasOpNewDelSize {
        PyAliasedHasOpNewDelSize() = default;
        explicit PyAliasedHasOpNewDelSize(int) {}
        std::uint64_t j;
    };
    struct HasOpNewDelBoth {
        std::uint32_t i[8];
        static void *operator new(size_t s) {
            py::print("D new", s);
            return ::operator new(s);
        }
        static void *operator new(size_t s, void *ptr) {
            py::print("D placement-new", s);
            return ptr;
        }
        static void operator delete(void *p) {
            py::print("D delete");
            return ::operator delete(p);
        }
        static void operator delete(void *p, size_t s) {
            py::print("D wrong delete", s);
            return ::operator delete(p);
        }
    };
    py::class_<HasOpNewDel>(m, "HasOpNewDel").def(py::init<>());
    py::class_<HasOpNewDelSize>(m, "HasOpNewDelSize").def(py::init<>());
    py::class_<HasOpNewDelBoth>(m, "HasOpNewDelBoth").def(py::init<>());
    py::class_<AliasedHasOpNewDelSize, PyAliasedHasOpNewDelSize> aliased(m,
                                                                         "AliasedHasOpNewDelSize");
    aliased.def(py::init<>());
    aliased.attr("size_noalias") = py::int_(sizeof(AliasedHasOpNewDelSize));
    aliased.attr("size_alias") = py::int_(sizeof(PyAliasedHasOpNewDelSize));

    // This test is actually part of test_local_bindings (test_duplicate_local), but we need a
    // definition in a different compilation unit within the same module:
    bind_local<LocalExternal, 17>(m, "LocalExternal", py::module_local());

    // test_bind_protected_functions
    class ProtectedA {
    protected:
        int foo() const { return value; }

    private:
        int value = 42;
    };

    class PublicistA : public ProtectedA {
    public:
        using ProtectedA::foo;
    };

    py::class_<ProtectedA>(m, "ProtectedA").def(py::init<>()).def("foo", &PublicistA::foo);

    class ProtectedB {
    public:
        virtual ~ProtectedB() = default;
        ProtectedB() = default;
        ProtectedB(const ProtectedB &) = delete;

    protected:
        virtual int foo() const { return value; }
        virtual void *void_foo() { return static_cast<void *>(&value); }
        virtual void *get_self() { return static_cast<void *>(this); }

    private:
        int value = 42;
    };

    class TrampolineB : public ProtectedB {
    public:
        int foo() const override { PYBIND11_OVERRIDE(int, ProtectedB, foo, ); }
        void *void_foo() override { PYBIND11_OVERRIDE(void *, ProtectedB, void_foo, ); }
        void *get_self() override { PYBIND11_OVERRIDE(void *, ProtectedB, get_self, ); }
    };

    class PublicistB : public ProtectedB {
    public:
        // [workaround(intel)] = default does not work here
        // Removing or defaulting this destructor results in linking errors with the Intel compiler
        // (in Debug builds only, tested with icpc (ICC) 2021.1 Beta 20200827)
        ~PublicistB() override {}; // NOLINT(modernize-use-equals-default)
        using ProtectedB::foo;
        using ProtectedB::get_self;
        using ProtectedB::void_foo;
    };

    m.def("read_foo", [](const void *original) {
        const int *ptr = reinterpret_cast<const int *>(original);
        return *ptr;
    });

    m.def("pointers_equal",
          [](const void *original, const void *comparison) { return original == comparison; });

    py::class_<ProtectedB, TrampolineB>(m, "ProtectedB")
        .def(py::init<>())
        .def("foo", &PublicistB::foo)
        .def("void_foo", &PublicistB::void_foo)
        .def("get_self", &PublicistB::get_self);

    // test_brace_initialization
    struct BraceInitialization {
        int field1;
        std::string field2;
    };

    py::class_<BraceInitialization>(m, "BraceInitialization")
        .def(py::init<int, const std::string &>())
        .def_readwrite("field1", &BraceInitialization::field1)
        .def_readwrite("field2", &BraceInitialization::field2);
    // We *don't* want to construct using braces when the given constructor argument maps to a
    // constructor, because brace initialization could go to the wrong place (in particular when
    // there is also an `initializer_list<T>`-accept constructor):
    py::class_<NoBraceInitialization>(m, "NoBraceInitialization")
        .def(py::init<std::vector<int>>())
        .def_readonly("vec", &NoBraceInitialization::vec);

    // test_reentrant_implicit_conversion_failure
    // #1035: issue with runaway reentrant implicit conversion
    struct BogusImplicitConversion {
        BogusImplicitConversion(const BogusImplicitConversion &) = default;
    };

    py::class_<BogusImplicitConversion>(m, "BogusImplicitConversion")
        .def(py::init<const BogusImplicitConversion &>());

    py::implicitly_convertible<int, BogusImplicitConversion>();

    // test_qualname
    // #1166: nested class docstring doesn't show nested name
    // Also related: tests that __qualname__ is set properly
    struct NestBase {};
    struct Nested {};
    py::class_<NestBase> base(m, "NestBase");
    base.def(py::init<>());
    py::class_<Nested>(base, "Nested")
        .def(py::init<>())
        .def("fn", [](Nested &, int, NestBase &, Nested &) {})
        .def("fa", [](Nested &, int, NestBase &, Nested &) {}, "a"_a, "b"_a, "c"_a);
    base.def("g", [](NestBase &, Nested &) {});
    base.def("h", []() { return NestBase(); });

    // test_class_names_match_type
    auto names = m.def_submodule("class_names");
    using test_class::bind_named_class;
    bind_named_class<0>(names, "Simple");
    bind_named_class<1>(names, "a.b");
    bind_named_class<2>(names, "a.b.c");
    bind_named_class<3>(names, "a[b]");
    auto dotted = bind_named_class<4>(names, "a[b.c]");
    bind_named_class<5>(names, "a.b[c]");
    bind_named_class<6>(base, "a[b.c]");
    bind_named_class<7>(dotted, "Child");
#if !defined(Py_LIMITED_API)
    auto custom = names.def_submodule("custom");
    bind_named_class<8>(custom, "a[b.c]", py::custom_type_setup([](PyHeapTypeObject *) {}));
#endif
    names.def("bind_with_metaclass",
              [](py::handle scope, py::handle nested_scope, const py::object &metaclass) {
                  auto module_class
                      = bind_named_class<9>(scope, "Frozen[pkg.Value]", py::metaclass(metaclass));
                  auto nested_class = bind_named_class<10>(
                      nested_scope, "FrozenInner", py::metaclass(metaclass));
                  return py::make_tuple(py::object(module_class), py::object(nested_class));
              });

    // test_error_after_conversion
    // The second-pass path through dispatcher() previously didn't
    // remember which overload was used, and would crash trying to
    // generate a useful error message

    struct NotRegistered {};
    struct StringWrapper {
        std::string str;
    };
    m.def("test_error_after_conversions", [](int) {});
    m.def("test_error_after_conversions",
          [](const StringWrapper &) -> NotRegistered { return {}; });
    py::class_<StringWrapper>(m, "StringWrapper").def(py::init<std::string>());
    py::implicitly_convertible<std::string, StringWrapper>();

#if (defined(__cpp_aligned_new) && __cpp_aligned_new >= 201606L)                                  \
    || (defined(__INTEL_COMPILER) && __cplusplus >= 201703L)
    struct alignas(1024) Aligned {
        std::uintptr_t ptr() const { return (uintptr_t) this; }
    };
    py::class_<Aligned>(m, "Aligned").def(py::init<>()).def("ptr", &Aligned::ptr);
#endif

    // test_final
    struct IsFinal final {};
    py::class_<IsFinal>(m, "IsFinal", py::is_final());

    // test_non_final_final
    struct IsNonFinalFinal {};
    py::class_<IsNonFinalFinal>(m, "IsNonFinalFinal", py::is_final());

    // test_exception_rvalue_abort
    struct PyPrintDestructor {
        PyPrintDestructor() = default;
        PyPrintDestructor(const PyPrintDestructor &) = default;
        ~PyPrintDestructor() { py::print("Print from destructor"); }
        void throw_something() { throw std::runtime_error("error"); }
    };
    py::class_<PyPrintDestructor>(m, "PyPrintDestructor")
        .def(py::init<>())
        .def("throw_something", &PyPrintDestructor::throw_something);

    // test_multiple_instances_with_same_pointer
    struct SamePointer {};
    static SamePointer samePointer;
    py::class_<SamePointer, std::unique_ptr<SamePointer, py::nodelete>>(m, "SamePointer")
        .def(py::init([]() { return &samePointer; }));

    struct Empty {};
    py::class_<Empty>(m, "Empty").def(py::init<>());

    // test_base_and_derived_nested_scope
    struct BaseWithNested {
        struct Nested {};
    };

    struct DerivedWithNested : BaseWithNested {
        struct Nested {};
    };

    py::class_<BaseWithNested> baseWithNested_class(m, "BaseWithNested");
    py::class_<DerivedWithNested, BaseWithNested> derivedWithNested_class(m, "DerivedWithNested");
    py::class_<BaseWithNested::Nested>(baseWithNested_class, "Nested")
        .def_static("get_name", []() { return "BaseWithNested::Nested"; });
    py::class_<DerivedWithNested::Nested>(derivedWithNested_class, "Nested")
        .def_static("get_name", []() { return "DerivedWithNested::Nested"; });

    // test_register_duplicate_class
    struct Duplicate {};
    struct OtherDuplicate {};
    struct DuplicateNested {};
    struct OtherDuplicateNested {};

    m.def("register_duplicate_class_name", [](const py::module_ &m) {
        py::class_<Duplicate>(m, "Duplicate");
        py::class_<OtherDuplicate>(m, "Duplicate");
    });
    m.def("register_duplicate_class_type", [](const py::module_ &m) {
        py::class_<OtherDuplicate>(m, "OtherDuplicate");
        py::class_<OtherDuplicate>(m, "YetAnotherDuplicate");
    });
    m.def("register_duplicate_nested_class_name", [](const py::object &gt) {
        py::class_<DuplicateNested>(gt, "DuplicateNested");
        py::class_<OtherDuplicateNested>(gt, "DuplicateNested");
    });
    m.def("register_duplicate_nested_class_type", [](const py::object &gt) {
        py::class_<OtherDuplicateNested>(gt, "OtherDuplicateNested");
        py::class_<OtherDuplicateNested>(gt, "YetAnotherDuplicateNested");
    });

    test_class::pr4220_tripped_over_this::bind_empty0(m);

    // Regression test for compiler error that showed up in #5866
    m.def("return_universal_recipient", []() -> test_class::ConvertibleFromAnything {
        return test_class::ConvertibleFromAnything{};
    });

    py::class_<NewNoInit>(m, "NewNoInit")
        .def(py::init<int>())
        .def("data", &NewNoInit::data)
        .def("v_data", &NewNoInit::v_data)
        .def(py::pickle([](const NewNoInit &p) { return py::make_tuple(p.m_data); },
                        [](const py::tuple &t) {
                            if (t.size() != 1) {
                                throw std::runtime_error("Invalid state!");
                            }
                            return NewNoInit(t[0].cast<int>());
                        }));

    py::class_<OldStyleInit> old_style_init(m, "OldStyleInit");
    ignoreOldStyleInitWarnings([&old_style_init]() {
        old_style_init
            .def("__init__",
                 [](OldStyleInit &self, int x) {
                     if (x < 0) {
                         throw std::runtime_error("negative data");
                     }
                     new (&self) OldStyleInit(x);
                 })
            .def("__setstate__", [](const py::object &self, int x) {
                auto &typed_self = self.cast<OldStyleInit &>();
                new (&typed_self) OldStyleInit(x);
            });
    });
    old_style_init.def("data", &OldStyleInit::data).def("v_data", &OldStyleInit::v_data);
    // This probe intentionally does not dereference the pointer. It documents the narrow scope of
    // this fix without itself reading storage before an OldStyleInit lifetime has begun.
    m.def("expose_old_style_init_pointer", [](OldStyleInit *value) { return value != nullptr; });
    m.def("expose_new_no_init_pointer", [](NewNoInit *value) { return value != nullptr; });
}

template <int N>
class BreaksBase {
public:
    virtual ~BreaksBase() = default;
    BreaksBase() = default;
    BreaksBase(const BreaksBase &) = delete;
};
template <int N>
class BreaksTramp : public BreaksBase<N> {};
// These should all compile just fine:
using DoesntBreak1 = py::class_<BreaksBase<1>, std::unique_ptr<BreaksBase<1>>, BreaksTramp<1>>;
using DoesntBreak2 = py::class_<BreaksBase<2>, BreaksTramp<2>, std::unique_ptr<BreaksBase<2>>>;
using DoesntBreak3 = py::class_<BreaksBase<3>, std::unique_ptr<BreaksBase<3>>>;
using DoesntBreak4 = py::class_<BreaksBase<4>, BreaksTramp<4>>;
using DoesntBreak5 = py::class_<BreaksBase<5>>;
using DoesntBreak6 = py::class_<BreaksBase<6>, std::shared_ptr<BreaksBase<6>>, BreaksTramp<6>>;
using DoesntBreak7 = py::class_<BreaksBase<7>, BreaksTramp<7>, std::shared_ptr<BreaksBase<7>>>;
using DoesntBreak8 = py::class_<BreaksBase<8>, std::shared_ptr<BreaksBase<8>>>;
#define CHECK_BASE(N)                                                                             \
    static_assert(std::is_same<typename DoesntBreak##N::type, BreaksBase<(N)>>::value,            \
                  "DoesntBreak" #N " has wrong type!")
CHECK_BASE(1);
CHECK_BASE(2);
CHECK_BASE(3);
CHECK_BASE(4);
CHECK_BASE(5);
CHECK_BASE(6);
CHECK_BASE(7);
CHECK_BASE(8);
#define CHECK_ALIAS(N)                                                                            \
    static_assert(                                                                                \
        DoesntBreak##N::has_alias                                                                 \
            && std::is_same<typename DoesntBreak##N::type_alias, BreaksTramp<(N)>>::value,        \
        "DoesntBreak" #N " has wrong type_alias!")
#define CHECK_NOALIAS(N)                                                                          \
    static_assert(!DoesntBreak##N::has_alias                                                      \
                      && std::is_void<typename DoesntBreak##N::type_alias>::value,                \
                  "DoesntBreak" #N " has type alias, but shouldn't!")
CHECK_ALIAS(1);
CHECK_ALIAS(2);
CHECK_NOALIAS(3);
CHECK_ALIAS(4);
CHECK_NOALIAS(5);
CHECK_ALIAS(6);
CHECK_ALIAS(7);
CHECK_NOALIAS(8);
#define CHECK_HOLDER(N, TYPE)                                                                     \
    static_assert(std::is_same<typename DoesntBreak##N::holder_type,                              \
                               std::TYPE##_ptr<BreaksBase<(N)>>>::value,                          \
                  "DoesntBreak" #N " has wrong holder_type!")
CHECK_HOLDER(1, unique);
CHECK_HOLDER(2, unique);
CHECK_HOLDER(3, unique);
#ifndef PYBIND11_RUN_TESTING_WITH_SMART_HOLDER_AS_DEFAULT_BUT_NEVER_USE_IN_PRODUCTION_PLEASE
CHECK_HOLDER(4, unique);
CHECK_HOLDER(5, unique);
#endif
CHECK_HOLDER(6, shared);
CHECK_HOLDER(7, shared);
CHECK_HOLDER(8, shared);

// There's no nice way to test that these fail because they fail to compile; leave them here,
// though, so that they can be manually tested by uncommenting them (and seeing that compilation
// failures occurs).

// We have to actually look into the type: the typedef alone isn't enough to instantiate the type:
#define CHECK_BROKEN(N)                                                                           \
    static_assert(std::is_same<typename Breaks##N::type, BreaksBase<-(N)>>::value,                \
                  "Breaks1 has wrong type!");

#ifdef PYBIND11_NEVER_DEFINED_EVER
// Two holder classes:
typedef py::
    class_<BreaksBase<-1>, std::unique_ptr<BreaksBase<-1>>, std::unique_ptr<BreaksBase<-1>>>
        Breaks1;
CHECK_BROKEN(1);
// Two aliases:
typedef py::class_<BreaksBase<-2>, BreaksTramp<-2>, BreaksTramp<-2>> Breaks2;
CHECK_BROKEN(2);
// Holder + 2 aliases
typedef py::
    class_<BreaksBase<-3>, std::unique_ptr<BreaksBase<-3>>, BreaksTramp<-3>, BreaksTramp<-3>>
        Breaks3;
CHECK_BROKEN(3);
// Alias + 2 holders
typedef py::class_<BreaksBase<-4>,
                   std::unique_ptr<BreaksBase<-4>>,
                   BreaksTramp<-4>,
                   std::shared_ptr<BreaksBase<-4>>>
    Breaks4;
CHECK_BROKEN(4);
// Invalid option (not a subclass or holder)
typedef py::class_<BreaksBase<-5>, BreaksTramp<-4>> Breaks5;
CHECK_BROKEN(5);
// Invalid option: multiple inheritance not supported:
template <>
struct BreaksBase<-8> : BreaksBase<-6>, BreaksBase<-7> {};
typedef py::class_<BreaksBase<-8>, BreaksBase<-6>, BreaksBase<-7>> Breaks8;
CHECK_BROKEN(8);
#endif
