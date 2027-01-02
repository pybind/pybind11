// Copyright (c) 2021 The Pybind Development Team.
// All rights reserved. Use of this source code is governed by a
// BSD-style license that can be found in the LICENSE file.

#include "pybind11/trampoline_self_life_support.h"
#include "pybind11_tests.h"

#include <cstdint>
#include <memory>
#include <string>

namespace pybind11_tests {
namespace class_sh_trampoline_unique_ptr {

class Class {
public:
    virtual ~Class() = default;

    void setVal(std::uint64_t val) { val_ = val; }
    std::uint64_t getVal() const { return val_; }

    virtual std::unique_ptr<Class> clone() const = 0;
    virtual int foo() const = 0;

protected:
    Class() = default;

    // Some compilers complain about implicitly defined versions of some of the following:
    Class(const Class &) = default;

private:
    std::uint64_t val_ = 0;
};

} // namespace class_sh_trampoline_unique_ptr
} // namespace pybind11_tests

namespace pybind11_tests {
namespace class_sh_trampoline_unique_ptr {

class PyClass : public Class, public py::trampoline_self_life_support {
public:
    std::unique_ptr<Class> clone() const override {
        PYBIND11_OVERRIDE_PURE(std::unique_ptr<Class>, Class, clone, );
    }

    int foo() const override { PYBIND11_OVERRIDE_PURE(int, Class, foo, ); }
};

struct MIUnexposedPad {
    std::uint64_t pad0 = 0xCAFEBABE11223344ULL;
    std::uint64_t pad1 = 0xDEADBEEF55667788ULL;
    virtual ~MIUnexposedPad() = default;
    virtual int wrong_slot() const { return -777; }
};

struct MIGrandBaseSH {
    int gval = 80;
    virtual ~MIGrandBaseSH() = default;
};

struct MISmartExposed : MIGrandBaseSH {
    int mv = 200;
    explicit MISmartExposed(int m = 200) : mv(m) {}
    ~MISmartExposed() override = default;
    virtual int ping() const { return mv; }
};

struct PyMISmartExposed : MIUnexposedPad, MISmartExposed, py::trampoline_self_life_support {
    explicit PyMISmartExposed(int m = 200) : MIUnexposedPad(), MISmartExposed(m) {}
    int ping() const override { PYBIND11_OVERRIDE(int, MISmartExposed, ping, ); }
};

int g_mi_custom_deleter_calls = 0;

struct MICustomAliasDeleter {
    void operator()(PyMISmartExposed *p) const {
        ++g_mi_custom_deleter_calls;
        delete p;
    }
};

} // namespace class_sh_trampoline_unique_ptr
} // namespace pybind11_tests

TEST_SUBMODULE(class_sh_trampoline_unique_ptr, m) {
    using namespace pybind11_tests::class_sh_trampoline_unique_ptr;

    py::classh<Class, PyClass>(m, "Class")
        .def(py::init<>())
        .def("set_val", &Class::setVal)
        .def("get_val", &Class::getVal)
        .def("clone", &Class::clone)
        .def("foo", &Class::foo);

    m.def("clone", [](const Class &obj) { return obj.clone(); });
    m.def("clone_and_foo", [](const Class &obj) { return obj.clone()->foo(); });

    // Issue #3902 with py::smart_holder and trampoline_self_life_support
    py::classh<MIGrandBaseSH>(m, "MIGrandBaseSH");
    py::classh<MISmartExposed, MIGrandBaseSH, PyMISmartExposed>(
        m, "MISmartExposed", py::multiple_inheritance())
        .def(py::init<int>())
        .def(py::init([](int mv, bool /*as_uqp*/) {
            return std::unique_ptr<PyMISmartExposed>(new PyMISmartExposed(mv));
        }))
        .def(py::init([](int mv, int /*custom_del*/) {
            return std::unique_ptr<PyMISmartExposed, MICustomAliasDeleter>(
                new PyMISmartExposed(mv), MICustomAliasDeleter{});
        }))
        .def(py::init([](const std::string & /*tag*/, int mv) {
            return std::make_shared<PyMISmartExposed>(mv);
        }))
        .def_readonly("mv", &MISmartExposed::mv)
        .def("ping", &MISmartExposed::ping);

    m.def("mi_custom_deleter_calls", []() { return g_mi_custom_deleter_calls; });
    m.def("mi_roundtrip_uqp_base", [](std::unique_ptr<MISmartExposed> p) { return p; });
    m.def("mi_roundtrip_uqp_grand",
          [](std::unique_ptr<MISmartExposed> p) -> std::unique_ptr<MIGrandBaseSH> { return p; });
    m.def("mi_roundtrip_uqp_alias", [](std::unique_ptr<MISmartExposed> p) {
        auto *a = dynamic_cast<PyMISmartExposed *>(p.release());
        return std::unique_ptr<PyMISmartExposed>(a);
    });
}
