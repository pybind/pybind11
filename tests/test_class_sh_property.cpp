// The compact 4-character naming matches that in test_class_sh_basic.cpp
// Variable names are intentionally terse, to not distract from the more important C++ type names:
// valu(e), ref(erence), ptr or p (pointer), r = rvalue, m = mutable, c = const,
// sh = shared_ptr, uq = unique_ptr.

#include "pybind11_tests.h"

#include <memory>

namespace test_class_sh_property {

struct ClassicField {
    int num = -88;
};

struct ClassicOuter {
    ClassicField *m_mptr = nullptr;
    const ClassicField *m_cptr = nullptr;

    ClassicField *get_m_mptr() const { return m_mptr; }
    void set_m_mptr(ClassicField *ptr) { m_mptr = ptr; }
    const ClassicField *get_m_cptr() const { return m_cptr; }
    void set_m_cptr(const ClassicField *ptr) { m_cptr = ptr; }
};

struct Field {
    int num = -99;
};

struct Outer {
    Field m_valu;
    Field *m_mptr = nullptr;
    const Field *m_cptr = nullptr;
    std::unique_ptr<Field> m_uqmp;
    std::unique_ptr<const Field> m_uqcp;
    std::shared_ptr<Field> m_shmp;
    std::shared_ptr<const Field> m_shcp;

    Field *get_m_mptr() const { return m_mptr; }
    void set_m_mptr(Field *ptr) { m_mptr = ptr; }
    const Field *get_m_cptr() const { return m_cptr; }
    void set_m_cptr(const Field *ptr) { m_cptr = ptr; }
    std::unique_ptr<Field> get_m_uqmp() { return std::move(m_uqmp); }
    void set_m_uqmp(std::unique_ptr<Field> ptr) { m_uqmp = std::move(ptr); }
    std::unique_ptr<const Field> get_m_uqcp() { return std::move(m_uqcp); }
    void set_m_uqcp(std::unique_ptr<const Field> ptr) { m_uqcp = std::move(ptr); }
    std::shared_ptr<Field> get_m_shmp() const { return m_shmp; }
    void set_m_shmp(std::shared_ptr<Field> ptr) { m_shmp = std::move(ptr); }
    std::shared_ptr<const Field> get_m_shcp() const { return m_shcp; }
    void set_m_shcp(std::shared_ptr<const Field> ptr) { m_shcp = std::move(ptr); }
};

inline void DisownOuter(std::unique_ptr<Outer>) {}

struct WithCharArrayMember {
    WithCharArrayMember() { std::memcpy(char6_member, "Char6", 6); }
    char char6_member[6];
};

struct WithConstCharPtrMember {
    const char *const_char_ptr_member = "ConstChar*";
};

// See PR #6008
enum class EnumAB {
    A = 0,
    B = 1,
};

struct ShWithEnumABMember {
    EnumAB level = EnumAB::A;
};

struct SimpleStruct {
    int value = 7;
};

struct ShWithSimpleStructMember {
    SimpleStruct legacy;
};

} // namespace test_class_sh_property

TEST_SUBMODULE(class_sh_property, m) {
    using namespace test_class_sh_property;

    py::class_<ClassicField, std::unique_ptr<ClassicField>>(m, "ClassicField")
        .def(py::init<>())
        .def_readwrite("num", &ClassicField::num);

    py::class_<ClassicOuter, std::unique_ptr<ClassicOuter>> PyClassicOuter(m, "ClassicOuter");
	PyClassicOuter.def(py::init<>());
	PyClassicOuter.def_readonly("m_mptr_readonly", &ClassicOuter::m_mptr);
	PyClassicOuter.def_readwrite("m_mptr_readwrite", &ClassicOuter::m_mptr);
	PyClassicOuter.def_property(
            "m_mptr_property_nullable", &ClassicOuter::get_m_mptr, &ClassicOuter::set_m_mptr);
	PyClassicOuter.def_property("m_mptr_property",
                      py::cpp_function(&ClassicOuter::get_m_mptr,
                                       py::is_method(PyClassicOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&ClassicOuter::set_m_mptr,
                                       py::is_setter(),
                                       py::is_method(PyClassicOuter),
                                       py::arg{}.none(false)));
	PyClassicOuter.def_readonly("m_cptr_readonly", &ClassicOuter::m_cptr);
	PyClassicOuter.def_readwrite("m_cptr_readwrite", &ClassicOuter::m_cptr);
	PyClassicOuter.def_property(
            "m_cptr_property_nullable", &ClassicOuter::get_m_cptr, &ClassicOuter::set_m_cptr);
	PyClassicOuter.def_property("m_cptr_property",
                      py::cpp_function(&ClassicOuter::get_m_cptr,
                                       py::is_method(PyClassicOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&ClassicOuter::set_m_cptr,
                                       py::is_setter(),
                                       py::is_method(PyClassicOuter),
                                       py::arg{}.none(false)));

    py::classh<Field>(m, "Field").def(py::init<>()).def_readwrite("num", &Field::num);

    py::classh<Outer> PyOuter(m, "Outer");
        PyOuter.def(py::init<>());

        PyOuter.def_readonly("m_valu_readonly", &Outer::m_valu);
        PyOuter.def_readwrite("m_valu_readwrite", &Outer::m_valu);

        PyOuter.def_readonly("m_mptr_readonly", &Outer::m_mptr);
        PyOuter.def_readwrite("m_mptr_readwrite", &Outer::m_mptr);
        PyOuter.def_property("m_mptr_property_nullable", &Outer::get_m_mptr, &Outer::set_m_mptr);
        PyOuter.def_property("m_mptr_property",
                      py::cpp_function(&Outer::get_m_mptr,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_mptr,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));
        PyOuter.def_readonly("m_cptr_readonly", &Outer::m_cptr);
        PyOuter.def_readwrite("m_cptr_readwrite", &Outer::m_cptr);
        PyOuter.def_property("m_cptr_property_nullable", &Outer::get_m_cptr, &Outer::set_m_cptr);
        PyOuter.def_property("m_cptr_property",
                      py::cpp_function(&Outer::get_m_cptr,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_cptr,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));

        // PyOuter.def_readonly("m_uqmp_readonly", &Outer::m_uqmp); // Custom compilation Error.
        PyOuter.def_readwrite("m_uqmp_readwrite", &Outer::m_uqmp);
        PyOuter.def_property("m_uqmp_property_nullable", &Outer::get_m_uqmp, &Outer::set_m_uqmp);
        PyOuter.def_property("m_uqmp_property",
                      py::cpp_function(&Outer::get_m_uqmp,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_uqmp,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));

        // PyOuter.def_readonly("m_uqcp_readonly", &Outer::m_uqcp); // Custom compilation Error.
        PyOuter.def_readwrite("m_uqcp_readwrite", &Outer::m_uqcp);
        PyOuter.def_property("m_uqcp_property_nullable", &Outer::get_m_uqcp, &Outer::set_m_uqcp);
        PyOuter.def_property("m_uqcp_property",
                      py::cpp_function(&Outer::get_m_uqcp,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_uqcp,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));

        PyOuter.def_readonly("m_shmp_readonly", &Outer::m_shmp);
        PyOuter.def_readwrite("m_shmp_readwrite", &Outer::m_shmp);
        PyOuter.def_property("m_shmp_property_nullable", &Outer::get_m_shmp, &Outer::set_m_shmp);
        PyOuter.def_property("m_shmp_property",
                      py::cpp_function(&Outer::get_m_shmp,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_shmp,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));

        PyOuter.def_readonly("m_shcp_readonly", &Outer::m_shcp);
        PyOuter.def_readwrite("m_shcp_readwrite", &Outer::m_shcp);
        PyOuter.def_property("m_shcp_property_nullable", &Outer::get_m_shcp, &Outer::set_m_shcp);
        PyOuter.def_property("m_shcp_property",
                      py::cpp_function(&Outer::get_m_shcp,
                                       py::is_method(PyOuter),
                                       py::returns_non_null()),
                      py::cpp_function(&Outer::set_m_shcp,
                                       py::is_setter(),
                                       py::is_method(PyOuter),
                                       py::arg{}.none(false)));

    m.def("DisownOuter", DisownOuter);

    py::classh<WithCharArrayMember>(m, "WithCharArrayMember")
        .def(py::init<>())
        .def_readonly("char6_member", &WithCharArrayMember::char6_member);

    py::classh<WithConstCharPtrMember>(m, "WithConstCharPtrMember")
        .def(py::init<>())
        .def_readonly("const_char_ptr_member", &WithConstCharPtrMember::const_char_ptr_member);

    // See PR #6008
    py::enum_<EnumAB>(m, "EnumAB").value("A", EnumAB::A).value("B", EnumAB::B);

    py::classh<ShWithEnumABMember>(m, "ShWithEnumABMember")
        .def(py::init<>())
        .def_readwrite("level", &ShWithEnumABMember::level);

    py::class_<SimpleStruct>(m, "SimpleStruct")
        .def(py::init<>())
        .def_readwrite("value", &SimpleStruct::value);

    py::classh<ShWithSimpleStructMember>(m, "ShWithSimpleStructMember")
        .def(py::init<>())
        .def_readwrite("legacy", &ShWithSimpleStructMember::legacy);

    m.def("getSimpleStructAsShared", []() { return std::make_shared<SimpleStruct>(); });
}
