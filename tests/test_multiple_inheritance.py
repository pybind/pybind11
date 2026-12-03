from __future__ import annotations

import pytest

import env
from pybind11_tests import ConstructorStats
from pybind11_tests import multiple_inheritance as m


def test_multiple_inheritance_cpp():
    mt = m.MIType(3, 4)

    assert mt.foo() == 3
    assert mt.bar() == 4


@pytest.mark.xfail("env.PYPY_PRE_7_3_23")
def test_multiple_inheritance_mix1():
    class Base1:
        def __init__(self, i):
            self.i = i

        def foo(self):
            return self.i

    class MITypePy(Base1, m.Base2):
        def __init__(self, i, j):
            Base1.__init__(self, i)
            m.Base2.__init__(self, j)

    mt = MITypePy(3, 4)

    assert mt.foo() == 3
    assert mt.bar() == 4


def test_multiple_inheritance_mix2():
    class Base2:
        def __init__(self, i):
            self.i = i

        def bar(self):
            return self.i

    class MITypePy(m.Base1, Base2):
        def __init__(self, i, j):
            m.Base1.__init__(self, i)
            Base2.__init__(self, j)

    mt = MITypePy(3, 4)

    assert mt.foo() == 3
    assert mt.bar() == 4


@pytest.mark.xfail("env.PYPY_PRE_7_3_23")
def test_multiple_inheritance_python():
    class MI1(m.Base1, m.Base2):
        def __init__(self, i, j):
            m.Base1.__init__(self, i)
            m.Base2.__init__(self, j)

    class B1:
        def v(self):
            return 1

    class MI2(B1, m.Base1, m.Base2):
        def __init__(self, i, j):
            B1.__init__(self)
            m.Base1.__init__(self, i)
            m.Base2.__init__(self, j)

    class MI3(MI2):
        def __init__(self, i, j):
            MI2.__init__(self, i, j)

    class MI4(MI3, m.Base2):
        def __init__(self, i, j):
            MI3.__init__(self, i, j)
            # This should be ignored (Base2 is already initialized via MI2):
            m.Base2.__init__(self, i + 100)

    class MI5(m.Base2, B1, m.Base1):
        def __init__(self, i, j):
            B1.__init__(self)
            m.Base1.__init__(self, i)
            m.Base2.__init__(self, j)

    class MI6(m.Base2, B1):
        def __init__(self, i):
            m.Base2.__init__(self, i)
            B1.__init__(self)

    class B2(B1):
        def v(self):
            return 2

    class B3:
        def v(self):
            return 3

    class B4(B3, B2):
        def v(self):
            return 4

    class MI7(B4, MI6):
        def __init__(self, i):
            B4.__init__(self)
            MI6.__init__(self, i)

    class MI8(MI6, B3):
        def __init__(self, i):
            MI6.__init__(self, i)
            B3.__init__(self)

    class MI8b(B3, MI6):
        def __init__(self, i):
            B3.__init__(self)
            MI6.__init__(self, i)

    mi1 = MI1(1, 2)
    assert mi1.foo() == 1
    assert mi1.bar() == 2

    mi2 = MI2(3, 4)
    assert mi2.v() == 1
    assert mi2.foo() == 3
    assert mi2.bar() == 4

    mi3 = MI3(5, 6)
    assert mi3.v() == 1
    assert mi3.foo() == 5
    assert mi3.bar() == 6

    mi4 = MI4(7, 8)
    assert mi4.v() == 1
    assert mi4.foo() == 7
    assert mi4.bar() == 8

    mi5 = MI5(10, 11)
    assert mi5.v() == 1
    assert mi5.foo() == 10
    assert mi5.bar() == 11

    mi6 = MI6(12)
    assert mi6.v() == 1
    assert mi6.bar() == 12

    mi7 = MI7(13)
    assert mi7.v() == 4
    assert mi7.bar() == 13

    mi8 = MI8(14)
    assert mi8.v() == 1
    assert mi8.bar() == 14

    mi8b = MI8b(15)
    assert mi8b.v() == 3
    assert mi8b.bar() == 15


def test_multiple_inheritance_python_many_bases():
    class MIMany14(m.BaseN1, m.BaseN2, m.BaseN3, m.BaseN4):
        def __init__(self):
            m.BaseN1.__init__(self, 1)
            m.BaseN2.__init__(self, 2)
            m.BaseN3.__init__(self, 3)
            m.BaseN4.__init__(self, 4)

    class MIMany58(m.BaseN5, m.BaseN6, m.BaseN7, m.BaseN8):
        def __init__(self):
            m.BaseN5.__init__(self, 5)
            m.BaseN6.__init__(self, 6)
            m.BaseN7.__init__(self, 7)
            m.BaseN8.__init__(self, 8)

    class MIMany916(
        m.BaseN9,
        m.BaseN10,
        m.BaseN11,
        m.BaseN12,
        m.BaseN13,
        m.BaseN14,
        m.BaseN15,
        m.BaseN16,
    ):
        def __init__(self):
            m.BaseN9.__init__(self, 9)
            m.BaseN10.__init__(self, 10)
            m.BaseN11.__init__(self, 11)
            m.BaseN12.__init__(self, 12)
            m.BaseN13.__init__(self, 13)
            m.BaseN14.__init__(self, 14)
            m.BaseN15.__init__(self, 15)
            m.BaseN16.__init__(self, 16)

    class MIMany19(MIMany14, MIMany58, m.BaseN9):
        def __init__(self):
            MIMany14.__init__(self)
            MIMany58.__init__(self)
            m.BaseN9.__init__(self, 9)

    class MIMany117(MIMany14, MIMany58, MIMany916, m.BaseN17):
        def __init__(self):
            MIMany14.__init__(self)
            MIMany58.__init__(self)
            MIMany916.__init__(self)
            m.BaseN17.__init__(self, 17)

    # Inherits from 4 registered C++ classes: can fit in one pointer on any modern arch:
    a = MIMany14()
    for i in range(1, 4):
        assert getattr(a, "f" + str(i))() == 2 * i

    # Inherits from 8: requires 1/2 pointers worth of holder flags on 32/64-bit arch:
    b = MIMany916()
    for i in range(9, 16):
        assert getattr(b, "f" + str(i))() == 2 * i

    # Inherits from 9: requires >= 2 pointers worth of holder flags
    c = MIMany19()
    for i in range(1, 9):
        assert getattr(c, "f" + str(i))() == 2 * i

    # Inherits from 17: requires >= 3 pointers worth of holder flags
    d = MIMany117()
    for i in range(1, 17):
        assert getattr(d, "f" + str(i))() == 2 * i


def test_multiple_inheritance_virtbase():
    class MITypePy(m.Base12a):
        def __init__(self, i, j):
            m.Base12a.__init__(self, i, j)

    mt = MITypePy(3, 4)
    assert mt.bar() == 4
    assert m.bar_base2a(mt) == 4
    assert m.bar_base2a_sharedptr(mt) == 4


def test_mi_base_shared_ptr_return():
    """Issue #4365: shared_ptr to an offset base, loaded as shared_ptr to the derived type"""
    c = m.i801c_b2_sharedptr()
    assert type(c) is m.I801C
    assert c.a == 1
    assert m.i801c_a_sharedptr(c) == 1


def test_mi_static_properties():
    """Mixing bases with and without static properties should be possible
    and the result should be independent of base definition order"""

    for d in (m.VanillaStaticMix1(), m.VanillaStaticMix2()):
        assert d.vanilla() == "Vanilla"
        assert d.static_func1() == "WithStatic1"
        assert d.static_func2() == "WithStatic2"
        assert d.static_func() == d.__class__.__name__

        m.WithStatic1.static_value1 = 1
        m.WithStatic2.static_value2 = 2
        assert d.static_value1 == 1
        assert d.static_value2 == 2
        assert d.static_value == 12

        d.static_value1 = 0
        assert d.static_value1 == 0
        d.static_value2 = 0
        assert d.static_value2 == 0
        d.static_value = 0
        assert d.static_value == 0


def test_mi_dynamic_attributes():
    """Mixing bases with and without dynamic attribute support"""

    class PyDictMix12(m.WithDict, m.WithDict2):
        def __init__(self):
            m.WithDict.__init__(self)
            m.WithDict2.__init__(self)

    for cls in (m.VanillaDictMix1, m.VanillaDictMix2, m.DictMix12, PyDictMix12):
        d = cls()
        d.dynamic = 1
        assert d.dynamic == 1
        del d
        # The dict must be cleared without crashing (PyPy 3.12)
        pytest.gc_collect()


def test_mi_unaligned_base():
    """Returning an offset (non-first MI) base class pointer should recognize the instance"""

    n_inst = ConstructorStats.detail_reg_inst()

    c = m.I801C()
    d = m.I801D()
    if not env.GRAALPY:
        # + 4 below because we have the two instances, and each instance has offset base I801B2
        assert ConstructorStats.detail_reg_inst() == n_inst + 4
    b1c = m.i801b1_c(c)
    assert b1c is c
    b2c = m.i801b2_c(c)
    assert b2c is c
    b1d = m.i801b1_d(d)
    assert b1d is d
    b2d = m.i801b2_d(d)
    assert b2d is d

    if env.GRAALPY:
        pytest.skip("ConstructorStats is incompatible with GraalPy.")

    assert ConstructorStats.detail_reg_inst() == n_inst + 4  # no extra instances
    del c, b1c, b2c
    assert ConstructorStats.detail_reg_inst() == n_inst + 2
    del d, b1d, b2d
    assert ConstructorStats.detail_reg_inst() == n_inst


def test_python_mi_preserves_registered_base_selection():
    # Each Python parent supplies a separate C++ object with its own I801B2
    # subobject. The I801C branch has the offset base and was registered first.
    try:

        class Multi(m.I801C, m.I801B2Child):
            def __init__(self):
                m.I801C.__init__(self)
                m.I801B2Child.__init__(self)

    except TypeError as exc:
        if env.PYPY and "instance layout conflicts" in str(exc):
            pytest.skip("PyPy rejects this Python multiple-inheritance layout")
        raise

    obj = Multi()
    first, second = m.i801_native_b2_addresses(obj, obj)
    assert first != second
    # A base load must preserve the registered cast order. Choosing a different
    # valid base address changes which C++ object the same Python value passes.
    assert m.i801_loaded_b2_address(obj) == first


def test_mi_base_return():
    """Tests returning an offset (non-first MI) base class pointer to a derived instance"""

    n_inst = ConstructorStats.detail_reg_inst()

    c1 = m.i801c_b1()
    assert type(c1) is m.I801C
    assert c1.a == 1
    assert c1.b == 2

    d1 = m.i801d_b1()
    assert type(d1) is m.I801D
    assert d1.a == 1
    assert d1.b == 2

    if not env.GRAALPY:
        assert ConstructorStats.detail_reg_inst() == n_inst + 4

    c2 = m.i801c_b2()
    assert type(c2) is m.I801C
    assert c2.a == 1
    assert c2.b == 2

    d2 = m.i801d_b2()
    assert type(d2) is m.I801D
    assert d2.a == 1
    assert d2.b == 2

    if not env.GRAALPY:
        assert ConstructorStats.detail_reg_inst() == n_inst + 8

        del c2
        assert ConstructorStats.detail_reg_inst() == n_inst + 6
        del c1, d1, d2
        assert ConstructorStats.detail_reg_inst() == n_inst

    # Returning an unregistered derived type with a registered base; we won't
    # pick up the derived type, obviously, but should still work (as an object
    # of whatever type was returned).
    e1 = m.i801e_c()
    assert type(e1) is m.I801C
    assert e1.a == 1
    assert e1.b == 2

    e2 = m.i801e_b2()
    assert type(e2) is m.I801B2
    assert e2.b == 2


def test_diamond_inheritance():
    """Tests that diamond inheritance works as expected (issue #959)"""

    # Issue #959: this shouldn't segfault:
    d = m.D()

    # Make sure all the various distinct pointers are all recognized as registered instances:
    assert d is d.c0()
    assert d is d.c1()
    assert d is d.b()
    assert d is d.c0().b()
    assert d is d.c1().b()
    assert d is d.c0().c1().b().c0().b()


def test_pr3635_diamond_b():
    o = m.MVB()
    assert o.b == 1

    assert o.get_b_b() == 1


def test_pr3635_diamond_c():
    o = m.MVC()
    assert o.b == 1
    assert o.c == 2

    assert o.get_b_b() == 1
    assert o.get_c_b() == 1

    assert o.get_c_c() == 2


def test_pr3635_diamond_d0():
    o = m.MVD0()
    assert o.b == 1
    assert o.c == 2
    assert o.d0 == 3

    assert o.get_b_b() == 1
    assert o.get_c_b() == 1
    assert o.get_d0_b() == 1

    assert o.get_c_c() == 2
    assert o.get_d0_c() == 2

    assert o.get_d0_d0() == 3


def test_pr3635_diamond_d1():
    o = m.MVD1()
    assert o.b == 1
    assert o.c == 2
    assert o.d1 == 4

    assert o.get_b_b() == 1
    assert o.get_c_b() == 1
    assert o.get_d1_b() == 1

    assert o.get_c_c() == 2
    assert o.get_d1_c() == 2

    assert o.get_d1_d1() == 4


def test_pr3635_diamond_e():
    o = m.MVE()
    assert o.b == 1
    assert o.c == 2
    assert o.d0 == 3
    assert o.d1 == 4
    assert o.e == 5

    assert o.get_b_b() == 1
    assert o.get_c_b() == 1
    assert o.get_d0_b() == 1
    assert o.get_d1_b() == 1
    assert o.get_e_b() == 1

    assert o.get_c_c() == 2
    assert o.get_d0_c() == 2
    assert o.get_d1_c() == 2
    assert o.get_e_c() == 2

    assert o.get_d0_d0() == 3
    assert o.get_e_d0() == 3

    assert o.get_d1_d1() == 4
    assert o.get_e_d1() == 4

    assert o.get_e_e() == 5


def test_pr3635_diamond_f():
    o = m.MVF()
    assert o.b == 1
    assert o.c == 2
    assert o.d0 == 3
    assert o.d1 == 4
    assert o.e == 5
    assert o.f == 6

    assert o.get_b_b() == 1
    assert o.get_c_b() == 1
    assert o.get_d0_b() == 1
    assert o.get_d1_b() == 1
    assert o.get_e_b() == 1
    assert o.get_f_b() == 1

    assert o.get_c_c() == 2
    assert o.get_d0_c() == 2
    assert o.get_d1_c() == 2
    assert o.get_e_c() == 2
    assert o.get_f_c() == 2

    assert o.get_d0_d0() == 3
    assert o.get_e_d0() == 3
    assert o.get_f_d0() == 3

    assert o.get_d1_d1() == 4
    assert o.get_e_d1() == 4
    assert o.get_f_d1() == 4

    assert o.get_e_e() == 5
    assert o.get_f_e() == 5

    assert o.get_f_f() == 6


def test_python_inherit_from_mi():
    """Tests extending a Python class from a single inheritor of a MI class"""

    class PyMVF(m.MVF):
        g = 7

        def get_g_g(self):
            return self.g

    o = PyMVF()

    assert o.b == 1
    assert o.c == 2
    assert o.d0 == 3
    assert o.d1 == 4
    assert o.e == 5
    assert o.f == 6
    assert o.g == 7

    assert o.get_g_g() == 7


@pytest.mark.parametrize(
    "binding", [m.offset_typed, m.offset_handle], ids=["typed-base", "python-handle"]
)
@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="#1080: the automatic load can return the unadjusted derived pointer",
)
def test_offset_base_pointer_without_opt_in(binding):
    # #1080 passed the base as a Python handle. The typed-base form can also
    # return the complete-object address when the base subobject is offset.
    obj = binding.Derived()
    complete, expected = binding.native_addresses(obj)
    if complete == expected:
        pytest.skip("This C++ layout places the base at offset zero")

    # Expect failure only for the known unadjusted address. A correct load
    # gives an XPASS, while a rejection or a different wrong address is a
    # separate failure. Never inspect a member through the suspect pointer.
    actual = binding.loaded_base_address(obj)
    if actual == complete:
        pytest.fail("base load returned the complete-object address")
    assert actual == expected


def test_offset_base_pointer_with_explicit_opt_in():
    # The typed-base workaround opts in to the path that applies the
    # registered C++ cast. Its fixture uses a separate base so opting in
    # cannot change the metadata of either automatic-load fixture.
    binding = m.offset_opt_in
    obj = binding.Derived()
    _, expected = binding.native_addresses(obj)
    assert binding.loaded_base_address(obj) == expected


def test_handle_offset_with_nonsimple_base():
    binding = m.offset_opt_in
    obj = binding.HandleDerived()
    complete, expected = binding.handle_addresses(obj)
    if complete == expected:
        pytest.skip("This C++ layout places the base at offset zero")
    with pytest.raises(TypeError, match="incompatible function arguments"):
        binding.loaded_base_address(obj)


def check_i1080_base_address(obj, request):
    complete, expected = m.i1080_native_addresses(obj)
    if complete != expected:
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                raises=pytest.fail.Exception,
                reason="#1080: the base load can return the complete-object address",
            )
        )
    actual = m.i1080_loaded_base_address(obj)
    # Check the address before a caller reads a member through it.
    if actual == complete and expected != complete:
        pytest.fail("base load returned the complete-object address")
    assert actual == expected


@pytest.mark.parametrize(
    "cls",
    [m.I1080Derived, m.I1080Child, m.I1080HandleChild, m.I1080HandleGrandchild],
)
def test_polymorphic_derived_nonpolymorphic_base(cls, request):
    class PyDerived(cls):
        pass

    for o in (cls(), PyDerived()):
        check_i1080_base_address(o, request)
        assert o.a == 1
        assert o.d == 4
        assert m.i1080_get_d(o) == 4
        o.d = 7
        assert m.i1080_get_d(o) == 7
        assert m.i1080_get_d_shared(o) == 7
        assert m.i1080_derived_get_d(o) == 7
        assert m.i1080_as_base(o).d == 7


@pytest.mark.parametrize(
    "child", [m.I1080Plain, m.I1080MixedHolder, m.I1080PythonBridge]
)
def test_handle_base_with_polymorphic_sibling(child):
    o = child()
    assert o.d == 4
    assert m.i1080_get_d(o) == 4


# PyPy: "instance layout conflicts" when a second base has a bound C++ parent
@pytest.mark.xfail("env.PYPY", raises=TypeError)
@pytest.mark.parametrize("cpp_base", [m.I1080Plain, m.I1080Derived])
def test_polymorphic_siblings_with_python_mi(cpp_base, request):
    class PyMulti(m.I801B1, cpp_base):
        def __init__(self):
            m.I801B1.__init__(self)
            cpp_base.__init__(self)

    obj = PyMulti()
    if cpp_base is m.I1080Derived:
        check_i1080_base_address(obj, request)
    assert m.i1080_get_d(obj) == 4
