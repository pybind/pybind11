from __future__ import annotations

import gc
import pickle
import sys
from unittest import mock

import pytest

import env
from pybind11_tests import ConstructorStats, UserType
from pybind11_tests import class_ as m

UINT32MAX = 2**32 - 1


def refcount_immortal(ob: object) -> int:
    if _is_immortal := getattr(sys, "_is_immortal", None):
        return UINT32MAX if _is_immortal(ob) else sys.getrefcount(ob)
    return sys.getrefcount(ob)


MANAGED_DICT_GET_REFERRERS_SUPPORTED = (
    env.CPYTHON
    and sys.version_info >= (3, 13, 13)
    and (sys.version_info < (3, 14) or sys.version_info >= (3, 14, 4))
)


def test_obj_class_name():
    expected_name = "UserType" if env.PYPY else "pybind11_tests.UserType"
    assert m.obj_class_name(UserType(1)) == expected_name
    assert m.obj_class_name(UserType) == expected_name


def test_obj_class_name_python_subclass():
    class Derived(UserType):
        pass

    # The first instance caches the type in pybind11's internals; the name must not change.
    assert m.obj_class_name(Derived) == "Derived"
    assert m.obj_class_name(Derived(1)) == "Derived"
    assert m.obj_class_name(Derived) == "Derived"


def test_obj_class_name_dotted():
    name = "a[b.c]"
    cls = getattr(m.class_names, name)
    expected_name = name if env.PYPY else f"{m.class_names.__name__}.{name}"
    assert m.obj_class_name(cls) == expected_name


def test_repr():
    assert "pybind11_type" in repr(type(UserType))
    assert "UserType" in repr(UserType)


def test_instance(msg):
    with pytest.raises(TypeError) as excinfo:
        m.NoConstructor()
    assert msg(excinfo.value) == "m.class_.NoConstructor: No constructor defined!"

    instance = m.NoConstructor.new_instance()

    if env.GRAALPY:
        pytest.skip("ConstructorStats is incompatible with GraalPy.")

    cstats = ConstructorStats.get(m.NoConstructor)
    assert cstats.alive() == 1
    del instance
    assert cstats.alive() == 0


@pytest.mark.skipif(
    not MANAGED_DICT_GET_REFERRERS_SUPPORTED,
    reason="Requires CPython 3.13.13+ or 3.14.4+ managed dict traversal support",
)
def test_get_referrers():
    instance = m.DynamicAttr()
    instance.a = "test"
    assert instance in gc.get_referrers(instance.__dict__)


def test_instance_new():
    instance = m.NoConstructorNew()  # .__new__(m.NoConstructor.__class__)

    if env.GRAALPY:
        pytest.skip("ConstructorStats is incompatible with GraalPy.")

    cstats = ConstructorStats.get(m.NoConstructorNew)
    assert cstats.alive() == 1
    del instance
    assert cstats.alive() == 0


def test_pass_unique_ptr():
    obj = m.ToBeHeldByUniquePtr()
    with pytest.raises(RuntimeError) as execinfo:
        m.pass_unique_ptr(obj)
    assert str(execinfo.value).startswith(
        "Passing `std::unique_ptr<T>` from Python to C++ requires `py::class_<T, py::smart_holder>` (with T = "
    )
    assert "ToBeHeldByUniquePtr" in str(execinfo.value)


def test_classmethod():
    num_instances = 10
    assert not hasattr(m.NoConstructor, "seq_id")
    for i in range(num_instances):
        m.NoConstructor.new_instance_seq_id()
        assert m.NoConstructor.seq_id == i + 1

    m.NoConstructor.new_instance_seq_id_arg(unused=42)
    assert m.NoConstructor.unused == 42
    assert m.NoConstructor.seq_id == num_instances + 1

    assert m.NoConstructor.new_instance_seq_id.__doc__.startswith(
        "new_instance_seq_id(cls: type) ->"
    )
    assert m.NoConstructor.new_instance_seq_id_arg.__doc__.startswith(
        "new_instance_seq_id_arg(cls: type, unused: typing.SupportsInt"
    )


def test_classmethod_overload_and_override():
    assert m.MyBase.describe() == "base"
    assert m.MyBase.describe(1) == "base int"
    assert m.MyBase.make().describe(1) == "base int"
    # An inherited classmethod starts a new overload chain.
    assert m.MyDerived.describe() == "derived"
    with pytest.raises(TypeError):
        m.MyDerived.describe(1)
    assert m.MyBase.describe() == "base"


def test_overload_with_classmethod_subclass():
    class CustomClassMethod(classmethod):
        pass

    descriptor = m.MyBase.__dict__["custom_classmethod"]
    m.MyBase.custom_classmethod = CustomClassMethod(descriptor.__func__)
    m.add_custom_classmethod_overload()
    assert m.MyBase.custom_classmethod() is m.MyBase
    assert m.MyBase.custom_classmethod(41) == 42


def test_bound_classmethod_is_cpp_function():
    assert m.is_cpp_function(m.MyBase.stateless_classmethod)
    assert m.call_with_my_derived(
        m.MyBase.__dict__["stateless_classmethod"].__func__
    ) is (m.MyDerived)
    # The stateless shortcut in functional.h must not drop the bound class.
    with pytest.raises(TypeError):
        m.call_with_my_derived(m.MyBase.stateless_classmethod)


def test_classmethod_override_with_other_method_kinds():
    assert m.MyDerived.make().instance_override(41) == 42
    assert m.MyDerived.static_override(41) == 43
    assert m.MyBase.instance_override() is m.MyBase
    assert m.MyBase.static_override() is m.MyBase


def test_type():
    assert m.check_type(1) == m.DerivedClass1
    with pytest.raises(RuntimeError) as execinfo:
        m.check_type(0)

    assert "pybind11::detail::get_type_info: unable to find type info" in str(
        execinfo.value
    )
    assert "Invalid" in str(execinfo.value)

    # Currently not supported
    # See https://github.com/pybind/pybind11/issues/2486
    # assert m.check_type(2) == int


def test_type_of_py():
    assert m.get_type_of(1) == int
    assert m.get_type_of(m.DerivedClass1()) == m.DerivedClass1
    assert m.get_type_of(int) == type


def test_type_of_classic():
    assert m.get_type_classic(1) == int
    assert m.get_type_classic(m.DerivedClass1()) == m.DerivedClass1
    assert m.get_type_classic(int) == type


def test_type_of_py_nodelete():
    # If the above test deleted the class, this will segfault
    assert m.get_type_of(m.DerivedClass1()) == m.DerivedClass1


def test_as_type_py():
    assert m.as_type(int) == int

    with pytest.raises(TypeError):
        assert m.as_type(1) == int

    with pytest.raises(TypeError):
        assert m.as_type(m.DerivedClass1()) == m.DerivedClass1


def test_docstrings(doc):
    assert doc(UserType) == "A `py::class_` type for testing"
    assert UserType.__name__ == "UserType"
    assert UserType.__module__ == "pybind11_tests"
    assert UserType.get_value.__name__ == "get_value"
    assert UserType.get_value.__module__ == "pybind11_tests"

    assert (
        doc(UserType.get_value)
        == """
        get_value(self: m.UserType) -> int

        Get value using a method
    """
    )
    assert doc(UserType.value) == "Get/set value using a property"

    assert (
        doc(m.NoConstructor.new_instance)
        == """
        new_instance() -> m.class_.NoConstructor

        Return an instance
    """
    )


def test_qualname(doc):
    """Tests that a properly qualified name is set in __qualname__ and that
    generated docstrings properly use it and the module name"""
    assert m.NestBase.__qualname__ == "NestBase"
    assert m.NestBase.Nested.__qualname__ == "NestBase.Nested"

    assert (
        doc(m.NestBase.__init__)
        == """
        __init__(self: m.class_.NestBase) -> None
    """
    )
    assert (
        doc(m.NestBase.g)
        == """
        g(self: m.class_.NestBase, arg0: m.class_.NestBase.Nested) -> None
    """
    )
    assert (
        doc(m.NestBase.Nested.__init__)
        == """
        __init__(self: m.class_.NestBase.Nested) -> None
    """
    )
    assert (
        doc(m.NestBase.Nested.fn)
        == """
        fn(self: m.class_.NestBase.Nested, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: m.class_.NestBase, arg2: m.class_.NestBase.Nested) -> None
    """
    )
    assert (
        doc(m.NestBase.Nested.fa)
        == """
        fa(self: m.class_.NestBase.Nested, a: typing.SupportsInt | typing.SupportsIndex, b: m.class_.NestBase, c: m.class_.NestBase.Nested) -> None
    """
    )
    assert m.NestBase.__module__ == "pybind11_tests.class_"
    assert m.NestBase.Nested.__module__ == "pybind11_tests.class_"
    # tp_name (as reported by obj_class_name and CPython error messages) must
    # include the enclosing class, not just the module and the bare name.
    expected_tp_name = (
        "NestBase.Nested" if env.PYPY else "pybind11_tests.class_.NestBase.Nested"
    )
    assert m.obj_class_name(m.NestBase.Nested) == expected_tp_name
    if env.CPYTHON:
        with pytest.raises(
            AttributeError,
            match=r"'pybind11_tests\.class_\.NestBase\.Nested' object has no attribute",
        ):
            _ = m.NestBase.Nested().nonexisting_attribute


@pytest.mark.parametrize(
    ("placement", "name"),
    [
        ("module", "Simple"),
        ("module", "a.b"),
        ("module", "a.b.c"),
        ("module", "a[b]"),
        ("module", "a[b.c]"),
        ("module", "a.b[c]"),
        ("nested", "a[b.c]"),
        ("child", "Child"),
        ("custom", "a[b.c]"),
    ],
)
def test_class_names_match_type(request, placement, name):
    """Bound classes follow Python's naming rules, including literal dots."""
    if placement == "custom" and env.LIMITED_API:
        pytest.skip("py::custom_type_setup is not available under Py_LIMITED_API")
    scopes = {
        "module": m.class_names,
        "nested": m.NestBase,
        "child": getattr(m.class_names, "a[b.c]"),
        "custom": getattr(m.class_names, "custom", None),
    }
    scope = scopes[placement]
    cls = getattr(scope, name)
    module = scope.__name__ if isinstance(scope, type(m)) else scope.__module__
    namespace = {"__module__": module}
    if placement in {"nested", "child"}:
        # type() needs an explicit qualified name for a dynamically nested class.
        parent_name = "NestBase" if placement == "nested" else "a[b.c]"
        parent = type(parent_name, (), {"__module__": module})
        namespace["__qualname__"] = f"{parent.__qualname__}.{name}"
    reference = type(name, (), namespace)
    assert cls.__qualname__ == reference.__qualname__
    assert cls.__module__ == reference.__module__
    obj = cls()
    assert obj.echo() is obj
    assert f"{reference.__module__}.{reference.__qualname__}" in cls.echo.__doc__
    if "." in name and (env.GRAALPY or (env.PYPY and sys.version_info >= (3, 12))):
        request.applymarker(
            pytest.mark.xfail(reason="The interpreter shortens dotted __name__")
        )
    assert cls.__name__ == reference.__name__
    assert getattr(scope, cls.__name__) is cls


@pytest.mark.skipif(
    env.PYPY or env.GRAALPY, reason="Tests CPython's type creation paths"
)
def test_class_names_with_frozen_metaclass():
    class FrozenNames(type(m.NestBase)):
        def __setattr__(cls, name, value):
            if name in {"__name__", "__qualname__"}:
                raise TypeError("class names are frozen after creation")
            super().__setattr__(name, value)

    module_class, nested_class = m.class_names.bind_with_metaclass(
        m.class_names, m.NestBase, FrozenNames
    )
    assert module_class.__name__ == "Frozen[pkg.Value]"
    assert module_class.__qualname__ == "Frozen[pkg.Value]"
    assert nested_class.__name__ == "FrozenInner"
    assert nested_class.__qualname__ == "NestBase.FrozenInner"
    for cls in (module_class, nested_class):
        assert isinstance(cls, FrozenNames)
        obj = cls()
        assert obj.echo() is obj
        with pytest.raises(TypeError, match="class names are frozen after creation"):
            cls.__name__ = "Renamed"


def test_inheritance(msg):
    roger = m.Rabbit("Rabbit")
    assert roger.name() + " is a " + roger.species() == "Rabbit is a parrot"
    assert m.pet_name_species(roger) == "Rabbit is a parrot"

    polly = m.Pet("Polly", "parrot")
    assert polly.name() + " is a " + polly.species() == "Polly is a parrot"
    assert m.pet_name_species(polly) == "Polly is a parrot"

    molly = m.Dog("Molly")
    assert molly.name() + " is a " + molly.species() == "Molly is a dog"
    assert m.pet_name_species(molly) == "Molly is a dog"

    fred = m.Hamster("Fred")
    assert fred.name() + " is a " + fred.species() == "Fred is a rodent"

    assert m.dog_bark(molly) == "Woof!"

    with pytest.raises(TypeError) as excinfo:
        m.dog_bark(polly)
    assert (
        msg(excinfo.value)
        == """
        dog_bark(): incompatible function arguments. The following argument types are supported:
            1. (arg0: m.class_.Dog) -> str

        Invoked with: <m.class_.Pet object at 0>
    """
    )

    with pytest.raises(TypeError) as excinfo:
        m.Chimera("lion", "goat")
    assert "No constructor defined!" in str(excinfo.value)


def test_inheritance_init(msg):
    # Single base
    class Python(m.Pet):
        def __init__(self):
            pass

    with pytest.raises(TypeError) as exc_info:
        Python()
    expected = "m.class_.Pet.__init__() must be called when overriding __init__"
    assert msg(exc_info.value) == expected

    # Multiple bases
    class RabbitHamster(m.Rabbit, m.Hamster):
        def __init__(self):
            m.Rabbit.__init__(self, "RabbitHamster")

    with pytest.raises(TypeError) as exc_info:
        RabbitHamster()
    expected = "m.class_.Hamster.__init__() must be called when overriding __init__"
    assert msg(exc_info.value) == expected


def test_new_bypasses_init():
    """`__new__` allocates the Python object but not the C++ one; using the instance before
    `__init__` has run must raise instead of segfaulting."""

    class PythonDerived(m.NewNoInit):
        pass

    for cls in (m.NewNoInit, PythonDerived):
        obj = cls.__new__(cls)
        for use in (obj.data, obj.v_data, obj.__getstate__):
            with pytest.raises(ValueError) as exc_info:
                use()
            assert "Python instance is uninitialized" in str(exc_info.value)
            assert "NewNoInit" in str(exc_info.value)

        # Calling `__init__()` is the sanctioned way to finish an object made with `__new__()`.
        obj.__init__(42)
        assert obj.data() == 42
        assert obj.v_data() == 42


def test_new_then_setstate():
    """`__new__` must not be blocked: pickle relies on it, and `__setstate__` finishes the
    object off. This walks the protocol by hand, then checks the real thing."""
    real_obj = m.NewNoInit(42)
    assert real_obj.data() == 42
    state = real_obj.__getstate__()

    obj = m.NewNoInit.__new__(m.NewNoInit)  # NEWOBJ
    obj.__setstate__(state)  # BUILD
    assert obj.data() == 42
    assert obj.v_data() == 42

    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.loads(pickle.dumps(m.NewNoInit(7), protocol)).v_data() == 7


def test_failed_old_style_init_does_not_leave_lazy_storage():
    """If an old-style placement-new `__init__` throws before constructing the value, the
    lazily allocated storage must not linger: later use must still raise, not segfault."""
    obj = m.OldStyleInit.__new__(m.OldStyleInit)
    with pytest.raises(RuntimeError, match="negative data"):
        obj.__init__(-1)

    # The failed __init__ already lazily allocated storage for `self`, so without cleanup the
    # uninitialized-instance guard never fires again and this reads a garbage vtable pointer.
    with pytest.raises(ValueError, match="uninitialized"):
        obj.v_data()

    # A successful retry is still allowed.
    obj.__init__(42)
    assert obj.v_data() == 42


def test_old_style_setstate_remains_supported():
    """Deprecated placement-new `__setstate__` may still obtain storage inside its callback."""
    obj = m.OldStyleInit.__new__(m.OldStyleInit)
    obj.__setstate__(43)
    assert obj.data() == 43


def test_old_style_init_reentrant_load_current_limitation():
    """The historical broad lazy-allocation window retained during an old-style constructor
    chain can expose a pointer to unconstructed storage through a reentrant load."""
    obj = m.OldStyleInit.__new__(m.OldStyleInit)
    seen = {}

    class LoadOnIndex:
        def __index__(self):
            # This pointer-only probe deliberately does not inspect or dereference the storage.
            seen["exposed"] = m.expose_old_style_init_pointer(obj)
            raise TypeError("stop the constructor")

    with pytest.raises(TypeError):
        obj.__init__(LoadOnIndex())

    assert seen == {"exposed": True}

    # Failure cleanup removes the raw storage, so subsequent ordinary loads are rejected and a
    # normal initialization retry remains possible.
    with pytest.raises(ValueError, match="uninitialized"):
        m.expose_old_style_init_pointer(obj)
    obj.__init__(44)
    assert obj.data() == 44


def test_old_style_init_cleans_multiple_inheritance_sibling_storage():
    """The old-style compatibility window is instance-wide, so a reentrant load can lazily
    allocate an unconstructed sibling base slot. Scope cleanup must reset that slot too."""

    class Derived(m.OldStyleInit, m.NewNoInit):
        pass

    obj = Derived.__new__(Derived)
    seen = {}

    class LoadSiblingOnIndex:
        def __index__(self):
            # Deliberately obtain but do not dereference the sibling's unconstructed storage.
            seen["exposed"] = m.expose_new_no_init_pointer(obj)
            return 45

    m.OldStyleInit.__init__(obj, LoadSiblingOnIndex())

    assert seen == {"exposed": True}
    assert m.OldStyleInit.data(obj) == 45
    with pytest.raises(ValueError, match="uninitialized"):
        m.expose_new_no_init_pointer(obj)

    # The sibling slot remains usable after the old-style constructor returns.
    m.NewNoInit.__init__(obj, 46)
    assert m.OldStyleInit.data(obj) == 45
    assert m.NewNoInit.data(obj) == 46


def test_reentrant_load_during_new_style_init():
    """New-style constructors never need lazy allocation, so passing the half-built instance
    to another bound function while `__init__` runs must raise, not hand out garbage."""
    obj = m.NewNoInit.__new__(m.NewNoInit)
    seen = {}

    class Evil:
        def __index__(self):
            # Runs during int conversion of a pure new-style constructor. Its chain has no
            # compatibility window for lazy allocation.
            try:
                seen["data"] = obj.data()
            except ValueError as exc:
                seen["error"] = exc
            raise TypeError("stop the constructor")

    with pytest.raises(TypeError):
        obj.__init__(Evil())

    assert "data" not in seen, f"handed out uninitialized storage: {seen['data']!r}"
    assert "error" in seen


@pytest.mark.parametrize(
    "mock_return_value", [None, (1, 2, 3), m.Pet("Polly", "parrot"), m.Dog("Molly")]
)
def test_mock_new(mock_return_value):
    with mock.patch.object(
        m.Pet, "__new__", return_value=mock_return_value
    ) as mock_new:
        obj = m.Pet("Noname", "Nospecies")
    assert obj is mock_return_value
    mock_new.assert_called_once_with(m.Pet, "Noname", "Nospecies")


def test_automatic_upcasting():
    assert type(m.return_class_1()).__name__ == "DerivedClass1"
    assert type(m.return_class_2()).__name__ == "DerivedClass2"
    assert type(m.return_none()).__name__ == "NoneType"
    # Repeat these a few times in a random order to ensure no invalid caching is applied
    assert type(m.return_class_n(1)).__name__ == "DerivedClass1"
    assert type(m.return_class_n(2)).__name__ == "DerivedClass2"
    assert type(m.return_class_n(0)).__name__ == "BaseClass"
    assert type(m.return_class_n(2)).__name__ == "DerivedClass2"
    assert type(m.return_class_n(2)).__name__ == "DerivedClass2"
    assert type(m.return_class_n(0)).__name__ == "BaseClass"
    assert type(m.return_class_n(1)).__name__ == "DerivedClass1"


def test_isinstance():
    objects = [(), {}, m.Pet("Polly", "parrot")] + [m.Dog("Molly")] * 4
    expected = (True, True, True, True, True, False, False)
    assert m.check_instances(objects) == expected


def test_mismatched_holder():
    import re

    with pytest.raises(RuntimeError) as excinfo:
        m.mismatched_holder_1()
    assert re.match(
        'generic_type: type ".*MismatchDerived1" does not have a non-default '
        'holder type while its base ".*MismatchBase1" does',
        str(excinfo.value),
    )

    with pytest.raises(RuntimeError) as excinfo:
        m.mismatched_holder_2()
    assert re.match(
        'generic_type: type ".*MismatchDerived2" has a non-default holder type '
        'while its base ".*MismatchBase2" does not',
        str(excinfo.value),
    )


def test_mismatched_smart_holder():
    with pytest.raises(
        RuntimeError,
        match='generic_type: type "MismatchDerivedSmart" uses py::smart_holder '
        'as its holder type while its base ".*MismatchBaseShared" uses std::shared_ptr',
    ):
        m.mismatched_holder_shared_base_smart_derived()

    with pytest.raises(
        RuntimeError,
        match='generic_type: type "MismatchDerivedShared" uses std::shared_ptr '
        'as its holder type while its base ".*MismatchBaseSmart" uses py::smart_holder',
    ):
        m.mismatched_holder_smart_base_shared_derived()


def test_mismatched_holder_python_base():
    with pytest.raises(
        RuntimeError,
        match='generic_type: type "MismatchDerivedHandle" does not have a non-default '
        'holder type while its base ".*MismatchBaseHandle" does',
    ):
        m.mismatched_holder_python_base()


def test_mismatched_smart_holder_python_base():
    with pytest.raises(
        RuntimeError,
        match='generic_type: type "MismatchDerivedSmartHandle" uses py::smart_holder '
        'as its holder type while its base ".*MismatchBaseSharedHandle" uses std::shared_ptr',
    ):
        m.mismatched_smart_holder_python_base()


def test_override_static():
    """#511: problem with inheritance + overwritten def_static"""
    b = m.MyBase.make()
    d1 = m.MyDerived.make2()
    d2 = m.MyDerived.make()

    assert isinstance(b, m.MyBase)
    assert isinstance(d1, m.MyDerived)
    assert isinstance(d2, m.MyDerived)


def test_implicit_conversion_life_support():
    """Ensure the lifetime of temporary objects created for implicit conversions"""
    assert m.implicitly_convert_argument(UserType(5)) == 5
    assert m.implicitly_convert_variable(UserType(5)) == 5

    assert "outside a bound function" in m.implicitly_convert_variable_fail(UserType(5))


def test_operator_new_delete(capture):
    """Tests that class-specific operator new/delete functions are invoked"""

    class SubAliased(m.AliasedHasOpNewDelSize):
        pass

    with capture:
        a = m.HasOpNewDel()
        b = m.HasOpNewDelSize()
        d = m.HasOpNewDelBoth()
    assert (
        capture
        == """
        A new 8
        B new 4
        D new 32
    """
    )
    sz_alias = str(m.AliasedHasOpNewDelSize.size_alias)
    sz_noalias = str(m.AliasedHasOpNewDelSize.size_noalias)
    with capture:
        c = m.AliasedHasOpNewDelSize()
        c2 = SubAliased()
    assert capture == ("C new " + sz_noalias + "\n" + "C new " + sz_alias + "\n")

    with capture:
        del a
        pytest.gc_collect()
        del b
        pytest.gc_collect()
        del d
        pytest.gc_collect()
    assert (
        capture
        == """
        A delete
        B delete 4
        D delete
    """
    )

    with capture:
        del c
        pytest.gc_collect()
        del c2
        pytest.gc_collect()
    assert capture == ("C delete " + sz_noalias + "\n" + "C delete " + sz_alias + "\n")


def test_bind_protected_functions():
    """Expose protected member functions to Python using a helper class"""
    a = m.ProtectedA()
    assert a.foo() == 42

    b = m.ProtectedB()
    assert b.foo() == 42
    assert m.read_foo(b.void_foo()) == 42
    assert m.pointers_equal(b.get_self(), b)

    class C(m.ProtectedB):
        def __init__(self):
            m.ProtectedB.__init__(self)

        def foo(self):
            return 0

    c = C()
    assert c.foo() == 0


def test_brace_initialization():
    """Tests that simple POD classes can be constructed using C++11 brace initialization"""
    a = m.BraceInitialization(123, "test")
    assert a.field1 == 123
    assert a.field2 == "test"

    # Tests that a non-simple class doesn't get brace initialization (if the
    # class defines an initializer_list constructor, in particular, it would
    # win over the expected constructor).
    b = m.NoBraceInitialization([123, 456])
    assert b.vec == [123, 456]


@pytest.mark.xfail("env.PYPY or env.GRAALPY")
def test_class_refcount():
    """Instances must correctly increase/decrease the reference count of their types (#1029)"""

    class PyDog(m.Dog):
        pass

    for cls in m.Dog, PyDog:
        pytest.gc_collect()  # Garbage from earlier tests can hold a reference
        refcount_1 = refcount_immortal(cls)
        molly = [cls("Molly") for _ in range(10)]
        refcount_2 = refcount_immortal(cls)

        del molly
        pytest.gc_collect()
        refcount_3 = refcount_immortal(cls)

        # Python may report a large value here (above 30 bits), that's also fine
        assert refcount_1 == refcount_3
        assert (refcount_2 > refcount_1) or (
            refcount_2 == refcount_1 and refcount_1 >= 2**29
        )


def test_reentrant_implicit_conversion_failure(msg):
    # ensure that there is no runaway reentrant implicit conversion (#1035)
    with pytest.raises(TypeError) as excinfo:
        m.BogusImplicitConversion(0)
    assert (
        msg(excinfo.value)
        == """
        __init__(): incompatible constructor arguments. The following argument types are supported:
            1. m.class_.BogusImplicitConversion(arg0: m.class_.BogusImplicitConversion)

        Invoked with: 0
    """
    )


def test_error_after_conversions():
    with pytest.raises(TypeError) as exc_info:
        m.test_error_after_conversions("hello")
    assert str(exc_info.value).startswith(
        "Unable to convert function return value to a Python type!"
    )


def test_aligned():
    if hasattr(m, "Aligned"):
        p = m.Aligned().ptr()
        assert p % 1024 == 0


# https://foss.heptapod.net/pypy/pypy/-/issues/2742
@pytest.mark.xfail("env.PYPY")
def test_final():
    with pytest.raises(TypeError) as exc_info:

        class PyFinalChild(m.IsFinal):
            pass

    assert str(exc_info.value).endswith("is not an acceptable base type")


# https://foss.heptapod.net/pypy/pypy/-/issues/2742
@pytest.mark.xfail("env.PYPY")
def test_non_final_final():
    with pytest.raises(TypeError) as exc_info:

        class PyNonFinalFinalChild(m.IsNonFinalFinal):
            pass

    assert str(exc_info.value).endswith("is not an acceptable base type")


# https://github.com/pybind/pybind11/issues/1878
def test_exception_rvalue_abort():
    with pytest.raises(RuntimeError):
        m.PyPrintDestructor().throw_something()
    # The destructor calls Python; on PyPy, a later GC at an arbitrary point can abort
    pytest.gc_collect()


# https://github.com/pybind/pybind11/issues/1568
def test_multiple_instances_with_same_pointer():
    n = 100
    instances = [m.SamePointer() for _ in range(n)]
    for i in range(n):
        # We need to reuse the same allocated memory for with a different type,
        # to ensure the bug in `deregister_instance_impl` is detected. Otherwise
        # `Py_TYPE(self) == Py_TYPE(it->second)` will still succeed, even though
        # the `instance` is already deleted.
        instances[i] = m.Empty()
    # No assert: if this does not trigger the error
    #   pybind11_fail("pybind11_object_dealloc(): Tried to deallocate unregistered instance!");
    # and just completes without crashing, we're good.


# https://github.com/pybind/pybind11/issues/1624
def test_base_and_derived_nested_scope():
    assert issubclass(m.DerivedWithNested, m.BaseWithNested)
    assert m.BaseWithNested.Nested != m.DerivedWithNested.Nested
    assert m.BaseWithNested.Nested.get_name() == "BaseWithNested::Nested"
    assert m.DerivedWithNested.Nested.get_name() == "DerivedWithNested::Nested"


def test_register_duplicate_class():
    import types

    module_scope = types.ModuleType("module_scope")
    with pytest.raises(RuntimeError) as exc_info:
        m.register_duplicate_class_name(module_scope)
    expected = (
        'generic_type: cannot initialize type "Duplicate": '
        "an object with that name is already defined"
    )
    assert str(exc_info.value) == expected
    with pytest.raises(RuntimeError) as exc_info:
        m.register_duplicate_class_type(module_scope)
    expected = 'generic_type: type "YetAnotherDuplicate" is already registered!'
    assert str(exc_info.value) == expected

    class ClassScope:
        pass

    with pytest.raises(RuntimeError) as exc_info:
        m.register_duplicate_nested_class_name(ClassScope)
    expected = (
        'generic_type: cannot initialize type "DuplicateNested": '
        "an object with that name is already defined"
    )
    assert str(exc_info.value) == expected
    with pytest.raises(RuntimeError) as exc_info:
        m.register_duplicate_nested_class_type(ClassScope)
    expected = 'generic_type: type "YetAnotherDuplicateNested" is already registered!'
    assert str(exc_info.value) == expected


def test_pr4220_tripped_over_this():
    assert (
        m.Empty0().get_msg()
        == "This is really only meant to exercise successful compilation."
    )


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
def test_all_type_info_multithreaded():
    # See PR #5419 for background.
    import threading

    from pybind11_tests import TestContext

    class Context(TestContext):
        pass

    num_runs = 10
    num_threads = 4
    barrier = threading.Barrier(num_threads)

    def func():
        barrier.wait()
        with Context():
            pass

    for _ in range(num_runs):
        threads = [threading.Thread(target=func) for _ in range(num_threads)]
        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()


def test_cast_unregistered_type():
    for func in (
        m.cast_unregistered_type,
        m.cast_unregistered_type_in_vector,
        m.append_unregistered_type,
        lambda: m.setattr_unregistered_type(m),
    ):
        with pytest.raises(TypeError, match="Unregistered type"):
            func()


def test_cast_null_result():
    with pytest.raises(RuntimeError, match="Unable to convert .* to Python object"):
        m.cast_null_result()


def test_instantiate_pybind11_object_base():
    base = m.NoConstructor.__base__
    assert base.__name__.startswith("pybind11_object")
    with pytest.raises(TypeError, match="no pybind11-registered base types"):
        base()

    class Derived(base):
        pass

    with pytest.raises(TypeError, match="no pybind11-registered base types"):
        Derived()

    # PyPy reads __module__ to make a qualified type name
    class NoModule(base):
        __module__ = None

    with pytest.raises(TypeError, match="no pybind11-registered base types"):
        NoModule()


@pytest.mark.skipif(
    not hasattr(m, "call_with_failing_calloc"), reason="Needs PyMem_SetAllocator"
)
def test_instance_allocation_failure():
    # Two registered bases give the non-simple layout, which allocates
    class Derived(m.NoConstructor, m.BaseClass):
        pass

    with pytest.raises(MemoryError):
        m.call_with_failing_calloc(Derived)

    gc.collect()
    assert not any(type(o) is Derived for o in gc.get_objects())

    if hasattr(m, "ref_events_with_failing_calloc"):
        created, destroyed = m.ref_events_with_failing_calloc(Derived)
        assert created == destroyed


@pytest.mark.skipif(
    not hasattr(m, "call_with_failing_object_alloc"),
    reason="Needs PyMem_SetAllocator",
)
def test_type_info_cache_failure():
    class Derived(m.NoConstructor, m.BaseClass):
        pass

    assert not m.has_type_info_cache(Derived)
    # The weakref that removes the cache entry cannot be made
    with pytest.raises(MemoryError):
        m.call_with_failing_object_alloc(Derived)
    assert not m.has_type_info_cache(Derived)

    with pytest.raises(TypeError, match="No constructor defined"):
        Derived()
    assert m.has_type_info_cache(Derived)
