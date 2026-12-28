from __future__ import annotations

import builtins
import importlib.machinery
import sys
import types

import pytest

import env
from pybind11_tests import ConstructorStats
from pybind11_tests import modules as m
from pybind11_tests.modules import subsubmodule as ms


def test_nested_modules():
    import pybind11_tests

    assert pybind11_tests.__name__ == "pybind11_tests"
    assert pybind11_tests.modules.__name__ == "pybind11_tests.modules"
    assert (
        pybind11_tests.modules.subsubmodule.__name__
        == "pybind11_tests.modules.subsubmodule"
    )
    assert m.__name__ == "pybind11_tests.modules"
    assert ms.__name__ == "pybind11_tests.modules.subsubmodule"
    assert m.__file__ == ms.__file__

    assert ms.submodule_func() == "submodule_func()"


def test_reference_internal():
    b = ms.B()
    assert str(b.get_a1()) == "A[1]"
    assert str(b.a1) == "A[1]"
    assert str(b.get_a2()) == "A[2]"
    assert str(b.a2) == "A[2]"

    b.a1 = ms.A(42)
    b.a2 = ms.A(43)
    assert str(b.get_a1()) == "A[42]"
    assert str(b.a1) == "A[42]"
    assert str(b.get_a2()) == "A[43]"
    assert str(b.a2) == "A[43]"

    if env.GRAALPY:
        pytest.skip("ConstructorStats is incompatible with GraalPy.")

    astats, bstats = ConstructorStats.get(ms.A), ConstructorStats.get(ms.B)
    assert astats.alive() == 2
    assert bstats.alive() == 1
    del b
    assert astats.alive() == 0
    assert bstats.alive() == 0
    assert astats.values() == ["1", "2", "42", "43"]
    assert bstats.values() == []
    assert astats.default_constructions == 0
    assert bstats.default_constructions == 1
    assert astats.copy_constructions == 0
    assert bstats.copy_constructions == 0
    # assert astats.move_constructions >= 0  # Don't invoke any
    # assert bstats.move_constructions >= 0  # Don't invoke any
    assert astats.copy_assignments == 2
    assert bstats.copy_assignments == 0
    assert astats.move_assignments == 0
    assert bstats.move_assignments == 0


def test_importing():
    from collections import OrderedDict

    from pybind11_tests.modules import OD

    assert OD is OrderedDict


def test_reimport():
    import sys

    import pybind11_tests as x

    del sys.modules["pybind11_tests"]

    # exercise pybind11::detail::get_cached_module()
    import pybind11_tests as y

    assert x is y


@pytest.mark.parametrize(
    "spec", [types.SimpleNamespace(), types.SimpleNamespace(name=None)]
)
def test_cached_create_module_missing_name(spec):
    with pytest.raises(ImportError, match="module spec is missing a name"):
        m.cached_create_module_no_cpp_throw(spec)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_cached_create_module_name_getter_error(error_type):
    err = error_type("name getter failed")

    class Spec:
        @property
        def name(self):
            raise err

    with pytest.raises(error_type) as excinfo:
        m.cached_create_module_no_cpp_throw(Spec())
    assert excinfo.value is err


@pytest.mark.parametrize("raise_on_str", [False, True])
def test_cached_create_module_non_str_name(raise_on_str):
    called = False

    class Name:
        def __str__(self):
            nonlocal called
            called = True
            if raise_on_str:
                raise RuntimeError("__str__ failed")
            return "pybind11_tests"

    with pytest.raises(TypeError, match="module spec name must be a str"):
        m.cached_create_module_no_cpp_throw(types.SimpleNamespace(name=Name()))
    assert not called


@pytest.mark.parametrize("fail_hash", [True, False], ids=["hash", "eq"])
def test_cached_create_module_cache_lookup_error(fail_hash):
    import pybind11_tests

    err = RuntimeError("cache lookup failed")

    class Name(str):
        def __hash__(self):
            if fail_hash:
                raise err
            return super().__hash__()

        def __eq__(self, other):
            raise err

    name = Name("pybind11_tests")
    with pytest.raises(RuntimeError) as excinfo:
        m.cached_create_module_no_cpp_throw(types.SimpleNamespace(name=name))
    assert excinfo.value is err

    original_spec = getattr(pybind11_tests, "__spec__", None)
    if original_spec is not None:
        create_module = getattr(original_spec.loader, "create_module", None)
        if callable(create_module):
            spec = importlib.machinery.ModuleSpec(
                name=name, loader=original_spec.loader, origin=original_spec.origin
            )
            with pytest.raises(RuntimeError) as excinfo:
                create_module(spec)
            assert excinfo.value is err


def test_cached_create_module_success():
    import pybind11_tests

    spec = types.SimpleNamespace(name="pybind11_tests")
    assert m.cached_create_module_no_cpp_throw(spec) is pybind11_tests

    spec = types.SimpleNamespace(name="pybind11_test_uncached_module")
    mod = m.cached_create_module_no_cpp_throw(spec)
    assert isinstance(mod, types.ModuleType)
    assert mod.__name__ == spec.name


@pytest.mark.xfail(
    "env.GRAALPY",
    reason="TODO should be fixed on GraalPy side (failure was introduced by pr #5782)",
)
def test_pydoc():
    """Pydoc needs to be able to provide help() for everything inside a pybind11 module"""
    import pydoc

    import pybind11_tests

    assert pybind11_tests.__name__ == "pybind11_tests"
    assert pybind11_tests.__doc__ == "pybind11 test module"
    assert pydoc.text.docmodule(pybind11_tests)


def test_module_handle_type_name():
    assert (
        m.def_submodule.__doc__
        == "def_submodule(arg0: types.ModuleType, arg1: str) -> types.ModuleType\n"
    )


def test_duplicate_registration():
    """Registering two things with the same name"""

    assert m.duplicate_registration() == []


def test_builtin_key_type():
    """Test that all the keys in the builtin modules have type str.

    Previous versions of pybind11 would add a unicode key in python 2.
    """
    assert all(type(k) == str for k in dir(builtins))


@pytest.mark.skipif(not env.CPYTHON, reason="Relies on sys.getrefcount()")
def test_def_submodule_does_not_leak_filename():
    parent = types.ModuleType("pybind11_test_def_submodule_leak")
    filename = "".join(["not", "_a_real_file.py"])
    parent.__file__ = filename
    child_name = parent.__name__ + ".child"
    try:
        child = m.def_submodule(parent, "child")
        assert child.__file__ is filename
        refcount = sys.getrefcount(filename)
        for _ in range(10):
            assert m.def_submodule(parent, "child") is child
        assert sys.getrefcount(filename) == refcount
    finally:
        sys.modules.pop(child_name, None)


@pytest.mark.xfail("env.PYPY", reason="PyModule_GetName()")
def test_def_submodule_failures():
    sm = m.def_submodule(m, b"ScratchSubModuleName")  # Using bytes to show it works.
    assert sm.__name__ == m.__name__ + "." + "ScratchSubModuleName"
    malformed_utf8 = b"\x80"
    if env.PYPY or env.GRAALPY:
        # It is not worth the effort finding a trigger for a failure when running with PyPy.
        pytest.skip("Sufficiently exercised on platforms other than PyPy/GraalPy.")
    else:
        # Meant to trigger PyModule_GetName() failure:
        sm_name_orig = sm.__name__
        sm.__name__ = malformed_utf8
        try:
            # We want to assert that a bad __name__ causes some kind of failure, although we do not want to exercise
            # the internals of PyModule_GetName(). Currently all supported Python versions raise SystemError. If that
            # changes in future Python versions, simply add the new expected exception types here.
            with pytest.raises(SystemError):
                m.def_submodule(sm, b"SubSubModuleName")
        finally:
            # Clean up to ensure nothing gets upset by a module with an invalid __name__.
            sm.__name__ = sm_name_orig  # Purely precautionary.
    # Meant to trigger PyImport_AddModule() failure:
    with pytest.raises(UnicodeDecodeError):
        m.def_submodule(sm, malformed_utf8)
