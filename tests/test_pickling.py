from __future__ import annotations

import contextlib
import importlib
import os
import pickle
import re
import sys

import pytest

import env
import pybind11_tests
from pybind11_tests import pickling as m


def all_pickle_protocols():
    assert pickle.HIGHEST_PROTOCOL >= 0
    return range(pickle.HIGHEST_PROTOCOL + 1)


@pytest.mark.parametrize("protocol", all_pickle_protocols())
def test_pickle_simple_callable(protocol):
    assert m.simple_callable() == 20220426
    serialized = pickle.dumps(m.simple_callable, protocol=protocol)
    assert b"pybind11_tests.pickling" in serialized
    assert b"simple_callable" in serialized
    deserialized = pickle.loads(serialized)
    assert deserialized() == 20220426
    assert deserialized is m.simple_callable

    # UNUSUAL: function record pickle roundtrip returns a module, not a function record object:
    if not env.PYPY:
        assert (
            pickle.loads(pickle.dumps(m.simple_callable.__self__, protocol=protocol))
            is m
        )
    # This is not expected to create issues because the only purpose of
    # `m.simple_callable.__self__` is to enable pickling: the only method it has is
    # `__reduce_ex__`. Direct access for any other purpose is not supported.
    # Note that `repr(m.simple_callable.__self__)` shows, e.g.:
    # `<pybind11_detail_function_record_v1__gcc_libstdcpp_cxxabi1018 object at 0x...>`
    # It is considered to be as much an implementation detail as the
    # `pybind11::detail::function_record` C++ type is.

    # @rainwoodman suggested that the unusual pickle roundtrip behavior could be
    # avoided by changing `reduce_ex_impl()` to reconstruct, e.g.:
    # `importlib.import_module("pybind11_tests.pickling").simple_callable.__self__`
    # and adding a getter to the `function_record_PyTypeObject` that returns `self`.
    # However, the additional code complexity for this is deemed warranted only if the
    # unusual pickle roundtrip behavior actually creates issues.


@pytest.mark.parametrize("protocol", all_pickle_protocols())
def test_pickle_simple_callable_module_name_is_not_evaluated(protocol):
    # `__name__` is writable, so the reduction must not paste it into source text that the
    # pickle evaluates on load: that puts an arbitrary expression into the pickle.
    marker = "pybind11_test_pickling_injection_marker"
    injected = (
        "pybind11_tests.pickling') if __import__('sys').modules.__setitem__('"
        + marker
        + "', 1) else __import__('importlib').import_module('pybind11_tests.pickling"
    )
    sys.modules.pop(marker, None)
    original_name = m.__name__
    try:
        m.__name__ = injected
        serialized = pickle.dumps(m.simple_callable, protocol=protocol)
    finally:
        m.__name__ = original_name
    assert b"eval" not in serialized
    # Loading fails (there is no such module), but it must not run the injected expression.
    with contextlib.suppress(Exception):
        pickle.loads(serialized)
    assert marker not in sys.modules


@pytest.mark.skipif("env.PYPY", reason="PyPy does not pickle the function record")
def test_pickle_simple_callable_import_module_missing(monkeypatch):
    # The error must propagate as a Python exception, not as a C++ exception that aborts.
    monkeypatch.delattr(importlib, "import_module")
    with pytest.raises(AttributeError, match="import_module"):
        pickle.dumps(m.simple_callable)


@pytest.mark.parametrize("protocol", all_pickle_protocols())
@pytest.mark.parametrize("cls_name", ["Pickleable", "PickleableNew"])
def test_roundtrip(cls_name, protocol):
    cls = getattr(m, cls_name)
    p = cls("test_value")
    p.setExtra1(15)
    p.setExtra2(48)

    if cls_name == "Pickleable" and protocol < 2:
        # Only py::pickle() supports protocols 0 and 1 (issue #3745)
        if env.PYPY:
            pytest.skip(
                "PyPy pickles it, but loads calls __setstate__ on an uninitialized instance"
            )
        with pytest.raises(TypeError):
            pickle.dumps(p, protocol)
        return

    data = pickle.dumps(p, protocol)
    p2 = pickle.loads(data)
    assert p2.value() == p.value()
    assert p2.extra1() == p.extra1()
    assert p2.extra2() == p.extra2()


@pytest.mark.parametrize("cls_name", ["Pickleable", "PickleableNew"])
def test_setstate_on_initialized_instance(cls_name):
    # Issue #1450: this was a silent no-op.
    cls = getattr(m, cls_name)
    p = cls("first")
    state = cls("second").__getstate__()
    with pytest.raises(TypeError, match="already-initialized"):
        p.__setstate__(state)
    assert p.value() == "first"


@pytest.mark.xfail("env.PYPY")
@pytest.mark.parametrize(
    "cls_name",
    [
        pytest.param(
            "PickleableWithDict",
            marks=pytest.mark.skipif(
                sys.version_info in ((3, 14, 0, "beta", 1), (3, 14, 0, "beta", 2)),
                reason="3.14.0b1/2 managed dict bug: https://github.com/python/cpython/issues/133912",
            ),
        ),
        "PickleableWithDictNew",
    ],
)
def test_roundtrip_with_dict(cls_name):
    cls = getattr(m, cls_name)
    p = cls("test_value")
    p.extra = 15
    p.dynamic = "Attribute"

    data = pickle.dumps(p, pickle.HIGHEST_PROTOCOL)
    p2 = pickle.loads(data)
    assert p2.value == p.value
    assert p2.extra == p.extra
    assert p2.dynamic == p.dynamic


class TrackedPickleDerived(m.PickleableWithDictTracked):
    pass


def test_roundtrip_with_tracked_dict():
    p = TrackedPickleDerived(42)
    p.dynamic = "Attribute"
    p2 = pickle.loads(pickle.dumps(p, pickle.HIGHEST_PROTOCOL))
    assert isinstance(p2, TrackedPickleDerived)
    assert p2.value == 42
    assert p2.dynamic == "Attribute"


@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
def test_setstate_dict_lookup_error():
    error = ValueError("dict lookup failed")

    class RaisingDict(m.PickleableWithDictTracked):
        def __getattribute__(self, name):
            if name == "__dict__":
                raise error
            return super().__getattribute__(name)

    pytest.gc_collect()
    assert m.PickleableWithDictTracked.alive() == 0
    p = RaisingDict.__new__(RaisingDict)
    with pytest.raises(ValueError) as excinfo:
        p.__setstate__((42, {"dynamic": "Attribute"}))
    assert excinfo.value is error
    assert m.PickleableWithDictTracked.alive() == 1

    # Release the traceback's reference to the partially initialized instance.
    error.__traceback__ = None
    del excinfo, p
    pytest.gc_collect()
    assert m.PickleableWithDictTracked.alive() == 0


@pytest.mark.skipif(env.TYPES_ARE_IMMORTAL, reason="Requires collectible types")
def test_saved_reduce_ex_outlives_declaring_class():
    env.check_script_success_in_subprocess(
        f"""
        import gc
        import sys
        import weakref

        import pytest

        sys.path.insert(0, {os.path.dirname(env.__file__)!r})
        sys.path.insert(0, {os.path.dirname(pybind11_tests.__file__)!r})

        from pybind11_tests import pickling

        owner = weakref.ref(pickling.PickleableNew)
        reducer = pickling.PickleableNew.__reduce_ex__
        del pickling.PickleableNew
        gc.collect()
        assert owner() is None

        with pytest.raises(TypeError, match="declaring class .* no longer exists"):
            reducer(object(), 2)
        """,
        rerun=1,
    )


class ReduceExMixin:
    def __reduce_ex__(self, protocol):
        return (type(self), (f"mixin:{protocol}",))


class PyDerivedWithMixin(m.PickleableNew, ReduceExMixin):
    pass


@pytest.mark.parametrize("protocol", all_pickle_protocols())
@pytest.mark.parametrize(
    "cls_name", ["ReduceExDerived", "ReduceExAfter", "ReduceExBefore"]
)
def test_pickle_keeps_user_reduce_ex(cls_name, protocol):
    p = getattr(m, cls_name)("x")
    assert pickle.loads(pickle.dumps(p, protocol)).value == f"custom:{protocol}"


def test_modern_protocol_with_hidden_mro():
    class HiddenMRO(type(m.PickleableNew)):
        def __getattribute__(cls, name):
            if name == "__mro__":
                raise AttributeError(name)
            return super().__getattribute__(name)

    class Derived(m.PickleableNew, ReduceExMixin, metaclass=HiddenMRO):
        pass

    assert Derived("x").__reduce_ex__(2) == (Derived, ("mixin:2",))


class ReduceExClassMethodMixin:
    @classmethod
    def __reduce_ex__(cls, protocol):
        return (cls, (f"classmethod:{protocol}",))


class ReduceExStaticMethodMixin:
    @staticmethod
    def __reduce_ex__(protocol):
        return (PyDerivedWithStaticMethod, (f"staticmethod:{protocol}",))


class PyDerivedWithClassMethod(m.PickleableNew, ReduceExClassMethodMixin):
    pass


class PyDerivedWithStaticMethod(m.PickleableNew, ReduceExStaticMethodMixin):
    pass


@pytest.mark.parametrize("protocol", all_pickle_protocols())
@pytest.mark.parametrize(
    ("cls", "kind"),
    [
        (PyDerivedWithMixin, "mixin"),
        (PyDerivedWithClassMethod, "classmethod"),
        (PyDerivedWithStaticMethod, "staticmethod"),
    ],
)
def test_pickle_keeps_mixin_reduce_ex(cls, kind, protocol):
    p = cls("x")
    assert pickle.loads(pickle.dumps(p, protocol)).value() == f"{kind}:{protocol}"


@pytest.mark.parametrize("protocol", all_pickle_protocols())
def test_enum_pickle(protocol):
    from pybind11_tests import enums as e

    data = pickle.dumps(e.EOne, protocol)
    assert e.EOne == pickle.loads(data)


#
# exercise_trampoline
#
class SimplePyDerived(m.SimpleBase):
    pass


def test_roundtrip_simple_py_derived():
    p = SimplePyDerived()
    p.num = 202
    p.stored_in_dict = 303
    data = pickle.dumps(p, pickle.HIGHEST_PROTOCOL)
    p2 = pickle.loads(data)
    assert isinstance(p2, SimplePyDerived)
    assert p2.num == 202
    assert p2.stored_in_dict == 303


def test_roundtrip_simple_cpp_derived():
    p = m.make_SimpleCppDerivedAsBase()
    assert m.check_dynamic_cast_SimpleCppDerived(p)
    p.num = 404
    if not env.PYPY:
        # To ensure that this unit test is not accidentally invalidated.
        with pytest.raises(AttributeError):
            # Mimics the `setstate` C++ implementation.
            setattr(p, "__dict__", {})  # noqa: B010
    data = pickle.dumps(p, pickle.HIGHEST_PROTOCOL)
    p2 = pickle.loads(data)
    assert isinstance(p2, m.SimpleBase)
    assert p2.num == 404
    # Issue #3062: pickleable base C++ classes can incur object slicing
    #              if derived typeid is not registered with pybind11
    assert not m.check_dynamic_cast_SimpleCppDerived(p2)


def test_new_style_pickle_getstate_pos_only():
    assert (
        re.match(
            r"^__getstate__\(self: [\w\.]+, /\)", m.PickleableNew.__getstate__.__doc__
        )
        is not None
    )
    assert (
        re.match(
            r"^__reduce_ex__\(self: object, protocol: [^,]+, /\)",
            m.PickleableNew.__reduce_ex__.__doc__,
        )
        is not None
    )
    if hasattr(m, "PickleableWithDictNew"):
        assert (
            re.match(
                r"^__getstate__\(self: [\w\.]+, /\)",
                m.PickleableWithDictNew.__getstate__.__doc__,
            )
            is not None
        )
