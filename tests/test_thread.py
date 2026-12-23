from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading

import pytest

import env
import pybind11_tests
from pybind11_tests import thread as m


class Thread(threading.Thread):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.e = None

    def run(self):
        try:
            for i in range(10):
                self.fn(i, i)
        except Exception as e:
            self.e = e

    def join(self):
        super().join()
        if self.e:
            raise self.e


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
def test_implicit_conversion():
    a = Thread(m.test)
    b = Thread(m.test)
    c = Thread(m.test)
    for x in [a, b, c]:
        x.start()
    for x in [c, b, a]:
        x.join()


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
def test_implicit_conversion_no_gil():
    a = Thread(m.test_no_gil)
    b = Thread(m.test_no_gil)
    c = Thread(m.test_no_gil)
    for x in [a, b, c]:
        x.start()
    for x in [c, b, a]:
        x.join()


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
def test_bind_shared_instance():
    nb_threads = 4
    b = threading.Barrier(nb_threads)

    def access_shared_instance():
        b.wait()
        for _ in range(1000):
            m.EmptyStruct.SharedInstance  # noqa: B018

    threads = [
        threading.Thread(target=access_shared_instance) for _ in range(nb_threads)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
@pytest.mark.parametrize(
    "get_shared",
    [
        m.get_shared_object_classic,
        m.get_shared_object_sh,
        # reference_internal adds a patient to the new wrapper.
        lambda: m.get_shared_object_sh_keep_alive(m),
    ],
)
def test_concurrent_cast_of_shared_cpp_object(get_shared):
    # Only fails under ThreadSanitizer on free-threaded builds; otherwise the race is silent.
    nb_threads = 4
    b = threading.Barrier(nb_threads)

    def cast_shared_object():
        b.wait()
        for _ in range(1000):
            # get_shared() alone never reads the wrapper's flags. Calling value() does.
            get_shared().value()

    threads = [threading.Thread(target=cast_shared_object) for _ in range(nb_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
@pytest.mark.skipif(not m.defined_PYBIND11_HAS_STD_BARRIER, reason="no <barrier>")
@pytest.mark.skipif(env.sys_is_gil_enabled(), reason="Deadlock with the GIL")
def test_pythread_state_clear_destructor():
    class Foo:
        def __del__(self):
            m.acquire_gil()

    m.test_pythread_state_clear_destructor(Foo)


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
@pytest.mark.skipif(env.ANDROID or env.IOS, reason="Requires subprocess support")
@pytest.mark.skipif(
    not env.PY_GIL_DISABLED, reason="The internals lock is a no-op with the GIL"
)
@pytest.mark.skipif(
    not hasattr(m, "start_internals_lock_holder"),
    reason="The stable-ABI internals lock cannot be held from a native thread",
)
def test_dispatch_does_not_need_internals_lock():
    """A bound call must not block on the internals mutex while another thread holds it.

    Regression test for #6159 (item 59): cpp_function::dispatcher() used to reach its
    function_record through get_function_record_PyTypeObject(), which takes the internals lock
    on every call. Runs in a subprocess because on a regression the call under test blocks
    until the holder's watchdog fires.
    """
    script = textwrap.dedent(
        f"""
        import sys

        sys.path.insert(0, {os.path.dirname(env.__file__)!r})
        sys.path.insert(0, {os.path.dirname(pybind11_tests.__file__)!r})

        from pybind11_tests import thread as m

        m.dispatch_noop()  # Warm up any one-time initialization.

        # Positive control: the holder holds the very mutex that internals users take, so a
        # call that needs it can only return after the holder's watchdog fires.
        m.start_internals_lock_holder(1.0)
        m.take_internals_lock()
        assert m.release_internals_lock_holder(), "take_internals_lock() did not block"

        # The call under test: a plain bound call must not need the internals lock at all.
        m.start_internals_lock_holder(5.0)
        m.dispatch_noop()
        released_by_watchdog = m.release_internals_lock_holder()
        assert not released_by_watchdog, "cpp_function::dispatcher() needed the internals lock"
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as ex:
        pytest.fail(
            f"Subprocess did not finish within {ex.timeout} s (deadlock?).\n"
            f"Output:\n{ex.stdout}\n{ex.stderr}"
        )
    assert proc.returncode == 0, (
        f"Subprocess failed with exit code {proc.returncode}.\n"
        f"Output:\n{proc.stdout}\n{proc.stderr}"
    )


@pytest.mark.skipif(
    not hasattr(m, "try_enable_deferred_refcount"),
    reason="Requires CPython 3.14+ free-threading without Py_LIMITED_API",
)
def test_deferred_refcount_enabled():
    # Stored functions, instance method descriptors, their underlying C functions,
    # and legacy-created types should already have deferred refcounting enabled
    # (PyUnstable_Object_EnableDeferredRefcount returns 0 when already enabled).
    assert not m.try_enable_deferred_refcount(m.dispatch_noop)
    meth = m.SharedObjectClassic.__dict__["value"]
    assert not m.try_enable_deferred_refcount(meth)
    assert not m.try_enable_deferred_refcount(meth.__func__)
    assert not m.try_enable_deferred_refcount(m.LegacyDeferredType)

    assert not m.try_enable_deferred_refcount(
        m.SharedObjectClassic.__dict__["static_noop"].__func__
    )

    assert not m.try_enable_deferred_refcount(
        m.SharedObjectClassic.__dict__["value_property"]
    )
    assert not m.try_enable_deferred_refcount(
        m.SharedObjectClassic.__dict__["static_property"]
    )

    # Positive control: unscoped lambdas must NOT enable deferred refcounting so
    # closures keep immediate refcount-0 destruction.
    unscoped = m.make_unscoped_function()
    assert m.try_enable_deferred_refcount(unscoped)
    assert not m.try_enable_deferred_refcount(unscoped)


@pytest.mark.skipif(
    not hasattr(m, "try_enable_deferred_refcount"),
    reason="Requires CPython 3.14+ free-threading without Py_LIMITED_API",
)
def test_deferred_refcount_not_enabled_by_scope():
    # A function that pybind11 does not store must keep refcount-0 destruction,
    # so that its captures are released without a GC run.
    assert m.try_enable_deferred_refcount(m.make_scoped_function())
    meth = m.make_scoped_method()
    assert m.try_enable_deferred_refcount(meth.__func__)
    assert m.try_enable_deferred_refcount(meth)
