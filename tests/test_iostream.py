from __future__ import annotations

import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import pytest

import env
from pybind11_tests import iostream as m

if env.WIN:
    wv_build = sys.getwindowsversion().build
    skip_if_ge = 26100
    if wv_build >= skip_if_ge:
        pytest.skip(
            f"Windows build {wv_build} >= {skip_if_ge}:"
            " Skipping iostream capture (redirection regression needs investigation)",
            allow_module_level=True,
        )


def test_captured(capsys):
    msg = "I've been redirected to Python, I hope!"
    m.captured_output(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr

    m.captured_err(msg)
    stdout, stderr = capsys.readouterr()
    assert not stdout
    assert stderr == msg


def test_captured_large_string(capsys):
    # Make this bigger than the buffer used on the C++ side: 1024 chars
    msg = "I've been redirected to Python, I hope!"
    msg = msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_2byte_offset0(capsys):
    msg = "\u07ff"
    msg = "" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_2byte_offset1(capsys):
    msg = "\u07ff"
    msg = "1" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_3byte_offset0(capsys):
    msg = "\uffff"
    msg = "" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_3byte_offset1(capsys):
    msg = "\uffff"
    msg = "1" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_3byte_offset2(capsys):
    msg = "\uffff"
    msg = "12" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_4byte_offset0(capsys):
    msg = "\U0010ffff"
    msg = "" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_4byte_offset1(capsys):
    msg = "\U0010ffff"
    msg = "1" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_4byte_offset2(capsys):
    msg = "\U0010ffff"
    msg = "12" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_captured_utf8_4byte_offset3(capsys):
    msg = "\U0010ffff"
    msg = "123" + msg * (1024 // len(msg) + 1)

    m.captured_output_default(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_guard_capture(capsys):
    msg = "I've been redirected to Python, I hope!"
    m.guard_output(msg)
    stdout, stderr = capsys.readouterr()
    assert stdout == msg
    assert not stderr


def test_series_captured(capture):
    with capture:
        m.captured_output("a")
        m.captured_output("b")
    assert capture == "ab"


def test_flush(capfd):
    msg = "(not flushed)"
    msg2 = "(flushed)"

    with m.ostream_redirect():
        m.noisy_function(msg, flush=False)
        stdout, _stderr = capfd.readouterr()
        assert not stdout

        m.noisy_function(msg2, flush=True)
        stdout, _stderr = capfd.readouterr()
        assert stdout == msg + msg2

        m.noisy_function(msg, flush=False)

    stdout, _stderr = capfd.readouterr()
    assert stdout == msg


def test_not_captured(capfd):
    msg = "Something that should not show up in log"
    stream = StringIO()
    with redirect_stdout(stream):
        m.raw_output(msg)
    stdout, stderr = capfd.readouterr()
    assert stdout == msg
    assert not stderr
    assert not stream.getvalue()

    stream = StringIO()
    with redirect_stdout(stream):
        m.captured_output(msg)
    stdout, stderr = capfd.readouterr()
    assert not stdout
    assert not stderr
    assert stream.getvalue() == msg


def test_err(capfd):
    msg = "Something that should not show up in log"
    stream = StringIO()
    with redirect_stderr(stream):
        m.raw_err(msg)
    stdout, stderr = capfd.readouterr()
    assert not stdout
    assert stderr == msg
    assert not stream.getvalue()

    stream = StringIO()
    with redirect_stderr(stream):
        m.captured_err(msg)
    stdout, stderr = capfd.readouterr()
    assert not stdout
    assert not stderr
    assert stream.getvalue() == msg


def test_multi_captured(capfd):
    stream = StringIO()
    with redirect_stdout(stream):
        m.captured_output("a")
        m.raw_output("b")
        m.captured_output("c")
        m.raw_output("d")
    stdout, _stderr = capfd.readouterr()
    assert stdout == "bd"
    assert stream.getvalue() == "ac"


def test_dual(capsys):
    m.captured_dual("a", "b")
    stdout, stderr = capsys.readouterr()
    assert stdout == "a"
    assert stderr == "b"


def test_redirect(capfd):
    msg = "Should not be in log!"
    stream = StringIO()
    with redirect_stdout(stream):
        m.raw_output(msg)
    stdout, _stderr = capfd.readouterr()
    assert stdout == msg
    assert not stream.getvalue()

    stream = StringIO()
    with redirect_stdout(stream), m.ostream_redirect():
        m.raw_output(msg)
    stdout, _stderr = capfd.readouterr()
    assert not stdout
    assert stream.getvalue() == msg

    stream = StringIO()
    with redirect_stdout(stream):
        m.raw_output(msg)
    stdout, _stderr = capfd.readouterr()
    assert stdout == msg
    assert not stream.getvalue()


def test_redirect_err(capfd):
    msg = "StdOut"
    msg2 = "StdErr"

    stream = StringIO()
    with redirect_stderr(stream), m.ostream_redirect(stdout=False):
        m.raw_output(msg)
        m.raw_err(msg2)
    stdout, stderr = capfd.readouterr()
    assert stdout == msg
    assert not stderr
    assert stream.getvalue() == msg2


def test_redirect_both(capfd):
    msg = "StdOut"
    msg2 = "StdErr"

    stream = StringIO()
    stream2 = StringIO()
    with redirect_stdout(stream), redirect_stderr(stream2), m.ostream_redirect():
        m.raw_output(msg)
        m.raw_err(msg2)
    stdout, stderr = capfd.readouterr()
    assert not stdout
    assert not stderr
    assert stream.getvalue() == msg
    assert stream2.getvalue() == msg2


def test_write_reenters_the_redirected_stream(monkeypatch):
    # ``write`` on the target stream is arbitrary Python code, and it is free to write to
    # the same redirected std::cout and flush it. Before the fix the outer flush finished
    # with a pptr() that the re-entrant flush had already reset, so the memmove that
    # preserves a partial UTF-8 sequence read up to 3 bytes from before the start of the
    # buffer and handed them to Python as output.
    chunks = []

    class ReentrantWriter:
        def __init__(self):
            self.busy = False

        def write(self, text):
            chunks.append(text)
            if not self.busy:
                self.busy = True
                try:
                    # Completes the partial code point still sitting in the buffer, and
                    # flushes it from inside the enclosing flush.
                    m.noisy_function(b"\xad", True)
                finally:
                    self.busy = False
            return len(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", ReentrantWriter())
    # "abc" followed by the first two bytes of U+4E2D: an incomplete UTF-8 sequence.
    m.captured_output(b"abc\xe4\xb8")
    assert chunks == ["abc", "\u4e2d"]


def test_write_reenters_with_unrelated_text(monkeypatch):
    # The re-entrant write does not complete the pending partial code point, so the
    # buffer holds invalid UTF-8. This must not raise (and abort in ~pythonbuf).
    chunks = []

    class ReentrantWriter:
        def __init__(self):
            self.busy = False

        def write(self, text):
            chunks.append(text)
            if not self.busy:
                self.busy = True
                try:
                    m.noisy_function("log\n", True)
                finally:
                    self.busy = False
            return len(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", ReentrantWriter())
    m.captured_output(b"abc\xe4\xb8")
    assert chunks == ["abc", "\ufffdlog\n"]


def test_redirect_reentry(capfd):
    # Re-entering the same ``ostream_redirect`` (``__enter__`` twice with no ``__exit__``
    # in between, e.g. nesting the same context manager) must not leave std::cout bound
    # to a freed streambuf. Before the fix the inner redirect recorded a pointer to the
    # buffer owned by the outer redirect that was about to be destroyed, so a later write
    # to std::cout was a use-after-free.
    redirect = m.ostream_redirect(stdout=True, stderr=False)
    redirect.__enter__()
    redirect.__enter__()
    redirect.__exit__()
    m.raw_output("alive")
    stdout, stderr = capfd.readouterr()
    assert stdout == "alive"
    assert not stderr


def test_redirect_out_of_order_exit(capfd):
    # ``__enter__``/``__exit__`` are plain methods, so Python can tear two ``ostream_redirect``
    # objects down in any order. Exiting the outer one first destroys the buffer that the inner
    # one captured as the streambuf to restore, and before the fix exiting the inner one then
    # installed that freed ``pythonbuf`` on std::cout, so the next write was a use-after-free.
    outer = m.ostream_redirect(stdout=True, stderr=False)
    inner = m.ostream_redirect(stdout=True, stderr=False)
    outer.__enter__()
    inner.__enter__()
    outer.__exit__()
    inner.__exit__()
    m.raw_output("alive")
    stdout, stderr = capfd.readouterr()
    assert stdout == "alive"
    assert not stderr


def test_redirect_out_of_order_exit_reentry(capfd):
    # Re-entering the middle of three redirects releases its buffer from under the innermost
    # one, so two live redirects end up recording the same displaced buffer. Unwinding in yet
    # another order then left whichever of the two was not fixed up pointing at a destroyed
    # ``pythonbuf``, which the next write to std::cout installed and used.
    a = m.ostream_redirect(stdout=True, stderr=False)
    b = m.ostream_redirect(stdout=True, stderr=False)
    c = m.ostream_redirect(stdout=True, stderr=False)
    a.__enter__()
    b.__enter__()
    c.__enter__()
    b.__enter__()
    a.__exit__()
    c.__exit__()
    b.__exit__()
    m.raw_output("alive")
    stdout, stderr = capfd.readouterr()
    assert stdout == "alive"
    assert not stderr


def test_redirect_out_of_order_exit_both_streams(capfd):
    # The same out-of-order teardown with both streams redirected: std::cout and std::cerr are
    # tracked separately, so neither chain can hand a buffer to a redirect on the other stream.
    outer = m.ostream_redirect(stdout=True, stderr=True)
    inner = m.ostream_redirect(stdout=True, stderr=True)
    outer.__enter__()
    inner.__enter__()
    outer.__exit__()
    inner.__exit__()
    m.raw_output("out_alive")
    m.raw_err("err_alive")
    stdout, stderr = capfd.readouterr()
    assert stdout == "out_alive"
    assert stderr == "err_alive"


def test_move_redirect(capsys):
    m.move_redirect_output("before_move", "after_move")
    stdout, stderr = capsys.readouterr()
    assert stdout == "before_moveafter_move"
    assert not stderr


def test_move_redirect_unflushed(capsys):
    m.move_redirect_output_unflushed("before_move", "after_move")
    stdout, stderr = capsys.readouterr()
    assert stdout == "before_moveafter_move"
    assert not stderr


def test_move_redirect_null_rdbuf(capsys):
    m.move_redirect_null_rdbuf("hello")
    stdout, stderr = capsys.readouterr()
    assert stdout == "hellohello"
    assert not stderr


def test_null_rdbuf_restored():
    assert m.get_null_rdbuf_restored("test")


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
def test_threading():
    with m.ostream_redirect(stdout=True, stderr=False):
        # start some threads
        threads = [m.TestThread() for _j in range(20)]

        # give the threads some time to fail
        threads[0].sleep()

        # stop all the threads
        for t in threads:
            t.stop()

        for t in threads:
            t.join()

        # if a thread segfaults, we don't get here
        assert True
