/*
    pybind11/pytypes-inl.h: Out-of-line definitions for pytypes.h

    Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

// Every function defined here must start with PYBIND11_INLINE (or
// PYBIND11_NOINLINE_ATTR PYBIND11_INLINE). In the default header-only mode this file is
// included at the bottom of pytypes.h; when PYBIND11_PRECOMPILED is defined it is only
// compiled into the pybind11 static library (see src/).

#pragma once

#include "pytypes.h"

#include <initializer_list>
#include <string>

PYBIND11_NAMESPACE_BEGIN(PYBIND11_NAMESPACE)
PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_INLINE error_fetch_and_normalize::error_fetch_and_normalize(const char *called) {
    PyErr_Fetch(&m_type.ptr(), &m_value.ptr(), &m_trace.ptr());
    if (!m_type) {
        pybind11_fail("Internal error: " + std::string(called)
                      + " called while "
                        "Python error indicator not set.");
    }
    constexpr const char *exc_type_name_unavailable = "<EXCEPTION TYPE NAME UNAVAILABLE>";
    m_lazy_error_string = detail::obj_class_name(m_type.ptr());
    if (m_lazy_error_string.empty()) {
        // A missing display name must not prevent reporting or restoring the primary error.
        m_lazy_error_string = exc_type_name_unavailable;
    }
#if PY_VERSION_HEX >= 0x030C0000
    // The presence of __notes__ is likely due to exception normalization
    // errors, although that is not necessarily true, therefore insert a
    // hint only:
    const int has_notes = PyObject_HasAttrString(m_value.ptr(), "__notes__");
    if (has_notes == 1) {
        m_lazy_error_string += "[WITH __notes__]";
    } else if (has_notes == -1) {
        // Ignore secondary errors when probing for __notes__ to avoid leaking a
        // spurious exception while still reporting the original error.
        PyErr_Clear();
    }
#else
    // PyErr_NormalizeException() may change the exception type if there are cascading
    // failures. This can potentially be extremely confusing.
    const object exc_type_orig = m_type;
    PyErr_NormalizeException(&m_type.ptr(), &m_value.ptr(), &m_trace.ptr());
    if (m_type.ptr() == nullptr) {
        pybind11_fail("Internal error: " + std::string(called)
                      + " failed to normalize the "
                        "active exception.");
    }
    // Detect a type replacement independently of whether its display name is available.
    if (exc_type_orig.ptr() != m_type.ptr()) {
        std::string exc_type_name_norm = detail::obj_class_name(m_type.ptr());
        if (exc_type_name_norm.empty()) {
            exc_type_name_norm = exc_type_name_unavailable;
        }
        std::string msg = std::string(called)
                          + ": MISMATCH of original and normalized "
                            "active exception types: ";
        msg += "ORIGINAL ";
        msg += m_lazy_error_string;
        msg += " REPLACED BY ";
        msg += exc_type_name_norm;
        msg += ": " + format_value_and_trace();
        pybind11_fail(msg);
    }
#endif
}

PYBIND11_INLINE std::string error_fetch_and_normalize::format_value_and_trace() const {
    std::string result;
    std::string message_error_string;
    if (m_value) {
        auto value_str = reinterpret_steal<object>(PyObject_Str(m_value.ptr()));
        constexpr const char *message_unavailable_exc
            = "<MESSAGE UNAVAILABLE DUE TO ANOTHER EXCEPTION>";
        if (!value_str) {
            message_error_string = detail::error_string();
            result = message_unavailable_exc;
        } else {
            // Not using `value_str.cast<std::string>()`, to not potentially throw a secondary
            // error_already_set that will then result in process termination (#4288).
            auto value_bytes = reinterpret_steal<object>(
                PyUnicode_AsEncodedString(value_str.ptr(), "utf-8", "backslashreplace"));
            if (!value_bytes) {
                message_error_string = detail::error_string();
                result = message_unavailable_exc;
            } else {
                char *buffer = nullptr;
                Py_ssize_t length = 0;
                if (PyBytes_AsStringAndSize(value_bytes.ptr(), &buffer, &length) == -1) {
                    message_error_string = detail::error_string();
                    result = message_unavailable_exc;
                } else {
                    result = std::string(buffer, static_cast<std::size_t>(length));
                }
            }
        }
#if PY_VERSION_HEX >= 0x030B0000
        auto notes = reinterpret_steal<object>(PyObject_GetAttrString(m_value.ptr(), "__notes__"));
        if (!notes) {
            // Known flaw: all secondary exceptions raised by this lookup are silently
            // discarded, including KeyboardInterrupt and SystemError.
            PyErr_Clear();
        } else {
            auto len_notes = PyList_Size(notes.ptr());
            if (len_notes < 0) {
                result += "\nFAILURE obtaining len(__notes__): " + detail::error_string();
            } else {
                result += "\n__notes__ (len=" + std::to_string(len_notes) + "):";
                for (ssize_t i = 0; i < len_notes; i++) {
                    PyObject *note = PyList_GetItem(notes.ptr(), i);
                    auto note_bytes = reinterpret_steal<object>(
                        PyUnicode_AsEncodedString(note, "utf-8", "backslashreplace"));
                    if (!note_bytes) {
                        result += "\nFAILURE obtaining __notes__[" + std::to_string(i)
                                  + "]: " + detail::error_string();
                    } else {
                        char *buffer = nullptr;
                        Py_ssize_t length = 0;
                        if (PyBytes_AsStringAndSize(note_bytes.ptr(), &buffer, &length) == -1) {
                            result += "\nFAILURE formatting __notes__[" + std::to_string(i)
                                      + "]: " + detail::error_string();
                        } else {
                            result += '\n';
                            result += std::string(buffer, static_cast<std::size_t>(length));
                        }
                    }
                }
            }
        }
#endif
    } else {
        result = "<MESSAGE UNAVAILABLE>";
    }
    if (result.empty()) {
        result = "<EMPTY MESSAGE>";
    }

    bool have_trace = false;
    if (m_trace) {
#if !defined(PYPY_VERSION) && !defined(GRAALVM_PYTHON)
        // Attribute access instead of struct access: the traceback, frame and code object
        // layouts are not part of the stable ABI. A missing attribute gives a null object.
        // Known flaw: all secondary exceptions raised by the lookup are silently discarded,
        // including KeyboardInterrupt and SystemError (reading tb_frame can invoke audit hooks).
        auto get_attr = [](handle obj, const char *name) {
            PyObject *attr = PyObject_GetAttrString(obj.ptr(), name);
            if (attr == nullptr) {
                PyErr_Clear();
                return object();
            }
            return reinterpret_steal<object>(attr);
        };

        // Get the deepest trace possible.
        object tb = m_trace;
        for (object next = get_attr(tb, "tb_next"); next && !next.is_none();
             next = get_attr(tb, "tb_next")) {
            tb = std::move(next);
        }

        object frame = get_attr(tb, "tb_frame");
        result += "\n\nAt:\n";
        while (frame && !frame.is_none()) {
            auto *frame_ptr = reinterpret_cast<PyFrameObject *>(frame.ptr());
            auto f_code = reinterpret_steal<object>(
                reinterpret_cast<PyObject *>(PyFrame_GetCode(frame_ptr)));
            int lineno = PyFrame_GetLineNumber(frame_ptr);
            result += "  ";
            result += get_attr(f_code, "co_filename").cast<std::string>();
            result += '(';
            result += std::to_string(lineno);
            result += "): ";
            result += get_attr(f_code, "co_name").cast<std::string>();
            result += '\n';
            frame = get_attr(frame, "f_back");
        }

        have_trace = true;
#endif //! defined(PYPY_VERSION)
    }

    if (!message_error_string.empty()) {
        if (!have_trace) {
            result += '\n';
        }
        result += "\nMESSAGE UNAVAILABLE DUE TO EXCEPTION: " + message_error_string;
    }

    return result;
}

PYBIND11_INLINE std::string const &error_fetch_and_normalize::error_string() const {
    if (!m_lazy_error_string_completed) {
        m_lazy_error_string += ": " + format_value_and_trace();
        m_lazy_error_string_completed = true;
    }
    return m_lazy_error_string;
}

PYBIND11_INLINE void error_fetch_and_normalize::restore() {
    if (m_restore_called) {
        pybind11_fail("Internal error: pybind11::detail::error_fetch_and_normalize::restore() "
                      "called a second time. ORIGINAL ERROR: "
                      + error_string());
    }
    PyErr_Restore(m_type.inc_ref().ptr(), m_value.inc_ref().ptr(), m_trace.inc_ref().ptr());
    m_restore_called = true;
}

PYBIND11_INLINE std::string error_string() {
    return error_fetch_and_normalize("pybind11::detail::error_string").error_string();
}

PYBIND11_NAMESPACE_END(detail)

PYBIND11_INLINE void raise_from(PyObject *type, const char *message) {
    // Based on _PyErr_FormatVFromCause:
    // https://github.com/python/cpython/blob/467ab194fc6189d9f7310c89937c51abeac56839/Python/errors.c#L405
    // See https://github.com/pybind/pybind11/pull/2112 for details.
    PyObject *exc = nullptr, *val = nullptr, *val2 = nullptr, *tb = nullptr;

    assert(PyErr_Occurred());
    PyErr_Fetch(&exc, &val, &tb);
    PyErr_NormalizeException(&exc, &val, &tb);
    if (tb != nullptr) {
        PyException_SetTraceback(val, tb);
        Py_DECREF(tb);
    }
    Py_DECREF(exc);
    assert(!PyErr_Occurred());

    PyErr_SetString(type, message);

    PyErr_Fetch(&exc, &val2, &tb);
    PyErr_NormalizeException(&exc, &val2, &tb);
    Py_INCREF(val);
    PyException_SetCause(val2, val);
    PyException_SetContext(val2, val);
    PyErr_Restore(exc, val2, tb);
}

PYBIND11_INLINE void raise_from(error_already_set &err, PyObject *type, const char *message) {
    err.restore();
    raise_from(type, message);
}

PYBIND11_NAMESPACE_BEGIN(detail)

PYBIND11_INLINE void clear_matching_error_or_throw(std::initializer_list<PyObject *> expected,
                                                   std::initializer_list<PyObject *> excluded) {
    if (PyErr_Occurred() == nullptr) {
        return;
    }
    for (PyObject *exc_type : excluded) {
        if (PyErr_ExceptionMatches(exc_type) != 0) {
            throw error_already_set();
        }
    }
    for (PyObject *exc_type : expected) {
        if (PyErr_ExceptionMatches(exc_type) != 0) {
            PyErr_Clear();
            return;
        }
    }
    throw error_already_set();
}

PYBIND11_NAMESPACE_END(detail)

/// @cond DUPLICATE
PYBIND11_INLINE memoryview memoryview::from_buffer(void *ptr,
                                                   ssize_t itemsize,
                                                   const char *format,
                                                   detail::any_container<ssize_t> shape,
                                                   detail::any_container<ssize_t> strides,
                                                   bool readonly) {
    size_t ndim = shape->size();
    if (ndim != strides->size()) {
        pybind11_fail("memoryview: shape length doesn't match strides length");
    }
    ssize_t size = ndim != 0u ? 1 : 0;
    for (size_t i = 0; i < ndim; ++i) {
        size *= (*shape)[i];
    }
    Py_buffer view;
    view.buf = ptr;
    view.obj = nullptr;
    view.len = size * itemsize;
    view.readonly = static_cast<int>(readonly);
    view.itemsize = itemsize;
    view.format = const_cast<char *>(format);
    view.ndim = static_cast<int>(ndim);
#if defined(PYPY_VERSION) && PYPY_VERSION_NUM < 0x08010000
    // PyPy (at least up to 8.1.0) only copies shape and strides that point to its inline arrays.
    if (ndim > PyBUF_MAX_NDIM) {
        pybind11_fail("memoryview: too many dimensions");
    }
    for (size_t i = 0; i < ndim; ++i) {
        view._shape[i] = (*shape)[i];
        view._strides[i] = (*strides)[i];
    }
    view.shape = view._shape;
    view.strides = view._strides;
#else
    view.shape = shape->data();
    view.strides = strides->data();
#endif
    view.suboffsets = nullptr;
    view.internal = nullptr;
    PyObject *obj = PyMemoryView_FromBuffer(&view);
    if (!obj) {
        throw error_already_set();
    }
    return memoryview(object(obj, stolen_t{}));
}
/// @endcond

PYBIND11_NAMESPACE_END(PYBIND11_NAMESPACE)
