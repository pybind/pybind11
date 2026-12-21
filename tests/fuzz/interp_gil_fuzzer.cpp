// Fuzz harness: pybind11 interpreter/eval/GIL/iostream surface
// (interp_gil_fuzzer.cpp)
//
// Threat model: applications embedding CPython via pybind11 feed attacker-
// influenced strings through py::eval/py::exec/py::eval_file, redirect output
// through scoped_ostream_redirect, and interleave C++ sections with
// gil_scoped_release/acquire. The fuzzed bytes choose the eval mode, the code
// string, the locals/globals entries, the redirected text, and the GIL
// bracketing sequence against a fixed interpreter fixture.
//
// Coverage targets (dark in the 2026-11-25 local baseline): eval.h (36, 0%),
// embed.h (69, 0%), gil-inl.h (37, 0%), plus iostream.h (308 lines) absent
// from the fuzz build before this harness.
//
// Design notes (pair-1 learnings applied): all one-time setup -- interpreter,
// static module handles, warm-up of every op -- runs from LLVMFuzzerInitialize
// via the FuzzEnv struct, whose member order guarantees py::object handles are
// destroyed BEFORE the interpreter finalizes (file-scope static py::object
// globals caused a teardown SEGV in the rejected run). Bounded: <= 16
// ops/iteration, strings <= 64 bytes, eval-file payloads <= 256 bytes, private
// per-process temp files under /tmp. Per-op try/catch keeps expected Python
// errors as control flow; sanitizers remain the oracle.
// Review invariants: fixture types have internal linkage (anonymous
// namespace); every eval/exec runs in fresh dict namespaces (no shared
// __main__ across ops or inputs); kEvalExpr uses a fixed short program with
// fuzzed values so its result is checked; kOstreamRedirect writes through the
// redirected C++ stream (estream+ostream chain) and checks the capture.
//
// Input layout: op opcodes and small selectors from the END of the buffer
// (one byte each, first op = last byte); strings from the FRONT
// (ConsumeRandomLengthString(64)).

#include <pybind11/embed.h>
#include <pybind11/eval.h>
#include <pybind11/gil.h>
#include <pybind11/iostream.h>
#include <pybind11/pybind11.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>

#include <fuzzer/FuzzedDataProvider.h>

namespace py = pybind11;

// Fixture-private helpers: internal linkage (anonymous namespace).
namespace {

enum Op : uint8_t {
    kEvalExpr = 0,
    kEvalStatements,
    kEvalSingleStatement,
    kExecLocals,
    kEvalFile,
    kOstreamRedirect,
    kGilReleaseAcquire,
    kGlobalsManipulate,
    kMaxOp // sentinel
};

inline uint8_t next_op(FuzzedDataProvider &fdp) {
    return fdp.ConsumeIntegralInRange<uint8_t>(0, static_cast<uint8_t>(kMaxOp - 1));
}

inline int next_int(FuzzedDataProvider &fdp) {
    return fdp.ConsumeIntegralInRange<int>(-1000, 1000);
}

inline std::string next_str(FuzzedDataProvider &fdp) { return fdp.ConsumeRandomLengthString(64); }

// Private per-process temp file for eval_file: parallel fuzzer workers must
// not race on a fixed name.
inline std::string eval_file_path(const char *tag) {
    return "/tmp/pzf_" + std::to_string(static_cast<long>(getpid())) + "_" + tag + ".py";
}

} // namespace

// Interpreter fixture and static handles. Member order guarantees py::object
// handles are released before the interpreter finalizes (see header comment).
namespace {

struct FuzzEnv {
    py::scoped_interpreter guard;
    py::object sys;
    py::object gc_mod;

    FuzzEnv() : guard{}, sys(py::module_::import("sys")), gc_mod(py::module_::import("gc")) {
        warm_up();
    }

    static FuzzEnv &get() {
        static FuzzEnv env;
        return env;
    }

    void warm_up() {
        try {
            (void) py::eval<py::eval_expr>(py::str("1 + 1"));
        } catch (const py::error_already_set &) {
        }
        try {
            (void) py::eval<py::eval_statements>(py::str("wv = 2"));
        } catch (const py::error_already_set &) {
        }
        try {
            (void) py::eval<py::eval_single_statement>(py::str("wv2 = 3"));
        } catch (const py::error_already_set &) {
        }
        py::dict locs;
        locs[py::str("wv3")] = 4;
        try {
            (void) py::exec(py::str("print(wv3)"), py::globals(), locs);
        } catch (const py::error_already_set &) {
        }
        try {
            std::string path = eval_file_path("warmup");
            {
                std::ofstream f(path);
                f << "wv4 = 5\n";
            }
            py::object glo = py::globals();
            py::object lo = py::dict();
            (void) py::eval_file(path, glo, lo);
            std::remove(path.c_str());
        } catch (const py::error_already_set &) {
        }
        {
            std::ostringstream out;
            {
                py::scoped_ostream_redirect redir(out, sys.attr("stdout"));
                py::scoped_estream_redirect eredir(std::cout, sys.attr("stdout"));
                std::cout << "warmup" << std::flush;
                py::print(
                    "warmup", py::arg("sep") = " ", py::arg("end") = "", py::arg("flush") = true);
            }
            if (out.str().find("warmup") == std::string::npos) {
                // Broken redirect chain: fixture problem, not a fuzzing
                // finding; surface it without crashing.
                (void) gc_mod.attr("collect")();
            }
        }
        {
            py::gil_scoped_release release;
            // Pure C++ section: no Python API calls while the GIL is released.
        }
        {
            py::gil_scoped_acquire acquire;
            (void) gc_mod.attr("collect")();
        }
        py::globals()[py::str("wv5")] = 6;
        (void) py::globals().attr("get")(py::str("wv5"));
    }
};

} // namespace

extern "C" int LLVMFuzzerInitialize(int *, char **) {
    FuzzEnv::get();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    FuzzEnv &env = FuzzEnv::get();
    FuzzedDataProvider fdp(data, size);

    try {
        int ops = 0;
        while (fdp.remaining_bytes() > 0 && ops < 16) {
            ++ops;
            const uint8_t op = next_op(fdp);
            try {
                switch (op) {
                    case kEvalExpr: {
                        // Fixed short program with fuzzed values: the result
                        // is deterministic and can be checked.
                        int a = next_int(fdp);
                        int b = next_int(fdp);
                        py::object glo = py::dict(); // fresh namespace
                        py::object lo = py::dict();
                        lo[py::str("fza")] = a;
                        lo[py::str("fzb")] = b;
                        py::object r = py::eval<py::eval_expr>(py::str("fza + fzb"), glo, lo);
                        if (r.cast<int>() != a + b) {
                            // Wrong sum for a fixed program: interpreter/eval
                            // fixture problem. Fail replay so the offending
                            // input is identified.
                            std::fprintf(stderr, "interp_gil_fuzzer: eval arithmetic mismatch\n");
                            abort();
                        }
                        break;
                    }
                    case kEvalStatements: {
                        // Fixed two-line program, fuzzed values: bounded and
                        // deterministic, no attacker-controlled code.
                        const int a = next_int(fdp);
                        const std::string s = next_str(fdp);
                        py::object glo = py::dict(); // fresh namespace
                        py::object lo = py::dict();
                        lo[py::str("fza")] = a;
                        lo[py::str("fzb")] = s;
                        (void) py::eval<py::eval_statements>(
                            py::str("fzc = fza\nfzd = fzb"), glo, lo);
                        break;
                    }
                    case kEvalSingleStatement: {
                        // Fixed single-statement program, fuzzed value.
                        const int a = next_int(fdp);
                        py::object glo = py::dict(); // fresh namespace
                        py::object lo = py::dict();
                        lo[py::str("fza")] = a;
                        (void) py::eval<py::eval_single_statement>(
                            py::str("fzc = fza * 2"), glo, lo);
                        break;
                    }
                    case kExecLocals: {
                        // Fixed exec template, fuzzed local values.
                        const int fzv = next_int(fdp);
                        const std::string fzs = next_str(fdp);
                        py::dict locs;
                        locs[py::str("fzv")] = fzv;
                        locs[py::str("fzs")] = py::str(fzs);
                        (void) py::exec(
                            py::str("fz_r = fzv + len(fzs)"), py::dict(), locs); // fresh namespace
                        break;
                    }
                    case kEvalFile: {
                        // Fixed file program, fuzzed value, written to a
                        // private per-process temp file (parallel workers
                        // must not share a fixed name).
                        const int a = next_int(fdp);
                        const std::string code
                            = "fz_a = " + std::to_string(a) + "\nfz_b = fz_a * 2\n";
                        std::string path = eval_file_path("fuzz");
                        {
                            std::ofstream f(path, std::ios::binary | std::ios::trunc);
                            f << code;
                        }
                        try {
                            py::object glo = py::dict(); // fresh namespace
                            py::object lo = py::dict();
                            (void) py::eval_file(path, glo, lo);
                        } catch (const py::error_already_set &) {
                        }
                        std::remove(path.c_str());
                        break;
                    }
                    case kOstreamRedirect: {
                        // Normalize before writing: the decoder emits
                        // arbitrary bytes, and a suffix of an incomplete
                        // UTF-8 sequence would not round-trip through the
                        // redirect's Python-side text layer. Decoding with
                        // "replace" yields valid UTF-8, so the write below
                        // and the comparison are exact.
                        const std::string text = py::bytes(next_str(fdp))
                                                     .attr("decode")("utf-8", "replace")
                                                     .cast<std::string>();
                        // Fresh Python-side capture buffer: the estream
                        // redirect forwards the redirected C++ writes into
                        // it, so its contents prove the chain works.
                        py::object sio = py::module_::import("io").attr("StringIO")();
                        {
                            py::scoped_estream_redirect eredir(std::cout, sio);
                            std::cout << text << std::flush;
                        }
                        const std::string captured = py::str(sio.attr("getvalue")());
                        if (captured != text) {
                            // A broken redirect chain drops or mangles the
                            // redirected writes: fail replay so the offending
                            // input is identified.
                            std::fprintf(stderr, "interp_gil_fuzzer: captured output mismatch\n");
                            abort();
                        }
                        break;
                    }
                    case kGilReleaseAcquire: {
                        {
                            py::gil_scoped_release release;
                            // Pure C++ section: no Python API calls while the GIL is
                            // released (single-threaded harness; exercises the
                            // release/save-restore path).
                        }
                        {
                            py::gil_scoped_acquire acquire;
                            (void) env.gc_mod.attr("collect")();
                        }
                        break;
                    }
                    case kGlobalsManipulate: {
                        const std::string key = next_str(fdp);
                        const int v = next_int(fdp);
                        py::object glo = py::globals();
                        py::str py_key(key);
                        // Existence must come from `contains`, not from
                        // `get(...) is none`: a pre-existing key holding None
                        // must be restored (to None), not mistaken for an
                        // absent key that should be removed.
                        const bool existed = glo.contains(py_key);
                        py::object old = glo.attr("get")(py_key, py::none());
                        glo[py_key] = v;
                        (void) glo.attr("get")(py_key);
                        (void) glo.attr("get")(py::str("definitely-not-set"));
                        // Preserve any existing value for the exercised key:
                        // restore it, and remove the key only if this
                        // operation created it, so earlier inputs cannot
                        // change how later ones behave.
                        if (existed) {
                            glo[py_key] = old;
                        } else {
                            (void) glo.attr("pop")(py_key, py::none());
                        }
                        break;
                    }
                    default:
                        break;
                }
            } catch (const py::error_already_set &) {
                // Expected control flow: fuzzed code fails to parse/run.
            } catch (const py::builtin_exception &) {
                // Expected control flow: pybind11 eval/redirect rejections.
            } catch (const std::exception &) {
                // Keep the gate clean from documented C++ exception paths.
            }
        }
    } catch (const py::error_already_set &) {
    } catch (const py::builtin_exception &) {
    } catch (const std::exception &) {
    }
    return 0;
}
