/*
    tests/test_stl.cpp -- STL type casters

    Copyright (c) 2017 Wenzel Jakob <wenzel.jakob@epfl.ch>

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE file.
*/

#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include "constructor_stats.h"
#include "pybind11_tests.h"

#if defined(PYBIND11_HAS_FILESYSTEM) || defined(PYBIND11_HAS_EXPERIMENTAL_FILESYSTEM)
#    include <pybind11/stl/filesystem.h>
#endif

#include <pybind11/typing.h>

#include <array>
#include <complex>
#include <initializer_list>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

#if defined(PYBIND11_TEST_BOOST)
#    include <boost/optional.hpp>

namespace PYBIND11_NAMESPACE {
namespace detail {
template <typename T>
struct type_caster<boost::optional<T>> : optional_caster<boost::optional<T>> {};

template <>
struct type_caster<boost::none_t> : void_caster<boost::none_t> {};
} // namespace detail
} // namespace PYBIND11_NAMESPACE
#endif

// Test with `std::variant` in C++17 mode, or with `boost::variant` in C++11/14
#if defined(PYBIND11_HAS_VARIANT)
using std::variant;
#    define PYBIND11_TEST_VARIANT 1

namespace assign_only {
// Variant-like type that accepts an alternative by assignment only (no converting constructor).
template <typename... Ts>
struct variant {
    variant() = default;
    template <typename T, std::enable_if_t<(std::is_same_v<std::decay_t<T>, Ts> || ...), int> = 0>
    variant &operator=(T &&v) {
        impl = std::forward<T>(v);
        return *this;
    }
    std::variant<Ts...> impl;
};

template <typename Visitor, typename... Ts>
decltype(auto) visit(Visitor &&vis, const variant<Ts...> &v) {
    return std::visit(std::forward<Visitor>(vis), v.impl);
}

// A custom variant can grant its caster access to a private default constructor.
template <typename... Ts>
struct direct_variant : variant<Ts...> {
    using variant<Ts...>::operator=;

private:
    direct_variant() = default;
    friend struct py::detail::variant_caster<direct_variant<Ts...>>;
};
} // namespace assign_only

namespace variant_name_adl {
struct Alternative {};

constexpr auto union_concat(const py::detail::descr<1, Alternative> &) {
    return py::detail::const_name("unexpected");
}

static_assert(py::detail::make_caster<std::variant<Alternative>>::name.text[0]
                  == py::detail::make_caster<Alternative>::name.text[0],
              "Variant names must use pybind11's union_concat");
} // namespace variant_name_adl

#    if defined(PYBIND11_HAS_OPTIONAL)
namespace variant_alias {
// Counts copies from an object that is already destroyed.
struct Tracked {
    explicit Tracked(int v) : val(v) { live().insert(this); }
    Tracked(const Tracked &o) : val(live().count(&o) != 0 ? o.val : -1) {
        if (val == -1) {
            ++dead_copies();
        }
        live().insert(this);
    }
    // The caster must not move the alternative or the variant.
    Tracked(Tracked &&) = delete;
    Tracked &operator=(const Tracked &) = default;
    ~Tracked() { live().erase(this); }

    static std::set<const Tracked *> &live() {
        static std::set<const Tracked *> instances;
        return instances;
    }
    static int &dead_copies() {
        static int count = 0;
        return count;
    }

    int val;
};

struct Owner {};

// Not copyable and not movable.
using V = std::variant<Tracked, std::unique_ptr<Owner>>;

struct Source {
    virtual ~Source() = default;
    virtual const V &get() = 0;
};

struct PySource : Source {
    // A reference return type keeps one static caster for all calls.
    const V &get() override { PYBIND11_OVERRIDE_PURE(const V &, Source, get, ); }
};
} // namespace variant_alias
#    endif

namespace PYBIND11_NAMESPACE {
namespace detail {
template <typename... Ts>
struct type_caster<assign_only::variant<Ts...>> : variant_caster<assign_only::variant<Ts...>> {};

template <typename... Ts>
struct type_caster<assign_only::direct_variant<Ts...>>
    : variant_caster<assign_only::direct_variant<Ts...>> {
    using Base = variant_caster<assign_only::direct_variant<Ts...>>;

    bool load(handle src, bool convert) {
        if (!isinstance<int_>(src)) {
            return Base::load(src, convert);
        }
        this->value = src.cast<int>();
        return true;
    }
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE
#elif defined(PYBIND11_TEST_BOOST)
#    include <boost/variant.hpp>
#    define PYBIND11_TEST_VARIANT 1
using boost::variant;

namespace PYBIND11_NAMESPACE {
namespace detail {
template <typename... Ts>
struct type_caster<boost::variant<Ts...>> : variant_caster<boost::variant<Ts...>> {};

template <>
struct visit_helper<boost::variant> {
    template <typename... Args>
    static auto call(Args &&...args) -> decltype(boost::apply_visitor(args...)) {
        return boost::apply_visitor(args...);
    }
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE
#endif

PYBIND11_MAKE_OPAQUE(std::vector<std::string, std::allocator<std::string>>)

// test_array_nested: an array with `const` elements cannot be assigned. As an element of another
// array it has to be constructed.
using OpaqueConstIntArray = std::array<const int, 2>;
PYBIND11_MAKE_OPAQUE(OpaqueConstIntArray)

// An element type with a caster that only supports the C++ to Python direction.
struct CastOnlyElement {
    int val;
};

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<CastOnlyElement> {
    static constexpr auto name = const_name("int");

    static handle cast(const CastOnlyElement &src, return_value_policy, handle) {
        return int_(src.val).release();
    }
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

// test_array_custom_type: `array_caster` can only construct this from a braced list. The `const`
// member rules out a default constructor, and there is no `operator[]`.
struct FixedArray3 {
    const double *begin() const { return arr; }
    const double *end() const { return arr + 3; }
    size_t size() const { return 3; }
    const double arr[3];
};

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<FixedArray3> : array_caster<FixedArray3, double, false, 3> {};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

struct ResizableArray {
    ResizableArray(std::initializer_list<int> items) : values(items) {}

    void resize(size_t size) { values.resize(size); }
    int &operator[](size_t index) { return values[index]; }

    std::vector<int> values;
};

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<ResizableArray> : array_caster<ResizableArray, int, true> {};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

/// Issue #528: templated constructor
struct TplCtorClass {
    template <typename T>
    explicit TplCtorClass(const T &) {}
    bool operator==(const TplCtorClass &) const { return true; }
};

namespace std {
template <>
struct hash<TplCtorClass> {
    size_t operator()(const TplCtorClass &) const { return 0; }
};
} // namespace std

template <template <typename> class OptionalImpl, typename T>
struct OptionalHolder {
    // NOLINTNEXTLINE(modernize-use-equals-default): breaks GCC 4.8
    OptionalHolder() {};
    bool member_initialized() const { return member && member->initialized; }
    OptionalImpl<T> member = T{};
};

enum class EnumType {
    kSet = 42,
    kUnset = 85,
};

// This is used to test that return-by-ref and return-by-copy policies are
// handled properly for optional types. This is a regression test for a dangling
// reference issue. The issue seemed to require the enum value type to
// reproduce - it didn't seem to happen if the value type is just an integer.
template <template <typename> class OptionalImpl>
class OptionalProperties {
public:
    using OptionalEnumValue = OptionalImpl<EnumType>;

    OptionalProperties() : value(EnumType::kSet) {}
    OptionalProperties(const OptionalProperties &) = default;
    ~OptionalProperties() {
        // Reset value to detect use-after-destruction.
        // This is set to a specific value rather than nullopt to ensure that
        // the memory that contains the value gets re-written.
        value = EnumType::kUnset;
    }

    OptionalEnumValue &access_by_ref() { return value; }
    OptionalEnumValue access_by_copy() { return value; }

private:
    OptionalEnumValue value;
};

// This type mimics aspects of boost::optional from old versions of Boost,
// which exposed a dangling reference bug in Pybind11. Recent versions of
// boost::optional, as well as libstdc++'s std::optional, don't seem to be
// affected by the same issue. This is meant to be a minimal implementation
// required to reproduce the issue, not fully standard-compliant.
// See issue #3330 for more details.
template <typename T>
class ReferenceSensitiveOptional {
public:
    using value_type = T;

    ReferenceSensitiveOptional() = default;
    // NOLINTNEXTLINE(google-explicit-constructor)
    ReferenceSensitiveOptional(const T &value) : storage{value} {}
    // NOLINTNEXTLINE(google-explicit-constructor)
    ReferenceSensitiveOptional(T &&value) : storage{std::move(value)} {}
    ReferenceSensitiveOptional &operator=(const T &value) {
        storage = {value};
        return *this;
    }
    ReferenceSensitiveOptional &operator=(T &&value) {
        storage = {std::move(value)};
        return *this;
    }

    template <typename... Args>
    T &emplace(Args &&...args) {
        storage.clear();
        storage.emplace_back(std::forward<Args>(args)...);
        return storage.back();
    }

    const T &value() const noexcept {
        assert(!storage.empty());
        return storage[0];
    }

    const T &operator*() const noexcept { return value(); }

    const T *operator->() const noexcept { return &value(); }

    explicit operator bool() const noexcept { return !storage.empty(); }

private:
    std::vector<T> storage;
};

namespace PYBIND11_NAMESPACE {
namespace detail {
template <typename T>
struct type_caster<ReferenceSensitiveOptional<T>>
    : optional_caster<ReferenceSensitiveOptional<T>> {};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

// test_array_element_types (at namespace scope because local classes cannot have member templates)
// Trivially copyable, but a constructor template takes over the construction from a non-const
// lvalue, which is what the caster for a registered type yields. It adds 100, idempotently.
struct CtorTemplateLvalue {
    CtorTemplateLvalue() = default;
    explicit CtorTemplateLvalue(int val) : val{val} {}
    template <typename U>
    // NOLINTNEXTLINE(bugprone-forwarding-reference-overload, google-explicit-constructor)
    CtorTemplateLvalue(U &&other) : val{other.val % 100 + 100} {}
    int val;
};

template <typename T>
std::vector<int> array_element_vals(const std::array<T, 2> &a) {
    return {a[0].val, a[1].val};
}

int pass_std_vector_int(const std::vector<int> &v) {
    int zum = 100;
    for (const int i : v) {
        zum += 2 * i;
    }
    return zum;
}

// test_element_casters_kept_alive
struct IntSpan {
    const int *data;
    size_t size;
};

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<IntSpan> {
    PYBIND11_TYPE_CASTER(IntSpan, make_caster<std::vector<int>>::name);
    // The span refers to `storage`.
    static constexpr bool refers_to_caster = true;

    bool load(handle src, bool convert) {
        if (!storage.load(src, convert)) {
            return false;
        }
        auto &vec = cast_op<std::vector<int> &>(storage);
        value = IntSpan{vec.data(), vec.size()};
        return true;
    }

private:
    make_caster<std::vector<int>> storage;
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

// The type caster holds a counted token from `load()` until it is destroyed.
struct TokenView {};

std::shared_ptr<int> &token_source() {
    static auto *source = new std::shared_ptr<int>(std::make_shared<int>(0));
    return *source;
}

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<TokenView> {
    PYBIND11_TYPE_CASTER(TokenView, const_name("str"));
    static constexpr bool refers_to_caster = true;

    bool load(handle src, bool) {
        token = token_source();
        return isinstance<str>(src);
    }

private:
    std::shared_ptr<int> token;
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

// test_map_caster_item_life_support
struct MapValueWithCasterCallback {
    int value = 0;
};

static thread_local const py::function *map_value_caster_callback = nullptr;

namespace PYBIND11_NAMESPACE {
namespace detail {
template <>
struct type_caster<MapValueWithCasterCallback> {
    PYBIND11_TYPE_CASTER(MapValueWithCasterCallback, const_name("int"));

    type_caster() {
        if (map_value_caster_callback != nullptr) {
            (*map_value_caster_callback)();
        }
    }

    bool load(handle src, bool convert) {
        make_caster<int> caster;
        if (!caster.load(src, convert)) {
            return false;
        }
        value.value = cast_op<int>(caster);
        return true;
    }
};
} // namespace detail
} // namespace PYBIND11_NAMESPACE

template <typename Container>
py::list copy_strings(const Container &c) {
    py::list out;
    for (const auto *s : c) {
        out.append(s);
    }
    return out;
}

#ifdef PYBIND11_HAS_FILESYSTEM
template <typename Char>
struct ThrowingPath {
    using value_type = Char;

    void operator=(const Char *) { throw std::runtime_error("path assignment failed"); }
};
#endif

struct VecSmartPtrElem {
    explicit VecSmartPtrElem(int v) : value(v) {}
    int value;
};

TEST_SUBMODULE(stl, m) {
    // test_vector
    m.def("cast_vector", []() { return std::vector<int>{1}; });
    m.def("load_vector", [](const std::vector<int> &v) { return v.at(0) == 1 && v.at(1) == 2; });
    // `std::vector<bool>` is special because it returns proxy objects instead of references
    m.def("cast_bool_vector", []() { return std::vector<bool>{true, false}; });
    m.def("load_bool_vector",
          [](const std::vector<bool> &v) { return v.at(0) == true && v.at(1) == false; });
    // Unnumbered regression (caused by #936): pointers to stl containers aren't castable
    m.def(
        "cast_ptr_vector",
        []() {
            // Using no-destructor idiom to side-step warnings from overzealous compilers.
            static auto *v = new std::vector<RValueCaster>{2};
            return v;
        },
        py::return_value_policy::reference);

    // test_deque
    m.def("cast_deque", []() { return std::deque<int>{1}; });
    m.def("load_deque", [](const std::deque<int> &v) { return v.at(0) == 1 && v.at(1) == 2; });

    // test_array
    m.def("cast_array", []() { return std::array<int, 2>{{1, 2}}; });
    m.def("load_array", [](const std::array<int, 2> &a) { return a[0] == 1 && a[1] == 2; });

    struct NoDefaultCtor {
        explicit constexpr NoDefaultCtor(int val) : val{val} {}
        int val;
    };

    struct NoDefaultCtorArray {
        explicit constexpr NoDefaultCtorArray(int i)
            : arr{{NoDefaultCtor(10 + i), NoDefaultCtor(20 + i)}} {}
        std::array<NoDefaultCtor, 2> arr;
    };

    // test_array_no_default_ctor
    py::class_<NoDefaultCtor>(m, "NoDefaultCtor")
        .def(py::init<int>())
        .def_readonly("val", &NoDefaultCtor::val);
    py::class_<NoDefaultCtorArray>(m, "NoDefaultCtorArray")
        .def(py::init<int>())
        .def_readwrite("arr", &NoDefaultCtorArray::arr);

    // test_array_element_types
    // `array_caster` constructs the elements of a `std::array`, except for the element types
    // for which assigning them instead cannot make a difference: `is_plain_array_element`.
    // The class types below must all be constructed. They are trivially copyable, though, apart
    // from `AssignIsNoOp`.
    enum class ArrayElementEnum {};
    static_assert(py::detail::is_plain_array_element<int>::value, "");
    static_assert(py::detail::is_plain_array_element<ArrayElementEnum>::value, "");
    static_assert(py::detail::is_plain_array_element<NoDefaultCtor *>::value, "");
    static_assert(py::detail::is_plain_array_element<std::complex<double>>::value, "");
    static_assert(py::detail::is_plain_array_element<
                      std::array<std::array<std::complex<float>, 2>, 3>>::value,
                  "");
    static_assert(!py::detail::is_plain_array_element<std::string>::value, "");
    static_assert(!py::detail::is_plain_array_element<NoDefaultCtor>::value, "");
    static_assert(!py::detail::is_plain_array_element<std::array<std::string, 2>>::value, "");
    // Move assignable, but the elements of an array cannot be assigned: the caster for a type
    // registered with `py::class_` yields an lvalue reference.
    struct NotCopyAssignable {
        NotCopyAssignable() = default;
        explicit NotCopyAssignable(int val) : val{val} {}
        NotCopyAssignable(const NotCopyAssignable &) = default;
        NotCopyAssignable &operator=(const NotCopyAssignable &) = delete;
        NotCopyAssignable &operator=(NotCopyAssignable &&) = default;
        int val;
    };
    // Assigning is not equivalent to copy constructing, in the manner of `boost::multi_array`,
    // which does not resize on assignment.
    struct AssignIsNoOp {
        AssignIsNoOp() = default;
        explicit AssignIsNoOp(int val) : val{val} {}
        AssignIsNoOp(const AssignIsNoOp &) = default;
        AssignIsNoOp &operator=(const AssignIsNoOp &) { return *this; }
        int val;
    };
    // Trivially copyable, but the default constructor must not be called.
    struct ThrowingDefaultCtor {
        ThrowingDefaultCtor() { throw std::runtime_error("ThrowingDefaultCtor"); }
        explicit ThrowingDefaultCtor(int val) : val{val} {}
        int val = 0;
    };
    py::enum_<ArrayElementEnum>(m, "ArrayElementEnum");
    py::class_<NotCopyAssignable>(m, "NotCopyAssignable").def(py::init<int>());
    py::class_<AssignIsNoOp>(m, "AssignIsNoOp").def(py::init<int>());
    py::class_<ThrowingDefaultCtor>(m, "ThrowingDefaultCtor").def(py::init<int>());
    py::class_<CtorTemplateLvalue>(m, "CtorTemplateLvalue").def(py::init<int>());
    m.def("load_array_enum", [](const std::array<ArrayElementEnum, 2> &a) {
        return std::vector<int>{static_cast<int>(a[0]), static_cast<int>(a[1])};
    });
    m.def("load_array_not_copy_assignable", &array_element_vals<NotCopyAssignable>);
    m.def("load_array_assign_is_no_op", &array_element_vals<AssignIsNoOp>);
    m.def("load_array_throwing_default_ctor", &array_element_vals<ThrowingDefaultCtor>);
    m.def("load_array_no_default_ctor", &array_element_vals<NoDefaultCtor>);
    m.def("load_array_ctor_template_lvalue", &array_element_vals<CtorTemplateLvalue>);

    m.def("cast_array_cast_only_element", []() {
        return std::array<CastOnlyElement, 2>{{CastOnlyElement{1}, CastOnlyElement{2}}};
    });

    // test_array_nested
    py::class_<OpaqueConstIntArray>(m, "OpaqueConstIntArray");
    m.def("make_opaque_const_int_array", []() { return OpaqueConstIntArray{{3, 4}}; });
    m.def("load_array_opaque_const_int_array",
          [](const std::array<OpaqueConstIntArray, 1> &a) { return a[0][0] + a[0][1]; });
    m.def("nested_numeric_array_cast_sequence",
          [](std::array<std::array<std::complex<double>, 2>, 2> x) { return x; });
    m.def("nested_array_cast_sequence",
          [](std::array<std::array<std::string, 2>, 2> x) { return x; });

    // test_array_large
    // #5765: this was very slow to compile when `array_caster` needed an `index_sequence` of
    // `Size` elements for all element types.
    m.def("sum_large_array", [](const std::array<int, 102400> &a) {
        return std::accumulate(a.begin(), a.end(), 0LL);
    });

    // test_array_custom_type
    m.def("fixed_array3_cast_sequence", [](FixedArray3 x) { return x; });

    // test_array_custom_resizable_type
    m.def("load_resizable_array", [](const ResizableArray &a) { return a.values; });

    // test_valarray
    m.def("cast_valarray", []() { return std::valarray<int>{1, 4, 9}; });
    m.def("load_valarray", [](const std::valarray<int> &v) {
        return v.size() == 3 && v[0] == 1 && v[1] == 4 && v[2] == 9;
    });
    m.def("valarray_cast_sequence", [](std::valarray<int> x) { return x; });

    // test_map
    m.def("cast_map", []() { return std::map<std::string, std::string>{{"key", "value"}}; });
    m.def("load_map", [](const std::map<std::string, std::string> &map) {
        return map.at("key") == "value" && map.at("key2") == "value2";
    });

    // test_set
    m.def("cast_set", []() { return std::set<std::string>{"key1", "key2"}; });
    m.def("load_set", [](const std::set<std::string> &set) {
        return (set.count("key1") != 0u) && (set.count("key2") != 0u) && (set.count("key3") != 0u);
    });

    // test_recursive_casting
    m.def("cast_rv_vector", []() { return std::vector<RValueCaster>{2}; });
    m.def("cast_rv_array", []() { return std::array<RValueCaster, 3>(); });
    // NB: map and set keys are `const`, so while we technically do move them (as `const Type &&`),
    // casters don't typically do anything with that, which means they fall to the `const Type &`
    // caster.
    m.def("cast_rv_map",
          []() { return std::unordered_map<std::string, RValueCaster>{{"a", RValueCaster{}}}; });
    m.def("cast_rv_nested", []() {
        std::vector<std::array<std::list<std::unordered_map<std::string, RValueCaster>>, 2>> v;
        v.emplace_back();           // add an array
        v.back()[0].emplace_back(); // add a map to the array
        v.back()[0].back().emplace("b", RValueCaster{});
        v.back()[0].back().emplace("c", RValueCaster{});
        v.back()[1].emplace_back(); // add a map to the array
        v.back()[1].back().emplace("a", RValueCaster{});
        return v;
    });
    static std::array<RValueCaster, 2> lva;
    static std::unordered_map<std::string, RValueCaster> lvm{{"a", RValueCaster{}},
                                                             {"b", RValueCaster{}}};
    static std::unordered_map<std::string, std::vector<std::list<std::array<RValueCaster, 2>>>>
        lvn;
    lvn["a"].emplace_back();        // add a list
    lvn["a"].back().emplace_back(); // add an array
    lvn["a"].emplace_back();        // another list
    lvn["a"].back().emplace_back(); // add an array
    lvn["b"].emplace_back();        // add a list
    lvn["b"].back().emplace_back(); // add an array
    lvn["b"].back().emplace_back(); // add another array
    static std::vector<RValueCaster> lvv{2};
    m.def("cast_lv_vector", []() -> const decltype(lvv) & { return lvv; });
    m.def("cast_lv_array", []() -> const decltype(lva) & { return lva; });
    m.def("cast_lv_map", []() -> const decltype(lvm) & { return lvm; });
    m.def("cast_lv_nested", []() -> const decltype(lvn) & { return lvn; });
    // #853:
    m.def("cast_unique_ptr_vector", []() {
        std::vector<std::unique_ptr<UserType>> v;
        v.emplace_back(new UserType{7});
        v.emplace_back(new UserType{42});
        return v;
    });

    py::classh<VecSmartPtrElem>(m, "VecSmartPtrElem")
        .def(py::init<int>())
        .def_readonly("value", &VecSmartPtrElem::value);
    m.def("roundtrip_elem_vector", [](std::vector<VecSmartPtrElem> v) { return v; });
    m.def("roundtrip_shared_ptr_vector",
          [](std::vector<std::shared_ptr<VecSmartPtrElem>> v) { return v; });
    m.def("roundtrip_unique_ptr_vector",
          [](std::vector<std::unique_ptr<VecSmartPtrElem>> v) { return v; });

    pybind11::enum_<EnumType>(m, "EnumType")
        .value("kSet", EnumType::kSet)
        .value("kUnset", EnumType::kUnset);

    // test_move_out_container
    struct MoveOutContainer {
        struct Value {
            int value;
        };
        std::list<Value> move_list() const { return {{0}, {1}, {2}}; }
    };
    py::class_<MoveOutContainer::Value>(m, "MoveOutContainerValue")
        .def_readonly("value", &MoveOutContainer::Value::value);
    py::class_<MoveOutContainer>(m, "MoveOutContainer")
        .def(py::init<>())
        .def_property_readonly("move_list", &MoveOutContainer::move_list);

    // Class that can be move- and copy-constructed, but not assigned
    struct NoAssign {
        int value;

        explicit NoAssign(int value = 0) : value(value) {}
        NoAssign(const NoAssign &) = default;
        NoAssign(NoAssign &&) = default;

        NoAssign &operator=(const NoAssign &) = delete;
        NoAssign &operator=(NoAssign &&) = delete;
    };
    py::class_<NoAssign>(m, "NoAssign", "Class with no C++ assignment operators")
        .def(py::init<>())
        .def(py::init<int>());

    struct MoveOutDetector {
        MoveOutDetector() = default;
        MoveOutDetector(const MoveOutDetector &) = default;
        MoveOutDetector(MoveOutDetector &&other) noexcept : initialized(other.initialized) {
            // steal underlying resource
            other.initialized = false;
        }
        bool initialized = true;
    };
    py::class_<MoveOutDetector>(m, "MoveOutDetector", "Class with move tracking")
        .def(py::init<>())
        .def_readonly("initialized", &MoveOutDetector::initialized);

#ifdef PYBIND11_HAS_OPTIONAL
    // test_optional
    m.attr("has_optional") = true;

    using opt_int = std::optional<int>;
    using opt_no_assign = std::optional<NoAssign>;
    m.def("double_or_zero", [](const opt_int &x) -> int { return x.value_or(0) * 2; });
    m.def("half_or_none", [](int x) -> opt_int { return x != 0 ? opt_int(x / 2) : opt_int(); });
    m.def(
        "test_nullopt",
        [](opt_int x) { return x.value_or(42); },
        py::arg_v("x", std::nullopt, "None"));
    m.def(
        "test_no_assign",
        [](const opt_no_assign &x) { return x ? x->value : 42; },
        py::arg_v("x", std::nullopt, "None"));

    m.def("nodefer_none_optional", [](std::optional<int>) { return true; });
    m.def("nodefer_none_optional", [](const py::none &) { return false; });

    using opt_holder = OptionalHolder<std::optional, MoveOutDetector>;
    py::class_<opt_holder>(m, "OptionalHolder", "Class with optional member")
        .def(py::init<>())
        .def_readonly("member", &opt_holder::member)
        .def("member_initialized", &opt_holder::member_initialized);

    using opt_props = OptionalProperties<std::optional>;
    pybind11::class_<opt_props>(m, "OptionalProperties")
        .def(pybind11::init<>())
        .def_property_readonly("access_by_ref", &opt_props::access_by_ref)
        .def_property_readonly("access_by_copy", &opt_props::access_by_copy);
#endif

#if defined(PYBIND11_TEST_BOOST)
    // test_boost_optional
    m.attr("has_boost_optional") = true;

    using boost_opt_int = boost::optional<int>;
    using boost_opt_no_assign = boost::optional<NoAssign>;
    m.def("double_or_zero_boost", [](const boost_opt_int &x) -> int { return x.value_or(0) * 2; });
    m.def("half_or_none_boost",
          [](int x) -> boost_opt_int { return x != 0 ? boost_opt_int(x / 2) : boost_opt_int(); });
    m.def(
        "test_nullopt_boost",
        [](boost_opt_int x) { return x.value_or(42); },
        py::arg_v("x", boost::none, "None"));
    m.def(
        "test_no_assign_boost",
        [](const boost_opt_no_assign &x) { return x ? x->value : 42; },
        py::arg_v("x", boost::none, "None"));

    using opt_boost_holder = OptionalHolder<boost::optional, MoveOutDetector>;
    py::class_<opt_boost_holder>(m, "OptionalBoostHolder", "Class with optional member")
        .def(py::init<>())
        .def_readonly("member", &opt_boost_holder::member)
        .def("member_initialized", &opt_boost_holder::member_initialized);

    using opt_boost_props = OptionalProperties<boost::optional>;
    pybind11::class_<opt_boost_props>(m, "OptionalBoostProperties")
        .def(pybind11::init<>())
        .def_property_readonly("access_by_ref", &opt_boost_props::access_by_ref)
        .def_property_readonly("access_by_copy", &opt_boost_props::access_by_copy);
#endif

    // test_refsensitive_optional
    using refsensitive_opt_int = ReferenceSensitiveOptional<int>;
    using refsensitive_opt_no_assign = ReferenceSensitiveOptional<NoAssign>;
    m.def("double_or_zero_refsensitive",
          [](const refsensitive_opt_int &x) -> int { return (x ? x.value() : 0) * 2; });
    m.def("half_or_none_refsensitive", [](int x) -> refsensitive_opt_int {
        return x != 0 ? refsensitive_opt_int(x / 2) : refsensitive_opt_int();
    });
    m.def(
        "test_nullopt_refsensitive",
        // NOLINTNEXTLINE(performance-unnecessary-value-param)
        [](refsensitive_opt_int x) { return x ? x.value() : 42; },
        py::arg_v("x", refsensitive_opt_int(), "None"));
    m.def(
        "test_no_assign_refsensitive",
        [](const refsensitive_opt_no_assign &x) { return x ? x->value : 42; },
        py::arg_v("x", refsensitive_opt_no_assign(), "None"));

    using opt_refsensitive_holder = OptionalHolder<ReferenceSensitiveOptional, MoveOutDetector>;
    py::class_<opt_refsensitive_holder>(
        m, "OptionalRefSensitiveHolder", "Class with optional member")
        .def(py::init<>())
        .def_readonly("member", &opt_refsensitive_holder::member)
        .def("member_initialized", &opt_refsensitive_holder::member_initialized);

    using opt_refsensitive_props = OptionalProperties<ReferenceSensitiveOptional>;
    pybind11::class_<opt_refsensitive_props>(m, "OptionalRefSensitiveProperties")
        .def(pybind11::init<>())
        .def_property_readonly("access_by_ref", &opt_refsensitive_props::access_by_ref)
        .def_property_readonly("access_by_copy", &opt_refsensitive_props::access_by_copy);

#ifdef PYBIND11_HAS_FILESYSTEM
    // test_fs_path
    m.attr("has_filesystem") = true;
    m.def("throw_in_path_assignment", [](py::handle path, bool wide) {
        return wide ? py::detail::path_caster<ThrowingPath<wchar_t>>{}.load(path, true)
                    : py::detail::path_caster<ThrowingPath<char>>{}.load(path, true);
    });
    m.def("parent_path", [](const std::filesystem::path &path) { return path.parent_path(); });
    m.def("parent_paths", [](const std::vector<std::filesystem::path> &paths) {
        std::vector<std::filesystem::path> result;
        result.reserve(paths.size());
        for (const auto &path : paths) {
            result.push_back(path.parent_path());
        }
        return result;
    });
    m.def("parent_paths_list", [](const py::typing::List<std::filesystem::path> &paths) {
        py::typing::List<std::filesystem::path> result;
        for (auto path : paths) {
            result.append(path.cast<std::filesystem::path>().parent_path());
        }
        return result;
    });
    m.def("parent_paths_nested_list",
          [](const py::typing::List<py::typing::List<std::filesystem::path>> &paths_lists) {
              py::typing::List<py::typing::List<std::filesystem::path>> result_lists;
              for (auto paths : paths_lists) {
                  py::typing::List<std::filesystem::path> result;
                  for (auto path : paths) {
                      result.append(path.cast<std::filesystem::path>().parent_path());
                  }
                  result_lists.append(result);
              }
              return result_lists;
          });
    m.def("parent_paths_tuple",
          [](const py::typing::Tuple<std::filesystem::path, std::filesystem::path> &paths) {
              py::typing::Tuple<std::filesystem::path, std::filesystem::path> result
                  = py::make_tuple(paths[0].cast<std::filesystem::path>().parent_path(),
                                   paths[1].cast<std::filesystem::path>().parent_path());
              return result;
          });
    m.def("parent_paths_tuple_ellipsis",
          [](const py::typing::Tuple<std::filesystem::path, py::ellipsis> &paths) {
              py::typing::Tuple<std::filesystem::path, py::ellipsis> result(paths.size());
              for (size_t i = 0; i < paths.size(); ++i) {
                  result[i] = paths[i].cast<std::filesystem::path>().parent_path();
              }
              return result;
          });
    m.def("parent_paths_dict",
          [](const py::typing::Dict<std::string, std::filesystem::path> &paths) {
              py::typing::Dict<std::string, std::filesystem::path> result;
              for (auto it : paths) {
                  result[it.first] = it.second.cast<std::filesystem::path>().parent_path();
              }
              return result;
          });
#endif

#ifdef PYBIND11_TEST_VARIANT
    static_assert(std::is_same<py::detail::variant_caster_visitor::result_type, py::handle>::value,
                  "visitor::result_type is required by boost::variant in C++11 mode");

    struct visitor {
        using result_type = const char *;

        result_type operator()(int) { return "int"; }
        result_type operator()(const std::string &) { return "std::string"; }
        result_type operator()(double) { return "double"; }
        result_type operator()(std::nullptr_t) { return "std::nullptr_t"; }
        result_type operator()(const NoDefaultCtor &) { return "NoDefaultCtor"; }
#    if defined(PYBIND11_HAS_VARIANT)
        result_type operator()(std::monostate) { return "std::monostate"; }
#    endif
    };

    // test_variant
    m.def("load_variant", [](const variant<int, std::string, double, std::nullptr_t> &v) {
        return py::detail::visit_helper<variant>::call(visitor(), v);
    });
    m.def("load_variant_2pass", [](variant<int, double> v) {
        return py::detail::visit_helper<variant>::call(visitor(), v);
    });
    m.def("cast_variant", []() {
        using V = variant<int, std::string>;
        return py::make_tuple(V(5), V("Hello"));
    });

#    if defined(PYBIND11_HAS_VARIANT)
    // std::monostate tests.
    m.def("load_monostate_variant",
          [](const variant<std::monostate, int, std::string> &v) -> const char * {
              return py::detail::visit_helper<variant>::call(visitor(), v);
          });
    m.def("cast_monostate_variant", []() {
        using V = variant<std::monostate, int, std::string>;
        return py::make_tuple(V{}, V(5), V("Hello"));
    });
    m.def("load_assign_only_variant",
          [](const assign_only::variant<int, double> &v) { return visit(visitor(), v); });
    m.def("cast_assign_only_variant", []() {
        assign_only::variant<int, double> v;
        v = 2.5;
        return v;
    });
    m.def("load_direct_variant",
          [](const assign_only::direct_variant<double, int> &v) { return visit(visitor(), v); });
#    endif
#    if defined(PYBIND11_HAS_VARIANT) && defined(PYBIND11_HAS_OPTIONAL)
    // #4108: no alternative is default constructible.
    using no_default_variant = variant<NoDefaultCtor, std::string>;
    m.def("load_no_default_variant", [](no_default_variant v) {
        return py::detail::visit_helper<variant>::call(visitor(), v);
    });
    m.def("load_no_default_variant_ref", [](no_default_variant &v) {
        return py::detail::visit_helper<variant>::call(visitor(), v);
    });
    m.def("load_no_default_variant_rref", [](no_default_variant &&v) {
        no_default_variant moved = std::move(v);
        return py::detail::visit_helper<variant>::call(visitor(), moved);
    });
    m.def("load_no_default_variant_ptr", [](no_default_variant *v) {
        return py::detail::visit_helper<variant>::call(visitor(), *v);
    });
    m.def("make_no_default_variant", [](int i) { return no_default_variant(NoDefaultCtor(i)); });

    // The loaded alternative can refer to the previous value of a reused caster.
    using variant_alias::Tracked;
    py::class_<Tracked>(m, "TrackedAlternative")
        .def(py::init<int>())
        .def_readonly("val", &Tracked::val);
    py::class_<variant_alias::Owner>(m, "VariantOwner");
    py::class_<variant_alias::Source, variant_alias::PySource>(m, "VariantSource")
        .def(py::init<>());
    m.def(
        "variant_source_alternative",
        [](variant_alias::Source &s) -> const Tracked & { return std::get<Tracked>(s.get()); },
        py::return_value_policy::reference);
    m.def("tracked_dead_copies", []() { return Tracked::dead_copies(); });
#    endif
#endif

    // #528: templated constructor
    // (no python tests: the test here is that this compiles)
    m.def("tpl_ctor_vector", [](std::vector<TplCtorClass> &) {});
    m.def("tpl_ctor_map", [](std::unordered_map<TplCtorClass, TplCtorClass> &) {});
    m.def("tpl_ctor_set", [](std::unordered_set<TplCtorClass> &) {});
#if defined(PYBIND11_HAS_OPTIONAL)
    m.def("tpl_constr_optional", [](std::optional<TplCtorClass> &) {});
#endif
#if defined(PYBIND11_TEST_BOOST)
    m.def("tpl_constr_optional_boost", [](boost::optional<TplCtorClass> &) {});
#endif

    // test_vec_of_reference_wrapper
    // #171: Can't return STL structures containing reference wrapper
    m.def("return_vec_of_reference_wrapper", [](std::reference_wrapper<UserType> p4) {
        static UserType p1{1}, p2{2}, p3{3};
        return std::vector<std::reference_wrapper<UserType>>{
            std::ref(p1), std::ref(p2), std::ref(p3), p4};
    });

    // test_stl_pass_by_pointer
    m.def("stl_pass_by_pointer", [](std::vector<int> *v) { return *v; }, "v"_a = nullptr);

    // #1258: pybind11/stl.h converts string to vector<string>
    m.def("func_with_string_or_vector_string_arg_overload",
          [](const std::vector<std::string> &) { return 1; });
    m.def("func_with_string_or_vector_string_arg_overload",
          [](const std::list<std::string> &) { return 2; });
    m.def("func_with_string_or_vector_string_arg_overload", [](const std::string &) { return 3; });

#ifdef PYBIND11_HAS_STRING_VIEW
    m.def("func_with_string_views", [](const std::vector<std::string_view> &svs) {
        py::list l;
        for (std::string_view sv : svs) {
            l.append(sv);
        }
        return l;
    });
    m.def("string_view_life_support_check",
          [](const std::vector<std::string_view> &, int, const py::list &destroyed) {
              return destroyed.size();
          });
    m.def("nested_string_view_life_support_check",
          [](const std::vector<std::vector<std::string_view>> &, int, const py::list &destroyed) {
              return destroyed.size();
          });
#endif

    // test_element_casters_kept_alive
    // #2527: these elements refer to data that their type casters own
    m.def("load_vector_cstr", [](const std::vector<const char *> &v) { return copy_strings(v); });
    m.def("load_vector_wcstr",
          [](const std::vector<const wchar_t *> &v) { return copy_strings(v); });
    m.def("load_vector_str_ptr", [](const std::vector<std::string *> &v) {
        py::list out;
        for (const std::string *s : v) {
            out.append(*s);
        }
        return out;
    });
    m.def("load_vector_str_ref",
          [](const std::vector<std::reference_wrapper<const std::string>> &v) {
              py::list out;
              for (const std::string &s : v) {
                  out.append(s);
              }
              return out;
          });
    m.def("load_nested_vector_cstr", [](const std::vector<std::vector<const char *>> &v) {
        py::list out;
        for (const auto &inner : v) {
            out.append(copy_strings(inner));
        }
        return out;
    });
    m.def("load_vector_pair_cstr", [](const std::vector<std::pair<const char *, int>> &v) {
        std::vector<std::pair<std::string, int>> out;
        out.reserve(v.size());
        for (const auto &p : v) {
            out.emplace_back(p.first, p.second);
        }
        return out;
    });
    m.def("load_array_cstr", [](const std::array<const char *, 2> &v) { return copy_strings(v); });
    m.def("load_valarray_cstr", [](const std::valarray<const char *> &v) {
        py::list out;
        for (size_t i = 0; i < v.size(); i++) {
            out.append(v[i]);
        }
        return out;
    });
    m.def("load_set_cstr", [](const std::set<const char *> &v) { return copy_strings(v); });
    m.def("load_map_cstr", [](const std::map<const char *, const char *> &v) {
        std::map<std::string, std::string> out;
        for (const auto &p : v) {
            out.emplace(p.first, p.second);
        }
        return out;
    });
    m.def("load_map_array_cstr", [](const std::map<std::string, std::array<const char *, 2>> &v) {
        py::dict out;
        for (const auto &kv : v) {
            out[py::str(kv.first)] = copy_strings(kv.second);
        }
        return out;
    });
    m.def("load_vector_span", [](const std::vector<IntSpan> &v) {
        py::list out;
        for (const IntSpan &span : v) {
            out.append(std::vector<int>(span.data, span.data + span.size));
        }
        return out;
    });
#ifdef PYBIND11_HAS_OPTIONAL
    m.def("load_optional_cstr",
          [](const std::optional<const char *> &v) { return std::string(v.value()); });
#endif
#ifdef PYBIND11_HAS_VARIANT
    m.def("load_variant_vector_cstr", [](const std::variant<int, std::vector<const char *>> &v) {
        return copy_strings(std::get<std::vector<const char *>>(v));
    });
    // Returns the index of the alternative and the number of live type caster tokens.
    m.def("load_variant_token_view", [](const std::variant<TokenView, int> &v) {
        return std::make_pair(v.index(), token_source().use_count() - 1);
    });
#endif
    using py::detail::cast_refers_to_caster;
    static_assert(cast_refers_to_caster<std::vector<const char *>>::value, "");
    static_assert(cast_refers_to_caster<std::vector<std::vector<const char *>>>::value, "");
    static_assert(cast_refers_to_caster<std::map<int, std::pair<int, std::string *>>>::value, "");
    // These element casters must not be kept
    static_assert(!cast_refers_to_caster<std::vector<std::string>>::value, "");
    static_assert(!cast_refers_to_caster<std::vector<std::vector<int>>>::value, "");
    static_assert(!cast_refers_to_caster<std::vector<UserType *>>::value, "");
    static_assert(!cast_refers_to_caster<std::vector<std::reference_wrapper<UserType>>>::value,
                  "");

    class Placeholder {
    public:
        Placeholder() { print_created(this); }
        Placeholder(const Placeholder &) = delete;
        ~Placeholder() { print_destroyed(this); }
    };
    py::class_<Placeholder>(m, "Placeholder");

    /// test_stl_vector_ownership
    m.def(
        "test_stl_ownership",
        []() {
            std::vector<Placeholder *> result;
            result.push_back(new Placeholder());
            return result;
        },
        py::return_value_policy::take_ownership);

    m.def("array_cast_sequence", [](std::array<int, 3> x) { return x; });

    /// test_issue_1561
    struct Issue1561Inner {
        std::string data;
    };
    struct Issue1561Outer {
        std::vector<Issue1561Inner> list;
    };

    py::class_<Issue1561Inner>(m, "Issue1561Inner")
        .def(py::init<std::string>())
        .def_readwrite("data", &Issue1561Inner::data);

    py::class_<Issue1561Outer>(m, "Issue1561Outer")
        .def(py::init<>())
        .def_readwrite("list", &Issue1561Outer::list);

    m.def(
        "return_vector_bool_raw_ptr",
        []() { return new std::vector<bool>(4513); },
        // Without explicitly specifying `take_ownership`, this function leaks.
        py::return_value_policy::take_ownership);

    m.def("pass_std_vector_int", pass_std_vector_int);
    m.def("pass_std_vector_pair_int", [](const std::vector<std::pair<int, int>> &v) {
        int zum = 0;
        for (const auto &ij : v) {
            zum += ij.first * 100 + ij.second;
        }
        return zum;
    });
    m.def("pass_std_array_int_2", [](const std::array<int, 2> &a) {
        return pass_std_vector_int(std::vector<int>(a.begin(), a.end())) + 1;
    });
    m.def("pass_std_set_int", [](const std::set<int> &s) {
        int zum = 200;
        for (const int i : s) {
            zum += 3 * i;
        }
        return zum;
    });
    m.def("pass_std_map_int", [](const std::map<int, int> &m) {
        int zum = 500;
        for (const auto &p : m) {
            zum += p.first * 1000 + p.second;
        }
        return zum;
    });
    m.def("load_map_with_caster_callback", [](const py::dict &d, const py::function &callback) {
        struct CallbackGuard {
            const py::function *previous;
            ~CallbackGuard() { map_value_caster_callback = previous; }
        } guard{map_value_caster_callback};
        map_value_caster_callback = &callback;
        return d.cast<std::map<int, MapValueWithCasterCallback>>().at(1).value;
    });
    m.def("roundtrip_std_vector_int", [](const std::vector<int> &v) { return v; });
    m.def("roundtrip_std_map_str_int", [](const std::map<std::string, int> &m) { return m; });
    m.def("roundtrip_std_set_int", [](const std::set<int> &s) { return s; });
    m.def(
        "roundtrip_std_vector_int_noconvert",
        [](const std::vector<int> &v) { return v; },
        py::arg("v").noconvert());
    m.def(
        "roundtrip_std_map_str_int_noconvert",
        [](const std::map<std::string, int> &m) { return m; },
        py::arg("m").noconvert());
    m.def(
        "roundtrip_std_set_int_noconvert",
        [](const std::set<int> &s) { return s; },
        py::arg("s").noconvert());

    // test_issue_5558: a map-like derived class with `__getitem__` but no
    // `__len__` must not be probed as a sequence by the vector overload.
    struct Issue5558Base {};
    struct Issue5558Derived : Issue5558Base {};
    py::class_<Issue5558Base>(m, "Issue5558Base").def(py::init<>());
    py::class_<Issue5558Derived, Issue5558Base>(m, "Issue5558Derived")
        .def(py::init<>())
        .def("__getitem__", [](Issue5558Derived &, const py::object &) -> py::object {
            throw py::key_error("map-like: no integer keys");
        });
    m.def("issue_5558_overload",
          [](const std::vector<Issue5558Base> &) { return "vector<Issue5558Base>"; });
    m.def("issue_5558_overload", [](const Issue5558Derived &) { return "Issue5558Derived"; });
    m.def("roundtrip_std_deque_int", [](const std::deque<int> &v) { return v; });
    m.def("roundtrip_std_list_int", [](const std::list<int> &v) { return v; });
}
