from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import weakref

import pytest

import env
import pybind11_tests
from pybind11_tests import ConstructorStats, UserType
from pybind11_tests import stl as m


def test_vector(doc):
    """std::vector <-> list"""
    lst = m.cast_vector()
    assert lst == [1]
    lst.append(2)
    assert m.load_vector(lst)
    assert m.load_vector(tuple(lst))

    assert m.cast_bool_vector() == [True, False]
    assert m.load_bool_vector([True, False])
    assert m.load_bool_vector((True, False))

    assert doc(m.cast_vector) == "cast_vector() -> list[int]"
    assert (
        doc(m.load_vector)
        == "load_vector(arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> bool"
    )

    # Test regression caused by 936: pointers to stl containers weren't castable
    assert m.cast_ptr_vector() == ["lvalue", "lvalue"]

    if hasattr(m, "func_with_string_views"):

        def gen():
            return ("a" + str(x) for x in range(10000, 10010))

        expected = list(gen())
        assert m.func_with_string_views(gen()) == expected
        assert m.func_with_string_views(x.encode() for x in gen()) == expected
        assert (
            m.func_with_string_views(bytearray(x.encode()) for x in gen()) == expected
        )


@pytest.mark.skipif(
    not hasattr(m, "string_view_life_support_check"), reason="no <string_view>"
)
@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
def test_string_view_life_support_during_argument_conversion():
    # Design background: PR #6096, "Why these lifetime tests are deliberately
    # implementation-aware".
    # This test uses conversion of a later argument as a checkpoint between
    # loading the string views and entering the C++ function. Argument casters
    # run left-to-right: after the first argument creates the views, the second
    # argument's __index__ clears the list that owned their Python strings and
    # forces GC. The C++ probe checks only whether those strings were destroyed,
    # never the potentially dangling views. Zero during the call proves that
    # loader life support worked; dead weakrefs afterward prove that it did not
    # keep the strings alive too long.
    destroyed = []

    class TrackedString(str):
        pass

    source = [TrackedString("first"), TrackedString("second")]
    weakrefs = [weakref.ref(item, lambda _: destroyed.append(None)) for item in source]

    # Clear the only Python owners after the views have loaded, but before the
    # bound function is called.
    class ClearSourceOnIndex:
        def __index__(self):
            source.clear()
            pytest.gc_collect()
            return 0

    assert (
        m.string_view_life_support_check(source, ClearSourceOnIndex(), destroyed) == 0
    )
    assert source == []
    pytest.gc_collect()
    assert len(destroyed) == 2
    assert all(ref() is None for ref in weakrefs)


@pytest.mark.skipif(
    not hasattr(m, "string_view_life_support_check"), reason="no <string_view>"
)
@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
@pytest.mark.parametrize(
    ("element_type", "values"),
    [
        pytest.param(str, ("first", "second"), id="str"),
        pytest.param(bytes, (b"first", b"second"), id="bytes"),
        pytest.param(bytearray, (b"first", b"second"), id="bytearray"),
    ],
)
def test_string_view_life_support_for_generator(element_type, values):
    destroyed = []

    class Tracked(element_type):
        def __del__(self):
            destroyed.append(None)

    def source():
        for value in values:
            yield Tracked(value)

    class CollectGarbageOnIndex:
        def __index__(self):
            pytest.gc_collect()
            return 0

    assert (
        m.string_view_life_support_check(source(), CollectGarbageOnIndex(), destroyed)
        == 0
    )
    pytest.gc_collect()
    assert len(destroyed) == len(values)


@pytest.mark.skipif(
    not hasattr(m, "nested_string_view_life_support_check"),
    reason="no <string_view>",
)
@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
def test_string_view_life_support_for_nested_containers():
    # Design background: PR #6096, "Why these lifetime tests are deliberately
    # implementation-aware". This uses the later-argument checkpoint described
    # in test_string_view_life_support_during_argument_conversion. Here,
    # clearing the outer list also releases the inner lists, verifying that life
    # support reaches every Python string backing a view in the recursively
    # converted std::vector<std::vector<std::string_view>>.
    destroyed = []

    class TrackedString(str):
        def __del__(self):
            destroyed.append(None)

    source = [
        [TrackedString("first"), TrackedString("second")],
        [TrackedString("third"), TrackedString("fourth")],
    ]

    class ClearSourceOnIndex:
        def __index__(self):
            source.clear()
            pytest.gc_collect()
            return 0

    assert (
        m.nested_string_view_life_support_check(source, ClearSourceOnIndex(), destroyed)
        == 0
    )
    assert source == []
    pytest.gc_collect()
    assert len(destroyed) == 4


def test_element_casters_kept_alive():
    """#2527: elements can refer to data that their type casters own."""
    # One string fits the small string optimization, one is on the heap.
    strs = ["short", "a string that is too long for the small string optimization"]
    assert m.load_vector_cstr(strs) == strs
    assert m.load_vector_cstr(s.encode() for s in strs) == strs
    assert m.load_vector_cstr(["a", None, "b"]) == ["a", None, "b"]
    assert m.load_vector_wcstr(strs) == strs
    assert m.load_vector_str_ptr(strs) == strs
    assert m.load_vector_str_ref(strs) == strs
    assert m.load_nested_vector_cstr([strs, strs[::-1]]) == [strs, strs[::-1]]
    pairs = list(zip(strs, range(2)))
    assert m.load_vector_pair_cstr(pairs) == pairs
    assert m.load_array_cstr(strs) == strs
    assert m.load_valarray_cstr(strs) == strs
    assert sorted(m.load_set_cstr(set(strs))) == sorted(strs)
    str_map = dict(zip(strs, strs[::-1]))
    assert m.load_map_cstr(str_map) == str_map
    str_lists = {"x": strs, "y": strs[::-1]}
    assert m.load_map_array_cstr(str_lists) == str_lists
    # A custom type caster that declares `refers_to_caster`
    assert m.load_vector_span([[1, 2], [3, 4, 5]]) == [[1, 2], [3, 4, 5]]
    if hasattr(m, "load_optional_cstr"):
        assert m.load_optional_cstr(strs[0]) == strs[0]
        assert m.load_optional_cstr(strs[1]) == strs[1]
    if hasattr(m, "load_variant_vector_cstr"):
        assert m.load_variant_vector_cstr(strs) == strs
        # The type caster of a rejected alternative is released before the call
        assert m.load_variant_token_view("x") == (0, 1)
        assert m.load_variant_token_view(1) == (1, 0)


def test_deque():
    """std::deque <-> list"""
    lst = m.cast_deque()
    assert lst == [1]
    lst.append(2)
    assert m.load_deque(lst)
    assert m.load_deque(tuple(lst))


def test_array(doc):
    """std::array <-> list"""
    lst = m.cast_array()
    assert lst == [1, 2]
    assert m.load_array(lst)
    assert m.load_array(tuple(lst))

    assert (
        doc(m.cast_array)
        == 'cast_array() -> typing.Annotated[list[int], "FixedSize(2)"]'
    )
    assert (
        doc(m.load_array)
        == 'load_array(arg0: typing.Annotated[collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], "FixedSize(2)"]) -> bool'
    )


def test_array_no_default_ctor():
    lst = m.NoDefaultCtorArray(3)
    assert [e.val for e in lst.arr] == [13, 23]
    lst.arr = m.NoDefaultCtorArray(4).arr
    assert [e.val for e in lst.arr] == [14, 24]
    lst.arr = (m.NoDefaultCtor(i) for i in (5, 6))
    assert [e.val for e in lst.arr] == [5, 6]
    with pytest.raises(TypeError):
        lst.arr = [m.NoDefaultCtor(7), 8]
    assert [e.val for e in lst.arr] == [5, 6]


@pytest.mark.parametrize(
    ("load", "item_type", "offset"),
    [
        pytest.param(
            m.load_array_not_copy_assignable,
            m.NotCopyAssignable,
            0,
            id="not_copy_assignable",
        ),
        pytest.param(
            m.load_array_assign_is_no_op, m.AssignIsNoOp, 0, id="assign_is_no_op"
        ),
        pytest.param(
            m.load_array_throwing_default_ctor,
            m.ThrowingDefaultCtor,
            0,
            id="throwing_default_ctor",
        ),
        pytest.param(
            m.load_array_no_default_ctor, m.NoDefaultCtor, 0, id="no_default_ctor"
        ),
        pytest.param(
            m.load_array_ctor_template_lvalue,
            m.CtorTemplateLvalue,
            100,
            id="ctor_template_lvalue",
        ),
    ],
)
def test_array_element_types(load, item_type, offset):
    # `offset` is what the constructor template adds when the elements are constructed.
    assert load([item_type(1), item_type(2)]) == [1 + offset, 2 + offset]
    with pytest.raises(TypeError):
        load([item_type(1)])
    with pytest.raises(TypeError):
        load([item_type(1), 2])


def test_array_cast_only_element():
    assert m.cast_array_cast_only_element() == [1, 2]


def test_array_nested():
    assert m.nested_array_cast_sequence([("a", "b"), ["c", "d"]]) == [
        ["a", "b"],
        ["c", "d"],
    ]
    with pytest.raises(TypeError):
        m.nested_array_cast_sequence([("a", "b"), ("c",)])
    assert m.nested_numeric_array_cast_sequence([(1, 2j), [3.5, 4]]) == [
        [1, 2j],
        [3.5, 4],
    ]
    with pytest.raises(TypeError):
        m.nested_numeric_array_cast_sequence([(1, 2j), [3.5]])
    assert m.load_array_opaque_const_int_array([m.make_opaque_const_int_array()]) == 7


def test_array_large():
    size = 102400
    assert m.sum_large_array(range(size)) == (size - 1) * size // 2
    with pytest.raises(TypeError):
        m.sum_large_array(range(size - 1))
    with pytest.raises(TypeError):
        m.sum_large_array([0] * (size - 1) + ["x"])


def test_array_custom_type():
    """A fixed-size `ArrayType` other than `std::array` only has to be constructible."""
    assert m.fixed_array3_cast_sequence([1, 2, 3]) == [1.0, 2.0, 3.0]
    with pytest.raises(TypeError):
        m.fixed_array3_cast_sequence([1, 2])


def test_array_custom_resizable_type():
    assert m.load_resizable_array([1, 2, 3]) == [1, 2, 3]


def test_valarray(doc):
    """std::valarray <-> list"""
    lst = m.cast_valarray()
    assert lst == [1, 4, 9]
    assert m.load_valarray(lst)
    assert m.load_valarray(tuple(lst))
    assert m.valarray_cast_sequence(i * i for i in range(4)) == [0, 1, 4, 9]
    assert m.valarray_cast_sequence([]) == []
    with pytest.raises(TypeError):
        m.valarray_cast_sequence([1, "x"])

    assert doc(m.cast_valarray) == "cast_valarray() -> list[int]"
    assert (
        doc(m.load_valarray)
        == "load_valarray(arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> bool"
    )


def test_map(doc):
    """std::map <-> dict"""
    d = m.cast_map()
    assert d == {"key": "value"}
    assert "key" in d
    d["key2"] = "value2"
    assert "key2" in d
    assert m.load_map(d)

    assert doc(m.cast_map) == "cast_map() -> dict[str, str]"
    assert (
        doc(m.load_map) == "load_map(arg0: collections.abc.Mapping[str, str]) -> bool"
    )


def test_set(doc):
    """std::set <-> set"""
    s = m.cast_set()
    assert s == {"key1", "key2"}
    s.add("key3")
    assert m.load_set(s)
    assert m.load_set(frozenset(s))

    assert doc(m.cast_set) == "cast_set() -> set[str]"
    assert doc(m.load_set) == "load_set(arg0: collections.abc.Set[str]) -> bool"


def test_recursive_casting():
    """Tests that stl casters preserve lvalue/rvalue context for container values"""
    assert m.cast_rv_vector() == ["rvalue", "rvalue"]
    assert m.cast_lv_vector() == ["lvalue", "lvalue"]
    assert m.cast_rv_array() == ["rvalue", "rvalue", "rvalue"]
    assert m.cast_lv_array() == ["lvalue", "lvalue"]
    assert m.cast_rv_map() == {"a": "rvalue"}
    assert m.cast_lv_map() == {"a": "lvalue", "b": "lvalue"}
    assert m.cast_rv_nested() == [[[{"b": "rvalue", "c": "rvalue"}], [{"a": "rvalue"}]]]
    assert m.cast_lv_nested() == {
        "a": [[["lvalue", "lvalue"]], [["lvalue", "lvalue"]]],
        "b": [[["lvalue", "lvalue"], ["lvalue", "lvalue"]]],
    }

    # Issue #853 test case:
    z = m.cast_unique_ptr_vector()
    assert z[0].value == 7
    assert z[1].value == 42


def test_vector_of_elem_docstrings(doc):
    elem = "m.stl.VecSmartPtrElem"
    assert doc(m.roundtrip_elem_vector) == (
        f"roundtrip_elem_vector(arg0: collections.abc.Sequence[{elem}]) -> list[{elem}]"
    )


@pytest.mark.parametrize("kind", ["shared", "unique"])
def test_vector_of_smart_ptr_docstrings(doc, kind):
    elem = "m.stl.VecSmartPtrElem | None"
    roundtrip = getattr(m, f"roundtrip_{kind}_ptr_vector")
    assert doc(roundtrip) == (
        f"roundtrip_{kind}_ptr_vector(arg0: collections.abc.Sequence[{elem}]) -> list[{elem}]"
    )


def test_roundtrip_elem_vector():
    v1 = [m.VecSmartPtrElem(1), m.VecSmartPtrElem(2)]
    v2 = m.roundtrip_elem_vector(v1)
    assert all(isinstance(e, m.VecSmartPtrElem) for e in v1)
    assert [e.value for e in v1] == [1, 2]
    assert all(isinstance(e, m.VecSmartPtrElem) for e in v2)
    assert [e.value for e in v2] == [1, 2]
    assert all(a is not b for a, b in zip(v1, v2))


def test_roundtrip_shared_ptr_vector():
    v1 = [m.VecSmartPtrElem(1), None]
    v2 = m.roundtrip_shared_ptr_vector(v1)
    assert isinstance(v1[0], m.VecSmartPtrElem)
    assert v1[0].value == 1
    assert v1[1] is None
    assert isinstance(v2[0], m.VecSmartPtrElem)
    assert v2[0].value == 1
    assert v2[1] is None
    assert v1[0] is v2[0]


def test_roundtrip_unique_ptr_vector():
    v1 = [m.VecSmartPtrElem(1), None]
    v2 = m.roundtrip_unique_ptr_vector(v1)
    # Ownership was transferred to C++, so the original object is disowned.
    assert isinstance(v1[0], m.VecSmartPtrElem)
    with pytest.raises(ValueError, match="disowned"):
        _ = v1[0].value
    assert isinstance(v2[0], m.VecSmartPtrElem)
    assert v2[0].value == 1
    assert v2[1] is None


def test_move_out_container():
    """Properties use the `reference_internal` policy by default. If the underlying function
    returns an rvalue, the policy is automatically changed to `move` to avoid referencing
    a temporary. In case the return value is a container of user-defined types, the policy
    also needs to be applied to the elements, not just the container."""
    c = m.MoveOutContainer()
    moved_out_list = c.move_list
    assert [x.value for x in moved_out_list] == [0, 1, 2]


@pytest.mark.skipif(not hasattr(m, "has_optional"), reason="no <optional>")
def test_optional():
    assert m.double_or_zero(None) == 0
    assert m.double_or_zero(42) == 84
    pytest.raises(TypeError, m.double_or_zero, "foo")

    assert m.half_or_none(0) is None
    assert m.half_or_none(42) == 21
    pytest.raises(TypeError, m.half_or_none, "foo")

    assert m.test_nullopt() == 42
    assert m.test_nullopt(None) == 42
    assert m.test_nullopt(42) == 42
    assert m.test_nullopt(43) == 43

    assert m.test_no_assign() == 42
    assert m.test_no_assign(None) == 42
    assert m.test_no_assign(m.NoAssign(43)) == 43
    pytest.raises(TypeError, m.test_no_assign, 43)

    assert m.nodefer_none_optional(None)

    holder = m.OptionalHolder()
    mvalue = holder.member
    assert mvalue.initialized
    assert holder.member_initialized()

    props = m.OptionalProperties()
    assert int(props.access_by_ref) == 42
    assert int(props.access_by_copy) == 42


@pytest.mark.skipif(not hasattr(m, "has_boost_optional"), reason="no <boost/optional>")
def test_boost_optional():
    assert m.double_or_zero_boost(None) == 0
    assert m.double_or_zero_boost(42) == 84
    pytest.raises(TypeError, m.double_or_zero_boost, "foo")

    assert m.half_or_none_boost(0) is None
    assert m.half_or_none_boost(42) == 21
    pytest.raises(TypeError, m.half_or_none_boost, "foo")

    assert m.test_nullopt_boost() == 42
    assert m.test_nullopt_boost(None) == 42
    assert m.test_nullopt_boost(42) == 42
    assert m.test_nullopt_boost(43) == 43

    assert m.test_no_assign_boost() == 42
    assert m.test_no_assign_boost(None) == 42
    assert m.test_no_assign_boost(m.NoAssign(43)) == 43
    pytest.raises(TypeError, m.test_no_assign_boost, 43)

    holder = m.OptionalBoostHolder()
    mvalue = holder.member
    assert mvalue.initialized
    assert holder.member_initialized()

    props = m.OptionalBoostProperties()
    assert int(props.access_by_ref) == 42
    assert int(props.access_by_copy) == 42


def test_reference_sensitive_optional(doc):
    assert m.double_or_zero_refsensitive(None) == 0
    assert m.double_or_zero_refsensitive(42) == 84
    pytest.raises(TypeError, m.double_or_zero_refsensitive, "foo")

    assert (
        doc(m.double_or_zero_refsensitive)
        == "double_or_zero_refsensitive(arg0: typing.SupportsInt | typing.SupportsIndex | None) -> int"
    )

    assert m.half_or_none_refsensitive(0) is None
    assert m.half_or_none_refsensitive(42) == 21
    pytest.raises(TypeError, m.half_or_none_refsensitive, "foo")

    assert m.test_nullopt_refsensitive() == 42
    assert m.test_nullopt_refsensitive(None) == 42
    assert m.test_nullopt_refsensitive(42) == 42
    assert m.test_nullopt_refsensitive(43) == 43

    assert m.test_no_assign_refsensitive() == 42
    assert m.test_no_assign_refsensitive(None) == 42
    assert m.test_no_assign_refsensitive(m.NoAssign(43)) == 43
    pytest.raises(TypeError, m.test_no_assign_refsensitive, 43)

    holder = m.OptionalRefSensitiveHolder()
    mvalue = holder.member
    assert mvalue.initialized
    assert holder.member_initialized()

    props = m.OptionalRefSensitiveProperties()
    assert int(props.access_by_ref) == 42
    assert int(props.access_by_copy) == 42


@pytest.mark.skipif(not hasattr(m, "has_filesystem"), reason="no <filesystem>")
def test_fs_path():
    from pathlib import Path

    class PseudoStrPath:
        def __fspath__(self):
            return "foo/bar"

    class PseudoBytesPath:
        def __fspath__(self):
            return b"foo/bar"

    # Single argument
    assert m.parent_path(Path("foo/bar")) == Path("foo")
    assert m.parent_path("foo/bar") == Path("foo")
    assert m.parent_path(b"foo/bar") == Path("foo")
    assert m.parent_path(PseudoStrPath()) == Path("foo")
    assert m.parent_path(PseudoBytesPath()) == Path("foo")
    # std::vector
    assert m.parent_paths(["foo/bar", "foo/baz"]) == [Path("foo"), Path("foo")]
    # py::typing::List
    assert m.parent_paths_list(["foo/bar", "foo/baz"]) == [Path("foo"), Path("foo")]
    # Nested py::typing::List
    assert m.parent_paths_nested_list([["foo/bar"], ["foo/baz", "foo/buzz"]]) == [
        [Path("foo")],
        [Path("foo"), Path("foo")],
    ]
    # py::typing::Tuple
    assert m.parent_paths_tuple(("foo/bar", "foo/baz")) == (Path("foo"), Path("foo"))
    # py::typing::Dict
    assert m.parent_paths_dict(
        {
            "key1": Path("foo/bar"),
            "key2": "foo/baz",
            "key3": b"foo/buzz",
        }
    ) == {
        "key1": Path("foo"),
        "key2": Path("foo"),
        "key3": Path("foo"),
    }


@pytest.mark.skipif(not hasattr(m, "has_filesystem"), reason="no <filesystem>")
@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
@pytest.mark.parametrize(
    ("path_value", "wide"),
    [(b"foo/bar", False), ("foo/bar", True)],
    ids=["narrow", "wide"],
)
def test_fs_path_releases_references_when_assignment_throws(path_value, wide):
    destroyed = []

    class TrackedPath(type(path_value)):
        def __del__(self):
            destroyed.append(None)

    class PathLike:
        def __fspath__(self):
            return TrackedPath(path_value)

    with pytest.raises(RuntimeError, match="^path assignment failed$"):
        m.throw_in_path_assignment(PathLike(), wide)

    pytest.gc_collect()
    assert destroyed == [None]


@pytest.mark.skipif(not hasattr(m, "has_filesystem"), reason="no <filesystem>")
def test_path_typing(doc):
    # Single argument
    assert (
        doc(m.parent_path)
        == "parent_path(arg0: os.PathLike | str | bytes) -> pathlib.Path"
    )
    # std::vector
    assert (
        doc(m.parent_paths)
        == "parent_paths(arg0: collections.abc.Sequence[os.PathLike | str | bytes]) -> list[pathlib.Path]"
    )
    # py::typing::List
    assert (
        doc(m.parent_paths_list)
        == "parent_paths_list(arg0: list[os.PathLike | str | bytes]) -> list[pathlib.Path]"
    )
    # Nested py::typing::List
    assert (
        doc(m.parent_paths_nested_list)
        == "parent_paths_nested_list(arg0: list[list[os.PathLike | str | bytes]]) -> list[list[pathlib.Path]]"
    )
    # py::typing::Tuple
    assert (
        doc(m.parent_paths_tuple)
        == "parent_paths_tuple(arg0: tuple[os.PathLike | str | bytes, os.PathLike | str | bytes]) -> tuple[pathlib.Path, pathlib.Path]"
    )
    # py::typing::Dict
    assert (
        doc(m.parent_paths_dict)
        == "parent_paths_dict(arg0: dict[str, os.PathLike | str | bytes]) -> dict[str, pathlib.Path]"
    )


@pytest.mark.skipif(not hasattr(m, "load_variant"), reason="no <variant>")
def test_variant(doc):
    assert m.load_variant(1) == "int"
    assert m.load_variant("1") == "std::string"
    assert m.load_variant(1.0) == "double"
    assert m.load_variant(None) == "std::nullptr_t"

    assert m.load_variant_2pass(1) == "int"
    assert m.load_variant_2pass(1.0) == "double"

    assert m.cast_variant() == (5, "Hello")

    assert (
        doc(m.load_variant)
        == "load_variant(arg0: typing.SupportsInt | typing.SupportsIndex | str | typing.SupportsFloat | typing.SupportsIndex | None) -> str"
    )


@pytest.mark.skipif(
    not hasattr(m, "load_monostate_variant"), reason="no std::monostate"
)
def test_variant_monostate(doc):
    assert m.load_monostate_variant(None) == "std::monostate"
    assert m.load_monostate_variant(1) == "int"
    assert m.load_monostate_variant("1") == "std::string"

    assert m.cast_monostate_variant() == (None, 5, "Hello")

    assert (
        doc(m.load_monostate_variant)
        == "load_monostate_variant(arg0: None | typing.SupportsInt | typing.SupportsIndex | str) -> str"
    )


@pytest.mark.skipif(not hasattr(m, "load_assign_only_variant"), reason="no <variant>")
def test_variant_assign_only():
    """Custom variants can accept an alternative by assignment only"""
    assert m.load_assign_only_variant(1) == "int"
    assert m.load_assign_only_variant(1.5) == "double"
    assert m.cast_assign_only_variant() == 2.5
    # A derived caster can write `value` as the variant type.
    assert m.load_direct_variant(1) == "int"
    assert m.load_direct_variant(1.5) == "double"


@pytest.mark.skipif(not hasattr(m, "load_no_default_variant"), reason="no <variant>")
def test_variant_no_default_ctor():
    obj = m.make_no_default_variant(7)
    assert obj.val == 7
    for f in (
        m.load_no_default_variant,
        m.load_no_default_variant_ref,
        m.load_no_default_variant_rref,
        m.load_no_default_variant_ptr,
    ):
        assert f(obj) == "NoDefaultCtor"
        assert f("x") == "std::string"
    with pytest.raises(TypeError):
        m.load_no_default_variant(1)


@pytest.mark.skipif(not hasattr(m, "VariantSource"), reason="no <variant>")
def test_variant_no_default_ctor_self_alias():
    class Source(m.VariantSource):
        def __init__(self):
            super().__init__()
            self.obj = m.TrackedAlternative(3)

        def get(self):
            return self.obj

    source = Source()
    # The object now refers to the alternative in the override caster.
    source.obj = m.variant_source_alternative(source)
    assert m.variant_source_alternative(source).val == 3
    assert m.tracked_dead_copies() == 0


def test_vec_of_reference_wrapper():
    """#171: Can't return reference wrappers (or STL structures containing them)"""
    assert (
        str(m.return_vec_of_reference_wrapper(UserType(4)))
        == "[UserType(1), UserType(2), UserType(3), UserType(4)]"
    )


def test_stl_pass_by_pointer(msg):
    """Passing nullptr or None to an STL container pointer is not expected to work"""
    with pytest.raises(TypeError) as excinfo:
        m.stl_pass_by_pointer()  # default value is `nullptr`
    assert (
        msg(excinfo.value)
        == """
        stl_pass_by_pointer(): incompatible function arguments. The following argument types are supported:
            1. (v: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = None) -> list[int]

        Invoked with:
    """
    )

    with pytest.raises(TypeError) as excinfo:
        m.stl_pass_by_pointer(None)
    assert (
        msg(excinfo.value)
        == """
        stl_pass_by_pointer(): incompatible function arguments. The following argument types are supported:
            1. (v: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = None) -> list[int]

        Invoked with: None
    """
    )

    assert m.stl_pass_by_pointer([1, 2, 3]) == [1, 2, 3]


def test_missing_header_message():
    """Trying convert `list` to a `std::vector`, or vice versa, without including
    <pybind11/stl.h> should result in a helpful suggestion in the error message"""
    import pybind11_cross_module_tests as cm

    expected_message = (
        "Did you forget to `#include <pybind11/stl.h>`? Or <pybind11/complex.h>,\n"
        "<pybind11/functional.h>, <pybind11/chrono.h>, etc. Some automatic\n"
        "conversions are optional and require extra headers to be included\n"
        "when compiling your pybind11 module."
    )

    with pytest.raises(TypeError) as excinfo:
        cm.missing_header_arg([1.0, 2.0, 3.0])
    assert expected_message in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        cm.missing_header_return()
    assert expected_message in str(excinfo.value)


def test_function_with_string_and_vector_string_arg():
    """Check if a string is NOT implicitly converted to a list, which was the
    behavior before fix of issue #1258"""
    assert m.func_with_string_or_vector_string_arg_overload(("A", "B")) == 2
    assert m.func_with_string_or_vector_string_arg_overload(["A", "B"]) == 2
    assert m.func_with_string_or_vector_string_arg_overload("A") == 3


@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
def test_stl_ownership():
    cstats = ConstructorStats.get(m.Placeholder)
    assert cstats.alive() == 0
    r = m.test_stl_ownership()
    assert len(r) == 1
    del r
    assert cstats.alive() == 0


def test_array_cast_sequence():
    assert m.array_cast_sequence((1, 2, 3)) == [1, 2, 3]


# (load, item_type, size): one entry for each of the element loops in `array_caster`.
ARRAY_CASTER_LOADS = [
    pytest.param(m.load_array_enum, m.ArrayElementEnum, 2, id="array_assign"),
    pytest.param(m.valarray_cast_sequence, int, 3, id="valarray"),
    pytest.param(
        m.load_array_no_default_ctor, m.NoDefaultCtor, 2, id="array_construct"
    ),
]


class SequenceWithChangingLen:
    """Reports `lens[0]` when first asked for its length, `lens[1]` after that."""

    def __init__(self, items, lens):
        self.items = items
        self.lens = list(lens)
        self.indices = []

    def __len__(self):
        return self.lens.pop(0) if len(self.lens) > 1 else self.lens[0]

    def __getitem__(self, index):
        self.indices.append(index)
        return self.items[index]


@pytest.mark.parametrize(("load", "item_type", "size"), ARRAY_CASTER_LOADS)
@pytest.mark.parametrize("len_change", [-1, 1])
def test_array_caster_len_changes(load, item_type, size, len_change):
    """The length is determined only once, which rules out out-of-bounds accesses."""
    items = [item_type(i) for i in range(size + 1)]
    seq = SequenceWithChangingLen(items, [size, size + len_change])
    assert load(seq) == list(range(size))
    assert seq.indices == list(range(size))


@pytest.mark.parametrize(("load", "item_type", "size"), ARRAY_CASTER_LOADS)
def test_array_caster_len_exceeds_items(load, item_type, size):
    items = [item_type(i) for i in range(size - 1)]
    seq = SequenceWithChangingLen(items, [size])
    with pytest.raises(IndexError):
        load(seq)
    assert seq.indices == list(range(size))


@pytest.mark.parametrize(("load", "item_type", "size"), ARRAY_CASTER_LOADS)
def test_array_caster_items_created_on_the_fly(load, item_type, size):
    """Each item is kept alive until its value was copied (no use-after-free)."""

    class OnTheFly:
        def __len__(self):
            return size

        def __getitem__(self, index):
            return item_type(index + 10)  # The sequence does not retain the item.

    assert load(OnTheFly()) == list(range(10, 10 + size))


def test_issue_1561():
    """check fix for issue #1561"""
    bar = m.Issue1561Outer()
    bar.list = [m.Issue1561Inner("bar")]
    assert bar.list
    assert bar.list[0].data == "bar"


def test_return_vector_bool_raw_ptr():
    # Add `while True:` for manual leak checking.
    v = m.return_vector_bool_raw_ptr()
    assert isinstance(v, list)
    assert len(v) == 4513


@pytest.mark.parametrize(
    ("fn", "offset"), [(m.pass_std_vector_int, 0), (m.pass_std_array_int_2, 1)]
)
def test_pass_std_vector_int(fn, offset):
    assert fn([7, 13]) == 140 + offset
    assert fn({6, 2}) == 116 + offset
    assert fn({"x": 8, "y": 11}.values()) == 138 + offset
    assert fn({3: None, 9: None}.keys()) == 124 + offset
    assert fn(i for i in [4, 17]) == 142 + offset
    assert fn(map(lambda i: i * 3, [8, 7])) == 190 + offset  # noqa: C417
    with pytest.raises(TypeError):
        fn({"x": 0, "y": 1})
    with pytest.raises(TypeError):
        fn({})


def test_pass_std_vector_pair_int():
    fn = m.pass_std_vector_pair_int
    assert fn({1: 2, 3: 4}.items()) == 406
    assert fn(zip([5, 17], [13, 9])) == 2222


def test_list_caster_fully_consumes_generator_object():
    def gen_invalid():
        yield from [1, 2.0, 3]

    gen_obj = gen_invalid()
    with pytest.raises(TypeError):
        m.pass_std_vector_int(gen_obj)
    assert not tuple(gen_obj)


def test_list_caster_rejects_class_named_generator():
    class generator:
        pass

    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.pass_std_vector_int(generator())


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="Requires threads")
@pytest.mark.skipif(env.ANDROID or env.IOS, reason="Requires subprocess support")
def test_generator_check_does_not_deadlock():
    """Two threads doing the first generator conversion at once must both finish.

    The stable-ABI generator check imports `types` once. If the import releases the GIL
    while another thread holds it and waits on the once-only guard, neither thread can
    proceed. Runs in a subprocess so a regression shows up as a timeout, not a hang.
    """
    script = textwrap.dedent(
        f"""
        import sys
        import threading

        sys.path.insert(0, {os.path.dirname(env.__file__)!r})
        sys.path.insert(0, {os.path.dirname(pybind11_tests.__file__)!r})

        from pybind11_tests import stl as m

        # A cold import runs importlib Python code, which can release the GIL.
        del sys.modules["types"]
        sys.setswitchinterval(1e-6)
        start = threading.Barrier(2)

        def convert():
            start.wait()
            for _ in range(100):
                assert m.pass_std_vector_int(x for x in (1, 2, 3)) == 112

        threads = [threading.Thread(target=convert) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print("done")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_pass_std_set_int():
    fn = m.pass_std_set_int
    assert fn({3, 15}) == 254
    assert fn({5: None, 12: None}.keys()) == 251
    with pytest.raises(TypeError):
        fn([])
    with pytest.raises(TypeError):
        fn({})
    with pytest.raises(TypeError):
        fn({}.values())
    with pytest.raises(TypeError):
        fn(i for i in [])


def test_set_caster_dict_keys_failure():
    dict_keys = {1: None, 2.0: None, 3: None}.keys()
    # The asserts does not really exercise anything in pybind11, but if one of
    # them fails in some future version of Python, the set_caster load
    # implementation may need to be revisited.
    assert tuple(dict_keys) == (1, 2.0, 3)
    assert tuple(dict_keys) == (1, 2.0, 3)
    with pytest.raises(TypeError):
        m.pass_std_set_int(dict_keys)
    assert tuple(dict_keys) == (1, 2.0, 3)


class FakePyMappingMissingItems:
    def __getitem__(self, _):
        raise RuntimeError("Not expected to be called.")


class FakePyMappingWithItems(FakePyMappingMissingItems):
    def items(self):
        return ((1, 3), (2, 4))


class FakePyMappingBadItems(FakePyMappingMissingItems):
    def items(self):
        return ((1, 2), (3, "x"))


class FakePyMappingItemsNotCallable(FakePyMappingMissingItems):
    @property
    def items(self):
        return ((1, 2), (3, 4))


class FakePyMappingItemsWithArg(FakePyMappingMissingItems):
    def items(self, _):
        return ((1, 2), (3, 4))


class FakePyMappingGenObj(FakePyMappingMissingItems):
    def __init__(self, gen_obj):
        super().__init__()
        self.gen_obj = gen_obj

    def items(self):
        yield from self.gen_obj


def test_pass_std_map_int():
    fn = m.pass_std_map_int
    assert fn({1: 2, 3: 4}) == 4506
    with pytest.raises(TypeError):
        fn([])
    assert fn(FakePyMappingWithItems()) == 3507
    with pytest.raises(TypeError):
        fn(FakePyMappingMissingItems())
    with pytest.raises(TypeError):
        fn(FakePyMappingBadItems())
    with pytest.raises(TypeError):
        fn(FakePyMappingItemsNotCallable())
    with pytest.raises(TypeError):
        fn(FakePyMappingItemsWithArg())


@pytest.mark.skipif("env.GRAALPY", reason="Cannot reliably trigger GC")
@pytest.mark.parametrize("when", ["key_conversion", "value_caster_construction"])
def test_map_caster_item_life_support(when):
    # Design background: PR #6096, "Why these lifetime tests are deliberately
    # implementation-aware".
    # Clearing the dict drops its reference to the mapped value. Assert before
    # conversion resumes so a regression fails before a dangling pointer is used.
    destroyed = []

    class TrackedInt(int):
        def __del__(self):
            destroyed.append(None)

    def clear_dict():
        d.clear()
        pytest.gc_collect()
        assert not destroyed

    class ClearDictOnIndex:
        def __index__(self):
            clear_dict()
            return 1

    if when == "key_conversion":
        d = {ClearDictOnIndex(): TrackedInt(2)}
        assert m.pass_std_map_int(d) == 1502
    else:
        d = {1: TrackedInt(2)}
        assert m.load_map_with_caster_callback(d, clear_dict) == 2

    assert d == {}
    pytest.gc_collect()
    assert destroyed == [None]


@pytest.mark.parametrize(
    ("items", "expected_exception"),
    [
        (((1, 2), (3, "x"), (4, 5)), TypeError),
        (((1, 2), (3, 4, 5), (6, 7)), ValueError),
    ],
)
def test_map_caster_fully_consumes_generator_object(items, expected_exception):
    def gen_invalid():
        yield from items

    gen_obj = gen_invalid()
    with pytest.raises(expected_exception):
        m.pass_std_map_int(FakePyMappingGenObj(gen_obj))
    assert not tuple(gen_obj)


def test_sequence_caster_protocol(doc):
    from collections.abc import Sequence

    # Implements the Sequence protocol without explicitly inheriting from collections.abc.Sequence.
    class BareSequenceLike:
        def __init__(self, *args):
            self.data = tuple(args)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index]

    # Implements the Sequence protocol by reusing BareSequenceLike's implementation.
    # Additionally, inherits from collections.abc.Sequence.
    class FormalSequenceLike(BareSequenceLike, Sequence):
        pass

    # convert mode
    assert (
        doc(m.roundtrip_std_vector_int)
        == "roundtrip_std_vector_int(arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> list[int]"
    )
    assert m.roundtrip_std_vector_int([1, 2, 3]) == [1, 2, 3]
    assert m.roundtrip_std_vector_int((1, 2, 3)) == [1, 2, 3]
    assert m.roundtrip_std_vector_int(FormalSequenceLike(1, 2, 3)) == [1, 2, 3]
    assert m.roundtrip_std_vector_int(BareSequenceLike(1, 2, 3)) == [1, 2, 3]
    assert m.roundtrip_std_vector_int([]) == []
    assert m.roundtrip_std_vector_int(()) == []
    assert m.roundtrip_std_vector_int(BareSequenceLike()) == []
    # noconvert mode
    assert (
        doc(m.roundtrip_std_vector_int_noconvert)
        == "roundtrip_std_vector_int_noconvert(v: list[int]) -> list[int]"
    )
    assert m.roundtrip_std_vector_int_noconvert([1, 2, 3]) == [1, 2, 3]
    assert m.roundtrip_std_vector_int_noconvert((1, 2, 3)) == [1, 2, 3]
    assert m.roundtrip_std_vector_int_noconvert(FormalSequenceLike(1, 2, 3)) == [
        1,
        2,
        3,
    ]
    assert m.roundtrip_std_vector_int_noconvert(BareSequenceLike(1, 2, 3)) == [1, 2, 3]
    assert m.roundtrip_std_vector_int_noconvert([]) == []
    assert m.roundtrip_std_vector_int_noconvert(()) == []
    assert m.roundtrip_std_vector_int_noconvert(BareSequenceLike()) == []


def test_mapping_caster_protocol(doc):
    from collections.abc import Mapping

    # Implements the Mapping protocol without explicitly inheriting from collections.abc.Mapping.
    class BareMappingLike:
        def __init__(self, **kwargs):
            self.data = dict(kwargs)

        def __len__(self):
            return len(self.data)

        def __getitem__(self, key):
            return self.data[key]

        def __iter__(self):
            yield from self.data

    # Implements the Mapping protocol by reusing BareMappingLike's implementation.
    # Additionally, inherits from collections.abc.Mapping.
    class FormalMappingLike(BareMappingLike, Mapping):
        pass

    a1b2c3 = {"a": 1, "b": 2, "c": 3}
    # convert mode
    assert (
        doc(m.roundtrip_std_map_str_int)
        == "roundtrip_std_map_str_int(arg0: collections.abc.Mapping[str, typing.SupportsInt | typing.SupportsIndex]) -> dict[str, int]"
    )
    assert m.roundtrip_std_map_str_int(a1b2c3) == a1b2c3
    assert m.roundtrip_std_map_str_int(FormalMappingLike(**a1b2c3)) == a1b2c3
    assert m.roundtrip_std_map_str_int({}) == {}
    assert m.roundtrip_std_map_str_int(FormalMappingLike()) == {}
    with pytest.raises(TypeError):
        m.roundtrip_std_map_str_int(BareMappingLike(**a1b2c3))
    # noconvert mode
    assert (
        doc(m.roundtrip_std_map_str_int_noconvert)
        == "roundtrip_std_map_str_int_noconvert(m: dict[str, int]) -> dict[str, int]"
    )
    assert m.roundtrip_std_map_str_int_noconvert(a1b2c3) == a1b2c3
    assert m.roundtrip_std_map_str_int_noconvert({}) == {}
    with pytest.raises(TypeError):
        m.roundtrip_std_map_str_int_noconvert(FormalMappingLike(**a1b2c3))
    with pytest.raises(TypeError):
        m.roundtrip_std_map_str_int_noconvert(BareMappingLike(**a1b2c3))


def test_set_caster_protocol(doc):
    from collections.abc import Set as AbstractSet

    # Implements the Set protocol without explicitly inheriting from collections.abc.Set.
    class BareSetLike:
        def __init__(self, *args):
            self.data = set(args)

        def __len__(self):
            return len(self.data)

        def __contains__(self, item):
            return item in self.data

        def __iter__(self):
            yield from self.data

    # Implements the Set protocol by reusing BareSetLike's implementation.
    # Additionally, inherits from collections.abc.Set.
    class FormalSetLike(BareSetLike, AbstractSet):
        pass

    # convert mode
    assert (
        doc(m.roundtrip_std_set_int)
        == "roundtrip_std_set_int(arg0: collections.abc.Set[typing.SupportsInt | typing.SupportsIndex]) -> set[int]"
    )
    assert m.roundtrip_std_set_int({1, 2, 3}) == {1, 2, 3}
    assert m.roundtrip_std_set_int(FormalSetLike(1, 2, 3)) == {1, 2, 3}
    assert m.roundtrip_std_set_int(set()) == set()
    assert m.roundtrip_std_set_int(FormalSetLike()) == set()
    with pytest.raises(TypeError):
        m.roundtrip_std_set_int(BareSetLike(1, 2, 3))
    # noconvert mode
    assert (
        doc(m.roundtrip_std_set_int_noconvert)
        == "roundtrip_std_set_int_noconvert(s: set[int]) -> set[int]"
    )
    assert m.roundtrip_std_set_int_noconvert({1, 2, 3}) == {1, 2, 3}
    assert m.roundtrip_std_set_int_noconvert(set()) == set()
    with pytest.raises(TypeError):
        m.roundtrip_std_set_int_noconvert(FormalSetLike(1, 2, 3))
    with pytest.raises(TypeError):
        m.roundtrip_std_set_int_noconvert(BareSetLike(1, 2, 3))


@pytest.mark.parametrize(
    "name", ["map", "zip", "dict_keys", "dict_values", "dict_items"]
)
def test_non_iterable_user_class_named_like_builtin_iterable(name):
    obj = type(name, (), {})()
    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.pass_std_vector_int(obj)
    if name == "dict_keys":
        with pytest.raises(TypeError, match="incompatible function arguments"):
            m.pass_std_set_int(obj)


def test_issue_5558_getitem_without_len_is_not_a_sequence():
    # A map-like object with __getitem__ but no __len__ does not follow the
    # sequence protocol, so the vector overload must not probe it and the
    # exact Issue5558Derived overload must be reached.
    assert m.issue_5558_overload(m.Issue5558Derived()) == "Issue5558Derived"
    assert m.issue_5558_overload([m.Issue5558Base()]) == "vector<Issue5558Base>"

    class GetItemOnly:
        def __getitem__(self, key):
            raise KeyError(key)

    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.roundtrip_std_vector_int(GetItemOnly())

    class OldStyleSequence:
        # Old-style sequence protocol: integer __getitem__ ending in
        # IndexError, but no __len__.
        def __getitem__(self, index):
            if index in (0, 1):
                return index + 1
            raise IndexError(index)

    # std::deque/std::list only iterate, so they keep accepting this;
    # std::vector/std::array call size() and must reject it cleanly.
    assert m.roundtrip_std_deque_int(OldStyleSequence()) == [1, 2]
    assert m.roundtrip_std_list_int(OldStyleSequence()) == [1, 2]
    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.roundtrip_std_vector_int(OldStyleSequence())
    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.load_array(OldStyleSequence())

    # __len__ is a special method: an instance attribute does not count.
    instance_len = OldStyleSequence()
    instance_len.__len__ = lambda: 2
    with pytest.raises(TypeError, match="incompatible function arguments"):
        m.roundtrip_std_vector_int(instance_len)
