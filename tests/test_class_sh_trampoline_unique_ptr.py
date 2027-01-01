from __future__ import annotations

import pybind11_tests.class_sh_trampoline_unique_ptr as m


class MyClass(m.Class):
    def foo(self):
        return 10 + self.get_val()

    def clone(self):
        cloned = MyClass()
        cloned.set_val(self.get_val() + 3)
        return cloned


def test_m_clone():
    obj = MyClass()
    while True:
        obj.set_val(5)
        obj = m.clone(obj)
        assert obj.get_val() == 5 + 3
        assert obj.foo() == 10 + 5 + 3
        return  # Comment out for manual leak checking (use `top` command).


def test_m_clone_and_foo():
    obj = MyClass()
    obj.set_val(7)
    while True:
        assert m.clone_and_foo(obj) == 10 + 7 + 3
        return  # Comment out for manual leak checking (use `top` command).


def test_issue_3902_mi_smart_holder():
    import gc

    class SubSmart(m.MISmartExposed):
        def ping(self):
            return self.mv + 5

    s1 = SubSmart(100)
    assert s1.ping() == 105
    assert m.mi_roundtrip_uqp_base(s1) is s1
    assert m.mi_roundtrip_uqp_grand(s1) is s1
    assert m.mi_roundtrip_uqp_alias(s1) is s1

    s_uqp = SubSmart(300, True)
    assert s_uqp.mv == 300
    assert s_uqp.ping() == 305
    assert m.mi_roundtrip_uqp_alias(s_uqp) is s_uqp

    before_cdel = m.mi_custom_deleter_calls()
    s_cdel = SubSmart(400, 1)
    assert s_cdel.mv == 400
    assert s_cdel.ping() == 405
    del s_cdel
    gc.collect()
    assert m.mi_custom_deleter_calls() == before_cdel + 1

    s_shd = SubSmart("shd", 500)
    assert s_shd.mv == 500
    assert s_shd.ping() == 505
