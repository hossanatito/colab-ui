import pytest

from colab_bridge.runtime.state import TRANSITIONS, InvalidTransition, RuntimeState, StateMachine

S = RuntimeState


def test_happy_path_and_listener():
    sm = StateMachine()
    seen = []
    sm.subscribe(lambda ch: seen.append((ch.old, ch.new)))
    for st in (S.PROVISIONING, S.INSTALLING, S.PULLING, S.READY, S.STOPPING, S.DISCONNECTED):
        sm.to(st)
    assert seen[0] == (S.DISCONNECTED, S.PROVISIONING)
    assert sm.state == S.DISCONNECTED


@pytest.mark.parametrize("bad", [(S.DISCONNECTED, S.READY), (S.STOPPING, S.READY), (S.QUEUED, S.READY)])
def test_invalid_transitions(bad):
    sm = StateMachine(state=bad[0])
    with pytest.raises(InvalidTransition):
        sm.to(bad[1])


def test_every_state_can_eventually_disconnect():
    for state in RuntimeState:
        reachable, frontier = {state}, [state]
        while frontier:
            for nxt in TRANSITIONS[frontier.pop()]:
                if nxt not in reachable:
                    reachable.add(nxt)
                    frontier.append(nxt)
        assert S.DISCONNECTED in reachable or state == S.DISCONNECTED, state


def test_billable_states():
    assert S.READY.has_runtime and S.PULLING.has_runtime
    assert not S.DISCONNECTED.has_runtime and not S.QUEUED.has_runtime


def test_broken_listener_does_not_break_machine():
    sm = StateMachine()
    sm.subscribe(lambda ch: 1 / 0)
    sm.to(S.PROVISIONING)
    assert sm.state == S.PROVISIONING
