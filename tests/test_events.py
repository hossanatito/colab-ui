from colab_bridge.events import EventBus


async def test_topic_filtering_and_drop_oldest():
    bus = EventBus(maxsize=2)
    with bus.subscribe("state") as only_state, bus.subscribe() as everything:
        bus.publish("toast", text="hi")
        for i in range(3):
            bus.publish("state", n=i)
        assert [e.data["n"] for e in only_state.drain()] == [1, 2]  # oldest dropped
        assert len(everything.drain()) == 2
    assert bus._subs == []
