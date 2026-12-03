"""Per-motor POS_VEL mode on a simulated Damiao bus: each fake motor answers only the command frame
of the mode its CTRL_MODE register holds, as the firmware does, and echoes register reads/writes
the way DM_CAN.py parses them. No CAN hardware."""

import struct
from typing import Any, List, Optional

import can
import numpy as np
import pytest

from i2rt.motor_drivers import dm_driver
from i2rt.motor_drivers.dm_driver import ControlMode, DMChainCanInterface, DMSingleMotorCanInterface, MotorType

MODE_OF_OFFSET = {0x000: 1, 0x100: 2, 0x200: 3}


class FakeDamiaoBus:
    def __init__(self, modes: Optional[dict] = None, **_kwargs: Any) -> None:
        self.registers = {mid: {10: 1, 25: 0.01, 26: 0.002, 27: 40.0, 28: 0.0, 4: 10.0, 5: -10.0, 6: 30.0}
                          for mid in range(1, 8)}
        for mid, mode in (modes or {}).items():
            self.registers[mid][10] = mode
        self.enabled = dict.fromkeys(range(1, 8), False)
        self.sent: List[can.Message] = []
        self.inbox: List[can.Message] = []
        self.state = "ok"
        self.channel_info = "fake"

    def _feedback(self, mid: int) -> can.Message:
        err = 1 if self.enabled[mid] else 0
        data = [(err << 4) | mid, 0x80, 0x00, 0x80, 0x08, 0x00, 30, 30]
        return can.Message(arbitration_id=mid + 16, data=data, is_extended_id=False)

    def send(self, msg: can.Message) -> None:
        self.sent.append(msg)
        aid, d = msg.arbitration_id, bytes(msg.data)
        if aid == 0x7FF:
            mid, op, rid = d[0], d[2], d[3]
            if op == 0x55:
                fmt = "<I" if rid in dm_driver._DM_UINT_REGISTERS else "<f"
                self.registers[mid][rid] = struct.unpack(fmt, d[4:8])[0]
            fmt = "<I" if rid in dm_driver._DM_UINT_REGISTERS else "<f"
            reply = bytes([mid, 0, op, rid]) + struct.pack(fmt, self.registers[mid][rid])
            self.inbox.append(can.Message(arbitration_id=mid + 16, data=reply, is_extended_id=False))
            return
        mid, offset = aid & 0xFF, aid & 0xF00
        if d == bytes([0xFF] * 7 + [0xFC]):
            self.enabled[mid] = True
        elif d == bytes([0xFF] * 7 + [0xFD]):
            self.enabled[mid] = False
        elif MODE_OF_OFFSET.get(offset) != self.registers[mid][10]:
            return  # a frame for another mode: the motor stays silent
        self.inbox.append(self._feedback(mid))

    def recv(self, timeout: float = 0.0) -> Optional[can.Message]:
        return self.inbox.pop(0) if self.inbox else None

    def shutdown(self) -> None:
        pass

    def commands_to(self, mid: int) -> List[can.Message]:
        return [m for m in self.sent if m.arbitration_id & 0xFF == mid and m.arbitration_id != 0x7FF
                and bytes(m.data)[:7] != bytes([0xFF] * 7)]


@pytest.fixture
def bus(monkeypatch: pytest.MonkeyPatch) -> FakeDamiaoBus:
    fake = FakeDamiaoBus(modes={2: 2})  # motor 2 left in POS_VEL by an earlier session
    monkeypatch.setattr(can.interface, "Bus", lambda **_kw: fake)
    return fake


def test_pos_vel_frame_is_two_floats_on_the_0x100_id(bus: FakeDamiaoBus) -> None:
    iface = DMSingleMotorCanInterface(channel="can0")
    iface.motor_on(2, MotorType.DM4340)
    iface.set_control(2, MotorType.DM4340, 0.25, 1.5, 0, 0, 0, control_mode=ControlMode.POS_VEL)
    msg = bus.sent[-1]
    assert msg.arbitration_id == 0x102
    assert struct.unpack("<ff", bytes(msg.data)) == pytest.approx((0.25, 1.5))


def test_registers_read_write_and_mode_switch(bus: FakeDamiaoBus) -> None:
    iface = DMSingleMotorCanInterface(channel="can0")
    assert iface.read_register(1, "KP_APR") == pytest.approx(40.0)
    assert iface.write_register(1, "KP_APR", 55.0) == pytest.approx(55.0)
    iface.set_motor_control_mode(1, ControlMode.POS_VEL)
    assert bus.registers[1][10] == 2
    assert bytes(bus.sent[-1].data) == bytes([1, 0, 0x55, 10, 2, 0, 0, 0])  # DM_CAN.py switchControlMode


def chain(bus: FakeDamiaoBus) -> DMChainCanInterface:
    return DMChainCanInterface(
        [(1, MotorType.DM4340), (2, MotorType.DM4340), (7, MotorType.DM4310)],
        np.zeros(3),
        np.ones(3),
        channel="can0",
        start_thread=False,
        control_modes=[ControlMode.POS_VEL, ControlMode.POS_VEL, ControlMode.MIT],
        pos_vel_speed=[2.0, 3.0, 1.0],
        motor_registers=[{"KP_APR": 60.0}, {}, {}],
    )


def test_bring_up_puts_a_stale_pos_vel_motor_back_in_mit_and_writes_registers(bus: FakeDamiaoBus) -> None:
    chain(bus)
    assert bus.registers[2][10] == 1 and bus.registers[1][10] == 1
    assert bus.registers[1][27] == pytest.approx(60.0)
    assert not [m for m in bus.sent if m.arbitration_id == 0x7FF and m.data[0] == 7 and m.data[2] == 0x55]  # gripper: read, never written


def test_a_position_command_runs_pos_vel_and_a_limp_one_goes_back_to_mit(bus: FakeDamiaoBus) -> None:
    c = chain(bus)
    limp = [dm_driver.MotorCmd(torque=0.5, kd=1.0) for _ in range(3)]
    c._set_commands(limp)
    assert [bus.registers[m][10] for m in (1, 2, 7)] == [1, 1, 1]
    assert bus.commands_to(1)[-1].arbitration_id == 0x001

    hold = [dm_driver.MotorCmd(pos=0.3, kp=100.0, kd=2.0, torque=0.5) for _ in range(3)]
    fb = c._set_commands(hold)
    assert len(fb) == 3
    assert [bus.registers[m][10] for m in (1, 2, 7)] == [2, 2, 1]
    for mid, speed in ((1, 2.0), (2, 3.0)):
        last = bus.commands_to(mid)[-1]
        assert last.arbitration_id == 0x100 + mid
        assert struct.unpack("<ff", bytes(last.data)) == pytest.approx((0.3, speed))
    assert bus.commands_to(7)[-1].arbitration_id == 0x007  # the gripper stays MIT

    switches = sum(1 for m in bus.sent if m.arbitration_id == 0x7FF and m.data[3] == 10)
    c._set_commands(hold)
    assert sum(1 for m in bus.sent if m.arbitration_id == 0x7FF and m.data[3] == 10) == switches  # no re-write

    c._set_commands(limp)
    assert [bus.registers[m][10] for m in (1, 2, 7)] == [1, 1, 1]
    assert bus.commands_to(1)[-1].arbitration_id == 0x001


def test_an_all_mit_chain_only_reads_and_recovers_a_motor_a_crash_left_in_pos_vel(bus: FakeDamiaoBus) -> None:
    DMChainCanInterface([(1, MotorType.DM4340)], np.zeros(1), np.ones(1), channel="can0", start_thread=False)
    assert [bytes(m.data)[2] for m in bus.sent if m.arbitration_id == 0x7FF] == [0x33]  # one read, no write
    DMChainCanInterface([(2, MotorType.DM4340)], np.zeros(1), np.ones(1), channel="can0", start_thread=False)
    assert bus.registers[2][10] == 1  # motor 2 was left in POS_VEL: back in MIT


def test_a_motor_that_does_not_answer_the_mode_read_is_left_alone_when_it_runs_mit(
    bus: FakeDamiaoBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deaf(*_a: Any, **_k: Any) -> float:
        raise RuntimeError("no reply")

    monkeypatch.setattr(DMSingleMotorCanInterface, "read_register", deaf)
    DMChainCanInterface([(1, MotorType.DM4340)], np.zeros(1), np.ones(1), channel="can0", start_thread=False)
    with pytest.raises(RuntimeError, match="no reply"):
        chain(bus)
