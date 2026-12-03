import logging
import os
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import can
import numpy as np

from i2rt.motor_drivers.can_interface import CanInterface
from i2rt.motor_drivers.utils import (
    FeedbackFrameInfo,
    MotorErrorCode,
    MotorInfo,
    MotorType,
    ReceiveMode,
    float_to_uint,
    uint_to_float,
)
from i2rt.utils.encoder_manager import EncoderConfig, PassiveJointEncoder
from i2rt.utils.utils import RateRecorder

log_level = os.getenv("LOGLEVEL", "ERROR").upper()

# if no log_level is set, set it to WARNING
logging.basicConfig(level=log_level)

logger = logging.getLogger(__name__)

# set control frequence
CONTROL_FREQ = 250
CONTROL_PERIOD = 1.0 / CONTROL_FREQ  # 4 ms

EXPECTED_CONTROL_PERIOD = 0.007
REPORT_INTERVAL = 30.0


class ControlMode:
    MIT = "MIT"
    POS_VEL = "POS_VEL"
    VEL = "VEL"

    @classmethod
    def get_id_offset(cls, control_mode: str) -> int:
        if control_mode == cls.MIT:
            return 0x000
        elif control_mode == cls.POS_VEL:
            return 0x100
        elif control_mode == cls.VEL:
            return 0x200
        else:
            raise ValueError(f"Control mode '{control_mode}' not recognized.")

    @classmethod
    def register_value(cls, control_mode: str) -> int:
        """The motor's CTRL_MODE register value (Damiao DM_CAN.py ``Control_Type``)."""
        values = {cls.MIT: 1, cls.POS_VEL: 2, cls.VEL: 3}
        if control_mode not in values:
            raise ValueError(f"Control mode '{control_mode}' not recognized.")
        return values[control_mode]


# Damiao register IDs (DM_CAN.py ``DM_variable``) this driver reads or writes. A write lands in RAM
# and is lost at power-off unless saved to flash (0xAA); nothing here saves.
DM_REGISTERS = {
    "ACC": 4,
    "DEC": 5,
    "MAX_SPD": 6,
    "CTRL_MODE": 10,
    "KP_ASR": 25,  # speed loop (POS_VEL's inner loop)
    "KI_ASR": 26,
    "KP_APR": 27,  # position loop
    "KI_APR": 28,
}
# Registers carried as uint32; every other one is float32 (DM_CAN.py ``is_in_ranges``).
_DM_UINT_REGISTERS = frozenset([*range(7, 11), *range(13, 17), 35, 36])
_REG_READ, _REG_WRITE = 0x33, 0x55


######### for passive encoder #########
@dataclass
class PassiveEncoderInfo:
    """The encoder report."""

    id: int
    """The device number, uint8."""
    position: float
    """Position, in radian (encoder) or axis [-1, 1] center 0 (joystick analog)."""
    velocity: float
    """Velocity, in radian/s."""
    io_inputs: List[bool]
    """The discrete inputs, list of boolean."""


class PassiveEncoderReader:
    def __init__(
        self,
        can_interface: CanInterface,
        receive_mode: ReceiveMode = ReceiveMode.plus_one,
        range_rad: float = 0.7,
        encoder_config: EncoderConfig = None,  # type: ignore
    ):
        if encoder_config is None:
            encoder_config = EncoderConfig(adc_freq=255, report_freq=0, firmware=">=2.2.12")
        self.can_interface = can_interface
        # assert self.can_interface.use_buffered_reader, "Passive encoder reader must use buffered reader"
        self.range_rad = range_rad
        self.receive_mode = receive_mode
        # check the encoder config, the report frequency must be set to 0 for passive mode
        # Keep the validate_encoders result so callers can read per-encoder
        # firmware versions without re-probing the CAN bus (ROB-1311).
        self.encoder_info: Dict[int, Dict[str, Any]] = PassiveJointEncoder.validate_encoders(
            self.can_interface.channel, encoder_config
        )

    def read_encoder(self, encoder_id: int) -> PassiveEncoderInfo:
        # this encoder's trigger message is 0x02
        data = [0xFF, 0x02]
        message = self.can_interface._send_message_get_response(
            encoder_id, encoder_id, data, expected_id=self.receive_mode.get_receive_id(0x50E), max_retry=15
        )
        pos, vel, button_state = self._parse_encoder_message(message)
        pos_range = [-self.range_rad, self.range_rad]
        pos = np.clip(pos, pos_range[0], pos_range[1])
        # normalize pos to 1 - 0
        delta = np.abs(0.0 - pos)
        pos = delta / self.range_rad
        result = PassiveEncoderInfo(id=encoder_id, position=pos, velocity=vel, io_inputs=button_state)
        return result

    def _parse_encoder_message(self, message: can.Message) -> PassiveEncoderInfo:
        # Standard format
        struct_format = "!B h h B"
        _device_id, position, velocity, digital_inputs = struct.unpack(struct_format, message.data)

        # Convert position and velocity to radians
        position_rad = position * 2 * np.pi / 4096
        velocity_rad = velocity * 2 * np.pi / 4096
        button_state = [digital_inputs % 2, digital_inputs // 2]

        return position_rad, velocity_rad, button_state


class EncoderChain:
    def __init__(self, encoder_ids: List[int], encoder_interface: PassiveEncoderReader):
        self.encoder_ids = encoder_ids
        self.encoder_interface = encoder_interface

    def read_states(self) -> List[PassiveEncoderInfo]:
        return [self.encoder_interface.read_encoder(encoder_id) for encoder_id in self.encoder_ids]


class DMSingleMotorCanInterface(CanInterface):
    """Class for CAN interface with a single motor."""

    def __init__(
        self,
        control_mode: str = ControlMode.MIT,
        channel: str = "PCAN_USBBUS1",
        bustype: str = "socketcan",
        bitrate: int = 1000000,
        receive_mode: ReceiveMode = ReceiveMode.p16,
        name: str = "default_can_DM_interface",
        use_buffered_reader: bool = False,
    ):
        super().__init__(
            channel, bustype, bitrate, receive_mode=receive_mode, name=name, use_buffered_reader=use_buffered_reader
        )
        self.control_mode = control_mode
        self.cmd_idoffset = ControlMode.get_id_offset(self.control_mode)
        self.receive_mode = receive_mode

    def _get_frame_id(self, motor_id: int) -> int:
        """Calculate the Control Frame ID for a given motor."""
        return self.cmd_idoffset + motor_id

    def motor_on(self, motor_id: int, motor_type: str) -> None:
        """Turn on the motor.

        Args:
            motor_id (int): The ID of the motor to turn on.
        """
        current_level = logging.getLogger().getEffectiveLevel()
        logging.getLogger().setLevel(logging.ERROR)

        id = motor_id  # self._get_frame_id(motor_id)
        data = [0xFF] * 7 + [0xFC]

        # Enable is uniquely boot-sensitive: a motor powered moments before
        # launch can stay silent for >100 ms while its firmware comes up, and
        # the default 5 tries (~55 ms) then kill the whole bring-up. ~40 tries
        # spans ~0.4 s, which rides out DM43xx boot without masking real
        # wiring faults (those fail for seconds, not milliseconds).
        message = self._send_message_get_response(id, motor_id, data, max_retry=40)

        # dummy motor type just check motor status
        motor_info = self.parse_recv_message(message, MotorType.DM4310, ignore_error=True)
        if int(motor_info.error_code, 16) != MotorErrorCode.normal:
            while int(motor_info.error_code, 16) != MotorErrorCode.normal:
                logger.info(f"motor {motor_id} error: {motor_info.error_message}")
                self.clean_error(motor_id=motor_id)
                self.try_receive_message()
                logger.info(f"motor {motor_id} error cleaned")
                # enable again

                message = self._send_message_get_response(id, motor_id, data)
                motor_info = self.parse_recv_message(message, motor_type, ignore_error=True)
        else:
            logger.info(f"motor {motor_id} is already on")
        logging.getLogger().setLevel(current_level)
        motor_info = self.parse_recv_message(message, motor_type)
        return motor_info

    def clean_error(self, motor_id: int) -> None:
        # self.try_receive_message()
        id = motor_id  # self._get_frame_id(motor_id)
        data = [0xFF] * 7 + [0xFB]
        logger.info("clear error")
        message = can.Message(arbitration_id=motor_id, data=data, is_extended_id=False)
        for _ in range(3):
            try:
                self.bus.send(message)
            except Exception as e:
                logger.warning(e)
                logger.warning(
                    "\033[91m" + "CAN Error: Failed to communicate with motor over can bus. Retrying..." + "\033[0m"
                )
        # message = self._send_message_get_response(id, data)

    def motor_off(self, motor_id: int) -> None:
        """Turn off the motor.

        Args:
            motor_id (int): The ID of the motor to turn off.
        """
        id = self._get_frame_id(motor_id)
        data = [0xFF] * 7 + [0xFD]
        message = self._send_message_get_response(id, motor_id, data)

    def save_zero_position(self, motor_id: int) -> None:
        """Save the current position as zero position.

        Args:
            motor_id (int): The ID of the motor to save zero position.
        """
        id = self._get_frame_id(motor_id)
        data = [0xFF] * 7 + [0xFE]
        try:
            message = self._send_message_get_response(id, motor_id, data, 2)
        except AssertionError:
            pass
        # check if set zero position success
        current_state = self.set_control(id, MotorType.DM4310, 0, 0, 0, 0, 0)
        diff = abs(current_state.position)
        if diff < 0.01:
            logger.info(f"motor {motor_id} set zero position success, current position: {current_state.position}")
        # message = self._receive_message(timeout=0.5)

    def set_control(
        self,
        motor_id: int,
        motor_type: str,
        pos: float,
        vel: float,
        kp: float,
        kd: float,
        torque: float,
        control_mode: Optional[str] = None,
    ) -> FeedbackFrameInfo:
        """Set the control of the motor and return its status.

        Args:
            motor_id (int): The ID of the motor. Check GUI for the CAN ID.
            motor_type (str): The type of the motor. Check MotorType class for available motor types.
            pos (float): The target position value.
            vel (float): The target velocity value.
            kp (float): The proportional gain value.
            kd (float): The derivative gain value.
            torque (float): The target torque value.
            control_mode (str, optional): The frame to send, overriding the interface's mode. The
                motor obeys only the frame of the mode its CTRL_MODE register is in
                (``set_motor_control_mode``). POS_VEL sends ``pos`` and ``vel`` as the speed limit
                (rad/s, positive); kp, kd and torque have no place in its frame.

        Returns:
            FeedbackFrameInfo: The current state of the motor, including motor id, error code, position, velocity, torque, temperature.
        """
        mode = self.control_mode if control_mode is None else control_mode
        frame_id = ControlMode.get_id_offset(mode) + motor_id
        # Prepare the CAN message
        data = bytearray(8)
        if mode == ControlMode.MIT:
            const = MotorType.get_motor_constants(motor_type)

            pos_tmp = float_to_uint(pos, const.POSITION_MIN, const.POSITION_MAX, 16)
            vel_tmp = float_to_uint(vel, const.VELOCITY_MIN, const.VELOCITY_MAX, 12)
            kp_tmp = float_to_uint(kp, const.KP_MIN, const.KP_MAX, 12)
            kd_tmp = float_to_uint(kd, const.KD_MIN, const.KD_MAX, 12)
            tor_tmp = float_to_uint(torque, const.TORQUE_MIN, const.TORQUE_MAX, 12)

            # "& 0xFF" (bitwise AND with 0xFF) is used to ensure that only the lowest 8 bits (one byte) of a value are kept,
            # and any higher bits are discarded.
            data[0] = (pos_tmp >> 8) & 0xFF
            data[1] = pos_tmp & 0xFF
            data[2] = (vel_tmp >> 4) & 0xFF
            data[3] = ((vel_tmp & 0xF) << 4) | (kp_tmp >> 8)
            data[4] = kp_tmp & 0xFF
            data[5] = (kd_tmp >> 4) & 0xFF
            data[6] = ((kd_tmp & 0xF) << 4) | (tor_tmp >> 8)
            data[7] = tor_tmp & 0xFF
        elif mode == ControlMode.POS_VEL:
            # DM_CAN.py control_Pos_Vel: float32 target (rad), float32 speed limit (rad/s)
            data[0:8] = struct.pack("<ff", pos, vel)
        elif mode == ControlMode.VEL:
            # system will only response to vel command
            can_data = struct.pack("<f", vel)
            data[0:4] = can_data[0:4]

        # Send the CAN message
        message = self._send_message_get_response(frame_id, motor_id, data, max_retry=15)

        # Parse the received message to extract motor information
        motor_info = self.parse_recv_message(message, motor_type)
        return motor_info

    def _register_request(self, motor_id: int, op: int, name: str, payload: bytes = bytes(4)) -> float:
        """Send a register read (0x33) or write (0x55) to 0x7FF and return the value the motor
        echoes back, which for a write is what it now holds."""
        if name not in DM_REGISTERS:
            raise ValueError(f"register {name!r} not in DM_REGISTERS")
        rid = DM_REGISTERS[name]
        data = [motor_id & 0xFF, (motor_id >> 8) & 0xFF, op, rid, *payload]
        message = can.Message(arbitration_id=0x7FF, data=data, is_extended_id=False)
        expected_id = self.receive_mode.get_receive_id(motor_id)
        for _ in range(3):
            self.bus.send(message)
            deadline = time.time() + 0.05
            while time.time() < deadline:
                r = self.try_receive_message(motor_id, timeout=0.005)
                # Feedback frames share the reply's ID: match the echoed op and register too.
                if (
                    r is not None
                    and r.arbitration_id == expected_id
                    and len(r.data) == 8
                    and r.data[0] == motor_id & 0xFF
                    and r.data[2] == op
                    and r.data[3] == rid
                ):
                    fmt = "<I" if rid in _DM_UINT_REGISTERS else "<f"
                    return struct.unpack(fmt, bytes(r.data[4:8]))[0]
        raise RuntimeError(f"motor {motor_id} on {self.name}: no reply to register {name} ({hex(op)})")

    def read_register(self, motor_id: int, name: str) -> float:
        """The value of register ``name`` (``DM_REGISTERS``) on the motor."""
        return self._register_request(motor_id, _REG_READ, name)

    def write_register(self, motor_id: int, name: str, value: float) -> float:
        """Write register ``name`` in the motor's RAM (lost at power-off) and return what it holds."""
        rid = DM_REGISTERS.get(name)
        payload = struct.pack("<I", int(value)) if rid in _DM_UINT_REGISTERS else struct.pack("<f", float(value))
        return self._register_request(motor_id, _REG_WRITE, name, payload)

    def set_motor_control_mode(self, motor_id: int, control_mode: str) -> None:
        """Switch the motor's CTRL_MODE register (RAM only: it powers up in its saved mode). Raises
        if the motor does not confirm, since its frames are ignored in any other mode."""
        want = ControlMode.register_value(control_mode)
        got = self.write_register(motor_id, "CTRL_MODE", want)
        if int(got) != want:
            raise RuntimeError(f"motor {motor_id} on {self.name}: CTRL_MODE is {got} after writing {want}")

    def parse_recv_message(
        self, message: can.Message, motor_type: str, ignore_error: bool = False
    ) -> FeedbackFrameInfo:
        """Parse the received message to extract motor information.

        Args:
            message (can.Message): The received message.

        Returns:
            FeedbackFrameInfo: The current state of the motor.
        """
        data = message.data
        error_int = (data[0] & 0xF0) >> 4  # TODO: error code seems incorrect, double check

        # convert error into hex
        error_hex = hex(error_int)
        error_message = MotorErrorCode.get_error_message(error_int)

        motor_id_of_this_response = self.receive_mode.to_motor_id(message.arbitration_id)
        if error_hex != "0x1":
            logger.warning(
                f"motor id: {motor_id_of_this_response}, error: {error_message} at {self.name} and channel {self.bus.channel_info}"
            )
            if not ignore_error:
                logger.error(
                    f"motor id: {motor_id_of_this_response}, error: {error_message} at {self.name} and channel {self.bus.channel_info}"
                )
                raise RuntimeError(
                    f"Motor error detected: motor id: {motor_id_of_this_response}, error: {error_message}"
                )
        p_int = (data[1] << 8) | data[2]
        v_int = (data[3] << 4) | (data[4] >> 4)
        t_int = ((data[4] & 0xF) << 8) | data[5]
        temporature_mos = data[6]
        temperature_rotor = data[7]

        const = MotorType.get_motor_constants(motor_type)
        position = uint_to_float(p_int, const.POSITION_MIN, const.POSITION_MAX, 16)
        velocity = uint_to_float(v_int, const.VELOCITY_MIN, const.VELOCITY_MAX, 12)
        torque = uint_to_float(t_int, const.TORQUE_MIN, const.TORQUE_MAX, 12)
        temperature_mos = float(temporature_mos)
        temperature_rotor = float(temperature_rotor)

        return FeedbackFrameInfo(
            id=motor_id_of_this_response,
            error_code=error_hex,
            error_message=error_message,
            position=position,
            velocity=velocity,
            torque=torque,
            temperature_mos=temperature_mos,
            temperature_rotor=temperature_rotor,
        )


@dataclass
class MotorCmd:
    type: str = "pos_vel_torque"
    pos: float = 0.0
    vel: float = 0.0
    torque: float = 0.0
    kp: float = 0.0
    kd: float = 0.0


class MotorChain(Protocol):
    """Class for CAN interface with multiple motors."""

    def __len__(self) -> int:
        """Get the number of motors in the chain."""
        raise NotImplementedError

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> List[MotorInfo]:
        """Set commands to the motors in the chain."""
        raise NotImplementedError


class DMChainCanInterface(MotorChain):
    def __init__(
        self,
        motor_list: List[Tuple[int, str]],
        motor_offset: np.ndarray,
        motor_direction: np.ndarray,
        channel: str = "PCAN_USBBUS1",
        bitrate: int = 1000000,
        start_thread: bool = True,  # If true, will start the internal motor reading loop
        motor_chain_name: str = "default_motor_chain",
        receive_mode: ReceiveMode = ReceiveMode.p16,
        control_mode: ControlMode = ControlMode.MIT,
        get_same_bus_device_driver: Optional[Callable] = None,
        use_buffered_reader: bool = False,  # buffered reader is not very stable, the latest encoder fix allows us to use the non-buffered reader
        report_interval: float = REPORT_INTERVAL,
        control_freq: float = CONTROL_FREQ,  # Control loop frequency (Hz), used for the CAN bandwidth check
        enable_auto_recovery: bool = False,  # if True, try to clean+re-enable errored motors in the control loop instead of failing fast
        control_modes: Optional[List[str]] = None,  # per motor: the mode a command with kp > 0 runs in; None = all MIT
        pos_vel_speed: Optional[List[float]] = None,  # per motor: POS_VEL speed limit, rad/s
        motor_registers: Optional[List[Dict[str, float]]] = None,  # per motor: DM_REGISTERS written to RAM at bring-up
    ):
        assert not use_buffered_reader, (
            "buffered reader is not very stable, the latest encoder fix allows us to use the non-buffered reader"
        )
        assert len(motor_list) > 0
        assert len(motor_list) == len(motor_offset) == len(motor_direction), (
            f"len{len(motor_list)}, len{len(motor_offset)}, len{len(motor_direction)}"
        )
        motor_ids = [motor_id for motor_id, _ in motor_list]
        assert motor_ids == sorted(set(motor_ids)), (
            f"motor_list IDs must be strictly ascending (unique), got {motor_ids}"
        )
        self.motor_list = motor_list
        # float dtype so a homing routine can write a radian zero offset (see set_zero_position)
        self.motor_offset = np.array(motor_offset, dtype=float)
        self.motor_direction = np.array(motor_direction)
        self.channel = channel
        # Read live each control-loop iteration; must be set before _motor_on()/start_thread() since
        # some callers (e.g. _get_gripper_only_robot) start the thread inside this constructor.
        self.enable_auto_recovery = enable_auto_recovery
        n_motors = len(motor_list)
        self.control_modes = [ControlMode.MIT] * n_motors if control_modes is None else list(control_modes)
        assert len(self.control_modes) == n_motors, f"control_modes needs {n_motors} entries, got {self.control_modes}"
        assert all(m in (ControlMode.MIT, ControlMode.POS_VEL) for m in self.control_modes), self.control_modes
        self.pos_vel_speed = np.ones(n_motors) if pos_vel_speed is None else np.asarray(pos_vel_speed, dtype=float)
        assert self.pos_vel_speed.shape == (n_motors,) and np.all(self.pos_vel_speed > 0), self.pos_vel_speed
        self.motor_registers = [{} for _ in range(n_motors)] if motor_registers is None else list(motor_registers)
        assert len(self.motor_registers) == n_motors
        assert all(k in DM_REGISTERS and k != "CTRL_MODE" for r in self.motor_registers for k in r), self.motor_registers
        # The mode each motor is in, as this chain left it: every one starts in MIT (_prepare_motor_modes).
        self._active_modes = [ControlMode.MIT] * n_motors
        logger.info(f"Channel: {channel}, Bitrate: {bitrate}")
        if "can" in channel:
            self.motor_interface = DMSingleMotorCanInterface(
                channel=channel,
                bustype="socketcan",
                receive_mode=receive_mode,
                name=motor_chain_name,
                control_mode=control_mode,
                use_buffered_reader=use_buffered_reader,
            )
        else:
            self.motor_interface = DMSingleMotorCanInterface(
                channel=channel,
                bitrate=bitrate,
                name=motor_chain_name,
                use_buffered_reader=use_buffered_reader,
            )
        # CAN bus bandwidth check with 1.1x safety factor
        CAN_FRAME_BITS = 130  # approximate bits per CAN 2.0A frame including overhead
        frames_per_cycle = len(motor_list) * 2  # send + receive per motor
        bits_per_second = frames_per_cycle * CAN_FRAME_BITS * control_freq
        max_bits_per_second = bitrate / 1.1
        if bits_per_second > max_bits_per_second:
            max_safe_freq = max_bits_per_second / (frames_per_cycle * CAN_FRAME_BITS)
            logger.warning(
                f"CAN bus bandwidth exceeded: {bits_per_second:.0f} bps > {max_bits_per_second:.0f} bps "
                f"(bitrate={bitrate}, motors={len(motor_list)}, freq={control_freq}Hz). "
                f"Max safe frequency: {max_safe_freq:.0f} Hz"
            )

        self.state = None
        self.state_lock = threading.Lock()
        # I11 (ann-yam): a monotonic counter and CLOCK_MONOTONIC stamp of real CAN feedback
        # rounds. Bumped exactly once per control-loop round that returns fresh motor
        # feedback, so a consumer can tell a genuinely new CAN frame from a cached re-read
        # (read_states()/set_commands() re-stamp every cached read with time.time()).
        self._feedback_seq = 0
        self._feedback_t_ns = 0
        self._report_interval = report_interval
        self._rate_recorder = RateRecorder(name=self, report_interval=report_interval)
        # I8 (ann-yam): the control thread is paced to control_freq instead of running as fast as
        # the bus answers, so its period is regular and an integer fraction of a camera frame.
        self.control_period = (1.0 / float(control_freq)) if control_freq and control_freq > 0 else 0.0
        self._next_slot = None

        self.same_bus_device_states = None
        self.same_bus_device_lock = threading.Lock()

        with self.same_bus_device_lock:
            if get_same_bus_device_driver is not None:
                self.same_bus_device_driver = get_same_bus_device_driver(self.motor_interface)
            else:
                self.same_bus_device_driver = None

            if self.same_bus_device_driver is not None:
                drained = self.motor_interface._drain_bus(timeout_s=0.2)
                if drained:
                    logger.info(f"Drained {drained} stale frames before motor bring-up")

            self.absolute_positions = None
            self._prepare_motor_modes()
            self._motor_on()
        starting_command = []
        for motor_state in self.state:
            starting_command.append(MotorCmd(torque=motor_state.torque))
        logger.info(f"Initializing motorchain with starting command: {starting_command}")
        self.commands = starting_command
        self.command_lock = threading.RLock()

        self.start_thread_flag = False
        if start_thread:
            self.start_thread()

    @property
    def comm_freq(self) -> float:
        return self._rate_recorder.last_rate

    def __repr__(self) -> str:
        return f"DMChainCanInterface(channel={self.channel})"

    def _update_absolute_positions(self, motor_feedback: List[MotorInfo]) -> None:
        init_mode = False
        if self.absolute_positions is None:
            self.absolute_positions = np.zeros(len(self.motor_list))
            init_mode = True

        for idx, motor_info in enumerate(self.motor_list):
            _motor_id, motor_type = motor_info
            const = MotorType.get_motor_constants(motor_type)
            position_min = const.POSITION_MIN
            position_max = const.POSITION_MAX
            position_range = position_max - position_min

            # Current position from feedback
            current_position = motor_feedback[idx].position

            # Previous absolute position
            previous_position = self.absolute_positions[idx]

            # Handle wrap-around
            delta_position = current_position - (previous_position % position_range)
            if delta_position > position_range / 2:  # Wrap backward
                delta_position -= position_range
            elif delta_position < -position_range / 2:  # Wrap forward
                delta_position += position_range

            if init_mode:
                self.absolute_positions[idx] = current_position
            else:
                self.absolute_positions[idx] += delta_position

    def __len__(self):
        return len(self.motor_list)

    def _joint_position_real_to_sim(self, joint_position_real: float) -> float:
        return (joint_position_real - self.motor_offset) * self.motor_direction

    def _joint_position_real_to_sim_idx(self, joint_position_real: float, idx: int) -> float:
        return (joint_position_real - self.motor_offset[idx]) * self.motor_direction[idx]

    def _joint_position_sim_to_real_idx(self, joint_position_sim: float, idx: int) -> float:
        return joint_position_sim * self.motor_direction[idx] + self.motor_offset[idx]

    def _prepare_motor_modes(self) -> None:
        """Before enabling: put every motor back in MIT (a crashed POS_VEL session leaves one deaf to
        MIT frames, holding its last target, until power-off), write the requested registers and log
        the POS_VEL gains the motors hold. A motor that only ever runs MIT is only read, and one that
        does not answer the read (older firmware) is left as it was, as before this check existed."""
        for idx, (motor_id, _) in enumerate(self.motor_list):
            mit_only = self.control_modes[idx] == ControlMode.MIT and not self.motor_registers[idx]
            try:
                mode = int(self.motor_interface.read_register(motor_id, "CTRL_MODE"))
            except RuntimeError:
                if not mit_only:
                    raise
                logger.warning(f"motor {motor_id} did not answer a CTRL_MODE read; assuming MIT")
                continue
            if mode != ControlMode.register_value(ControlMode.MIT):
                logger.warning(f"motor {motor_id} was left in CTRL_MODE {mode}: disabling it and switching to MIT")
                self.motor_interface.motor_off(motor_id)
                self.motor_interface.set_motor_control_mode(motor_id, ControlMode.MIT)
            for name, value in self.motor_registers[idx].items():
                held = self.motor_interface.write_register(motor_id, name, value)
                logger.info(f"motor {motor_id}: {name} = {held} (asked {value})")
            if self.control_modes[idx] == ControlMode.POS_VEL:
                regs = {n: self.motor_interface.read_register(motor_id, n) for n in DM_REGISTERS if n != "CTRL_MODE"}
                logger.info(f"motor {motor_id} POS_VEL, speed limit {self.pos_vel_speed[idx]} rad/s, registers {regs}")
        self.motor_interface._drain_bus(timeout_s=0.02)

    def _motor_on(self) -> None:
        motor_feedback = []
        self.motor_interface._drain_bus(timeout_s=0.05)
        for motor_id, motor_type in self.motor_list:
            logger.info(f"Turning on motor_id: {motor_id}, motor_type: {motor_type}")
            time.sleep(0.003)
            motor_feedback.append(self.motor_interface.motor_on(motor_id, motor_type))
        self._update_absolute_positions(motor_feedback)
        self.state = motor_feedback
        self.running = True

    def start_thread(self) -> None:
        if self.start_thread_flag:
            return
        logger.info("starting separate thread for control loop")
        thread = threading.Thread(target=self._set_torques_and_update_state, name=f"dm-can-{self.channel}", daemon=True)
        thread.start()
        self._control_thread = thread
        self.start_thread_flag = True
        time.sleep(0.1)
        while self.state is None:
            time.sleep(0.1)
            logger.info("waiting for the first state")

    def _set_torques_and_update_state(self) -> None:
        """
        Control loop for updating motor torques and states at a fixed frequency.
        If step_time > EXPECTED_CONTROL_PERIODs, it will report the number of step_time > EXPECTED_CONTROL_PERIODs and mean step_time every REPORT_INTERVAL seconds.
        """
        last_step_time = time.time()
        step_time_exceed_count = 0
        step_time_sum = 0.0
        step_time_count = 0
        max_step_time = 0.0
        report_start_time = time.time()
        with self._rate_recorder:
            while self.running:
                try:
                    curr_time = time.time()
                    step_time = curr_time - last_step_time
                    last_step_time = curr_time

                    # Statistics
                    step_time_sum += step_time
                    step_time_count += 1
                    max_step_time = max(max_step_time, step_time)
                    if step_time > EXPECTED_CONTROL_PERIOD:
                        step_time_exceed_count += 1

                    # If step_time > EXPECTED_CONTROL_PERIOD, report every report_interval seconds
                    if step_time_exceed_count > 0 and curr_time - report_start_time >= self._report_interval:
                        mean_step_time = step_time_sum / step_time_count if step_time_count > 0 else 0.0
                        # Periodic (every _report_interval): DEBUG.
                        logger.debug(
                            f"[{self} {self._report_interval}s Report] step_time > {EXPECTED_CONTROL_PERIOD}s: {step_time_exceed_count} times, mean step_time: {mean_step_time:.6f} s, max step_time: {max_step_time:.6f} s"
                        )
                        step_time_exceed_count = 0
                        step_time_sum = 0.0
                        step_time_count = 0
                        max_step_time = 0.0
                        report_start_time = curr_time

                    # Update state. Snapshot the command list under the lock and run the
                    # (multi-millisecond) CAN transaction outside it: set_commands() swaps
                    # the whole list atomically, so a snapshot is consistent, and callers
                    # of set_commands()/read_states() no longer stall behind the bus.
                    with self.command_lock:
                        commands = self.commands
                    try:
                        motor_feedback = self._set_commands(commands)
                    except RuntimeError as e:
                        if self.enable_auto_recovery and "Motor error detected" in str(e):
                            logger.warning(f"Motor error in control loop, attempting recovery: {e}")
                            if self._try_recover_motors():
                                logger.warning("Motor recovery successful, continuing control loop")
                                continue
                            self.running = False
                            raise
                        raise

                    errors = np.array([motor_feedback[i].error_code != "0x1" for i in range(len(motor_feedback))])
                    if np.any(errors):
                        if self.enable_auto_recovery:
                            logger.warning(f"Motor errors detected in feedback: {errors}, attempting recovery")
                            if self._try_recover_motors(motor_feedback):
                                logger.warning("Motor recovery successful, continuing control loop")
                                continue
                        self.running = False
                        logger.error(f"motor errors: {errors}")
                        raise Exception(f"motor errors detected: {errors}, stopping control loop")

                    with self.state_lock:
                        self.state = motor_feedback
                        self._update_absolute_positions(motor_feedback)
                        # I11 (ann-yam): this round really returned fresh CAN feedback; bump
                        # the monotonic sequence under the same lock so a consumer that sees a
                        # new sequence number has also seen the state it belongs to.
                        self._feedback_seq += 1
                        self._feedback_t_ns = time.monotonic_ns()
                    if self.same_bus_device_driver is not None:
                        # Step-2 experiment (2026-09-09): no fixed 1 ms nap before the
                        # same-bus teaching-handle read -- it was ~24 % of the 4.17 ms slot
                        # and pushed the leader CAN round to ~8.7 ms (115 Hz).
                        with self.same_bus_device_lock:
                            # assume the same bus device is a passive input device (no commands to send) for now.
                            self.same_bus_device_states = self.same_bus_device_driver.read_states()
                    self._rate_recorder.track()
                    self._pace()  # I8: hold the period (and yield the GIL) instead of a fixed 0.5 ms nap
                except Exception as e:
                    logger.error(f"DM Error in control loop: {e}")
                    self.running = False
                    raise e

    def _pace(self) -> None:
        """Hold the control thread to ``control_freq`` (I8, ann-yam): sleep to 0.4 ms before the
        next slot and spin the rest; after an overrun of more than one period resync to now
        instead of bursting to catch up. ``control_freq <= 0`` keeps the old free-running loop
        with its 0.5 ms GIL yield."""
        if self.control_period <= 0.0:
            time.sleep(0.0005)
            return
        now = time.perf_counter()
        if self._next_slot is None:
            self._next_slot = now + self.control_period
        elif now - self._next_slot > self.control_period:
            # Already past the slot: resync to now, as the docstring says. Adding a period on
            # top of `now` made every late round cost its work PLUS a period -- on the SZ rig
            # at a 4.17 ms target, 43 % of rounds came out ~8.7 ms apart instead of ~4.5 ms.
            self._next_slot = now
        else:
            self._next_slot += self.control_period
        rem = self._next_slot - now
        if rem > 0.0006:
            time.sleep(rem - 0.0004)
        else:
            time.sleep(0.0002)  # no slack left: still let other threads take the locks
        while time.perf_counter() < self._next_slot:
            pass

    def _try_recover_motors(self, motor_feedback: Optional[List[MotorInfo]] = None, max_retries: int = 3) -> bool:
        """Attempt to recover motors that report errors.

        For each motor with an error, clean the error and re-enable.
        Returns True if ALL motors recovered successfully, False otherwise.
        """
        for attempt in range(max_retries):
            # Determine which motors need recovery
            if motor_feedback is not None:
                error_indices = [i for i, fb in enumerate(motor_feedback) if fb.error_code != "0x1"]
            else:
                error_indices = list(range(len(self.motor_list)))

            if not error_indices:
                return True

            for idx in error_indices:
                motor_id, motor_type = self.motor_list[idx]
                logger.warning(f"Recovering motor {motor_id} ({motor_type}), attempt {attempt + 1}/{max_retries}")
                self.motor_interface.clean_error(motor_id)
                time.sleep(0.003)
                self.motor_interface.try_receive_message(timeout=0.002)
                try:
                    self.motor_interface.motor_on(motor_id, motor_type)
                except Exception as e:
                    logger.warning(f"Motor {motor_id} re-enable failed: {e}")
                    continue

            # Verify recovery by sending commands
            time.sleep(0.01)
            try:
                with self.command_lock:
                    commands = self.commands
                motor_feedback = self._set_commands(commands)
                if True:
                    if all(fb.error_code == "0x1" for fb in motor_feedback):
                        logger.warning("All motors recovered successfully")
                        with self.state_lock:
                            self.state = motor_feedback
                            self._update_absolute_positions(motor_feedback)
                        return True
            except RuntimeError:
                continue

        return False

    def _set_commands(self, commands: List[MotorCmd]) -> List[MotorInfo]:
        motor_feedback = []
        for idx, motor_info in enumerate(self.motor_list):
            motor_id, motor_type = motor_info
            torque = commands[idx].torque * self.motor_direction[idx]
            pos = self._joint_position_sim_to_real_idx(commands[idx].pos, idx)

            vel = commands[idx].vel * self.motor_direction[idx]
            kp = commands[idx].kp
            kd = commands[idx].kd
            # POS_VEL only while the command holds a position: a kp-0 command (gravity-comp idle,
            # zero torque) is a torque command, which only MIT can carry.
            mode = self.control_modes[idx] if kp > 0 else ControlMode.MIT
            try:
                if mode != self._active_modes[idx]:
                    self.motor_interface.set_motor_control_mode(motor_id, mode)
                    self._active_modes[idx] = mode
                    logger.info(f"motor {motor_id} switched to {mode}")
                if mode == ControlMode.POS_VEL:
                    vel = float(self.pos_vel_speed[idx])
                fd_back = self.motor_interface.set_control(
                    motor_id=motor_id,
                    motor_type=motor_type,
                    pos=pos,
                    vel=vel,
                    kp=kp,
                    kd=kd,
                    torque=torque,
                    control_mode=mode,
                )
            except Exception as e:
                logger.error(f"{idx}th motor at DMChainCanInterface {self} failed with info {motor_info}")
                raise e

            motor_feedback.append(fd_back)
        return motor_feedback

    def read_states(self, torques: Optional[np.ndarray] = None) -> List[MotorInfo]:
        motor_infos = []
        timestamp = time.time()
        with self.state_lock:
            for idx in range(len(self.motor_list)):
                state = self.state[idx]
                motor_infos.append(
                    MotorInfo(
                        id=state.id,
                        error_code=state.error_code,
                        target_torque=torques[idx] if torques is not None else 0.0,
                        vel=state.velocity * self.motor_direction[idx],
                        eff=state.torque * self.motor_direction[idx],
                        pos=self._joint_position_real_to_sim_idx(self.absolute_positions[idx], idx),
                        temp_rotor=state.temperature_rotor,
                        temp_mos=state.temperature_mos,
                        timestamp=timestamp,
                    )
                )
        return motor_infos

    def set_zero_position(self, motor_idx: int) -> None:
        """Set a motor's current position as zero by shifting its software offset.

        Leaves the raw absolute-position accumulator intact so wrap-around unwrapping keeps working.
        """
        with self.state_lock:
            self.motor_offset[motor_idx] = self.absolute_positions[motor_idx]

    def latest_feedback(self) -> Tuple[int, int]:
        """(round number, CLOCK_MONOTONIC ns) of the last REAL CAN feedback round (I11).

        ``_feedback_seq`` increments exactly once per control-loop round that returns fresh
        motor feedback and is bumped under ``state_lock`` together with ``self.state``. It is
        the reliable "is there new CAN feedback" signal: ``read_states()``/``set_commands()``
        re-stamp every *cached* read with ``timestamp = time.time()``, so the joint state's
        timestamp advances at the robot-server poll rate, not the CAN rate. Returns (0, 0)
        before the first control-loop round. Read without the lock: the GIL makes the two
        words atomic enough for a consumer to detect that a new round happened."""
        return self._feedback_seq, self._feedback_t_ns

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
        get_state: bool = True,
    ) -> List[MotorInfo]:
        command = []
        for idx in range(len(self.motor_list)):
            command.append(
                MotorCmd(
                    torque=torques[idx],
                    pos=pos[idx] if pos is not None else 0.0,
                    vel=vel[idx] if vel is not None else 0.0,
                    kp=kp[idx] if kp is not None else 0.0,
                    kd=kd[idx] if kd is not None else 0.0,
                )
            )
        with self.command_lock:
            self.commands = command
        if get_state:
            return self.read_states(torques=torques)

    def get_same_bus_device_states(self) -> Any:
        with self.same_bus_device_lock:
            return self.same_bus_device_states

    def close(self) -> None:
        # I7: stop the control thread BEFORE shutting the socket. Closing first let the thread's
        # in-flight transaction die on select() over a closed descriptor ("file descriptor
        # cannot be a negative integer"), which raised in the thread on every teardown.
        self.running = False
        thread = getattr(self, "_control_thread", None)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self.motor_interface.close()


class MultiDMChainCanInterface(MotorChain):
    """Class for interfacing with multiple asynchronous CAN interfaces."""

    def __init__(
        self,
        interfaces: List[DMChainCanInterface],
    ):
        self.interfaces = interfaces

    def __len__(self):
        return sum([len(inter) for inter in self.interfaces])

    @property
    def comm_freq(self) -> float:
        """Return the minimum comm_freq across all sub-interfaces."""
        freqs = [inter.comm_freq for inter in self.interfaces]
        return min(freqs) if freqs else 0.0

    def set_commands(
        self,
        torques: np.ndarray,
        pos: Optional[np.ndarray] = None,
        vel: Optional[np.ndarray] = None,
        kp: Optional[np.ndarray] = None,
        kd: Optional[np.ndarray] = None,
    ) -> List[MotorInfo]:
        start_idx = 0
        motor_infos = []
        for inter in self.interfaces:
            inter_len = len(inter)
            end_idx = start_idx + inter_len
            inter_torques = torques[start_idx:end_idx]
            inter_pos = pos[start_idx:end_idx] if pos is not None else None
            inter_vel = vel[start_idx:end_idx] if vel is not None else None
            inter_kp = kp[start_idx:end_idx] if kp is not None else None
            inter_kd = kd[start_idx:end_idx] if kd is not None else None
            infos = inter.set_commands(inter_torques, inter_pos, inter_vel, inter_kp, inter_kd)
            motor_infos.extend(infos)
            start_idx = end_idx
        return motor_infos


if __name__ == "__main__":
    import argparse

    from i2rt.utils.utils import override_log_level

    override_log_level(level=logging.INFO)

    args = argparse.ArgumentParser()
    args.add_argument("--channel", type=str, default="can0")
    args.add_argument(
        "--motor-id",
        type=lambda x: int(x, 0),
        nargs="+",
        default=[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        help="Motor IDs (e.g. 0x01 0x02 0x03 or 1 2 3)",
    )
    args.add_argument("--motor-type", type=str, default="DM4310")
    args.add_argument("--print_state", action="store_true")
    args.add_argument("--print_pos", action="store_true")
    args.add_argument(
        "--report-interval",
        type=float,
        default=REPORT_INTERVAL,
        help=f"Rate/step-time report interval in seconds (default: {REPORT_INTERVAL})",
    )

    args = args.parse_args()
    channel = args.channel
    motor_chain_name = "yam_real"
    motor_list = [[mid, args.motor_type] for mid in args.motor_id]
    motor_offsets = [0] * len(motor_list)
    motor_directions = [1] * len(motor_list)
    motor_chain = DMChainCanInterface(
        motor_list,
        motor_offsets,
        motor_directions,
        channel=channel,
        motor_chain_name=motor_chain_name,
        receive_mode=ReceiveMode.p16,
        report_interval=args.report_interval,
        start_thread=False,
    )
    motor_chain.start_thread()
    while True:
        motor_chain.set_commands(np.zeros(len(motor_list)))
        if args.print_state:
            print(motor_chain.read_states())
        if args.print_pos:
            print([state.pos for state in motor_chain.read_states()])
        time.sleep(0.1)
