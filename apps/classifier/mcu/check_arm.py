"""Cross-check a freestanding Cortex-M4F build against the host library."""

import ctypes as ct
import json
import random
import sys
from io import BytesIO
from pathlib import Path

from elftools.common.utils import struct_parse
from elftools.elf.elffile import ELFFile
from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
from unicorn.arm_const import (
    UC_ARM_REG_C1_C0_2,
    UC_ARM_REG_FPEXC,
    UC_ARM_REG_LR,
    UC_ARM_REG_R0,
    UC_ARM_REG_R1,
    UC_ARM_REG_SP,
    UC_CPU_ARM_CORTEX_M4,
)


def verify(folder):
    cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    cpu.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)
    cpu.reg_write(UC_ARM_REG_C1_C0_2, 0xF << 20)
    cpu.reg_write(UC_ARM_REG_FPEXC, 1 << 30)
    cpu.mem_map(0x10000, 0x100000)
    with (folder / "audio.elf").open("rb") as f:
        elf = ELFFile(f)
        symbols = {
            s.name: s["st_value"]
            for s in elf.get_section_by_name(".symtab").iter_symbols()
            if s["st_info"]["type"] == "STT_FUNC"
        }
        flash = ram = 0
        for sect in elf.iter_sections():
            if sect["sh_flags"] & 2:
                cpu.mem_write(sect["sh_addr"], sect.data())
                if sect["sh_flags"] & 1:
                    ram += sect["sh_size"]
                else:
                    flash += sect["sh_size"]
        # The call graph has no recursion. Sum all stack frames for a conservative bound.
        raw = elf.get_section_by_name(".stack_sizes").data()
        sizes = BytesIO(raw)
        frames = {}
        while sizes.tell() < len(raw):
            addr = int.from_bytes(sizes.read(4), "little")
            frames[addr] = struct_parse(elf.structs.Elf_uleb128("size"), sizes)
        assert set(frames) == {v & ~1 for v in symbols.values()}

    def call(name):
        cpu.reg_write(UC_ARM_REG_R0, 0x80000)
        cpu.reg_write(UC_ARM_REG_R1, 0x90000)
        cpu.reg_write(UC_ARM_REG_SP, 0x100000)
        cpu.reg_write(UC_ARM_REG_LR, 0xA0001)
        cpu.emu_start(symbols[name], 0xA0000, count=100_000_000)
        return cpu.reg_read(UC_ARM_REG_R0)

    host = ct.CDLL(str(folder / "audio.so"))
    assert host.audio_ram() == ram
    rng = random.Random(12)
    out = ct.create_string_buffer(84)
    host.audio_reset()
    call("audio_reset")
    callbacks = 0

    def instruction(*_):
        nonlocal callbacks
        callbacks += 1

    for i in range(64):
        if i == 48:
            # One complete 320 ms tick. Instruction callbacks do not measure clock cycles.
            cpu.hook_add(UC_HOOK_CODE, instruction)
            cpu.ctl_flush_tb()
        if i == 63:
            before_last = callbacks
        frame = rng.randbytes(640) if i >= 16 else bytes(640)
        cpu.mem_write(0x80000, frame)
        status = host.audio_push(frame, out)
        assert call("audio_push") == status == (i % 16 == 15)
        if status:
            assert cpu.mem_read(0x90000, len(out)) == out.raw
    return dict(
        arm_flash_bytes=flash,
        static_bytes=ram,
        stack_bound_bytes=sum(frames.values()),
        io_bytes=640 + len(out),
        ram_bound_bytes=ram + sum(frames.values()) + 640 + len(out),
        matched_frames=64,
        instruction_callbacks_step=callbacks,
        instruction_callbacks_last_push=callbacks - before_last,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/edge")
    result = verify(folder)
    (folder / "cortex-m4f.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
