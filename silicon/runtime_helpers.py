"""Reusable raw ARM64 machine-code runtime routines (zero libc, zero printf, zero libm).

All OS interaction uses direct XNU kernel traps (`svc #0x80`):
  - SYS_exit (1), SYS_read (3), SYS_write (4), SYS_open (5), SYS_close (6),
    SYS_munmap (73), SYS_mmap (197), SYS_lseek (199), SYS_ftruncate (201),
    SYS_stat64 (338), SYS_fstat64 (339)
"""

from __future__ import annotations

from silicon.arm64 import FP, LR, SP, Arm64Asm

# macOS arm64 XNU BSD syscall numbers (passed in X16 before `svc #0x80`)
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_LSEEK = 199
SYS_FTRUNCATE = 201
SYS_STAT64 = 338
SYS_FSTAT64 = 339

# mmap & open flags on macOS arm64
PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC: verify fstat before ftruncate!)
FILE_MODE_644 = 0o644
SEEK_SET = 0
SEEK_END = 2


def emit_exit(asm: Arm64Asm, code: int = 0) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_literal(asm: Arm64Asm, label: str, text: bytes) -> None:
    """Emit raw SYS_write(1, text, len(text)) using rodata literal."""
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_mmap_anon(asm: Arm64Asm, size_reg: int, dst_reg: int, err_code: int = 6) -> None:
    """Allocate anonymous RW virtual memory directly from XNU via SYS_mmap (no malloc!).

    Clobbers x0-x5, x16. On XNU syscall error (carry flag set), exits with `err_code`
    so errno is never interpreted as a valid pointer. Result pointer placed in dst_reg.
    """
    asm.movz(0, 0)  # addr = NULL
    if size_reg != 1:
        asm.mov(1, size_reg)  # len
    asm.movz(2, PROT_READ | PROT_WRITE)  # prot = PROT_READ | PROT_WRITE
    asm.movz(3, MAP_PRIVATE | MAP_ANON)  # flags = MAP_PRIVATE | MAP_ANON
    asm.movn(4, 0)  # fd = -1
    asm.movz(5, 0)  # offset = 0
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_lbl = f"_mmap_anon_ok_{asm.pc_offset}"
    asm.b_cond("cc", ok_lbl)
    emit_exit(asm, err_code)
    asm.label(ok_lbl)
    if dst_reg != 0:
        asm.mov(dst_reg, 0)


def emit_open_and_read_private_subroutine(asm: Arm64Asm, fn_label: str = "_open_read_private") -> None:
    """Open file O_RDONLY, fstat64 for (st_dev, st_ino), read full contents into private anon memory.

    Copies the entire file into private `MAP_PRIVATE | MAP_ANON` pages before any header or
    bounds validation so concurrent file mutation or truncation can never invalidate bounds or
    trigger SIGBUS.

    Input:  x0 = path_ptr, x1 = min_size, x2 = max_size
    Output: x0 = buf_ptr, x1 = file_size, x2 = st_dev (u32 zero-ext), x3 = st_ino (u64)
    Preserves x19-x28, FP, LR. Exits with code 2 on open/fstat/lseek/size/read failure, 6 on mmap failure.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 176)  # [SP+0]=in_dev, [SP+8]=in_ino, [SP+16]=max_size, [SP+32..175]=stat64 (144 B)
    asm.mov(9, 1)  # x9 = min_size
    asm.str(2, SP, 16)  # save max_size

    # fd = open(path, O_RDONLY, 0)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 2)
    asm.label(ok_open)
    asm.mov(10, 0)  # x10 = fd

    # fstat64(fd, SP + 32) to capture (st_dev, st_ino)
    asm.mov(0, 10)
    asm.add_imm(1, SP, 32)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_fstat)
    asm.ldr_w(13, SP, 32)  # st_dev (offset 0, 4 B)
    asm.ldr(14, SP, 40)    # st_ino (offset 8, 8 B)
    asm.str(13, SP, 0)
    asm.str(14, SP, 8)

    # file_size = lseek(fd, 0, SEEK_END)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_lseek = f"{fn_label}_lseek_ok"
    asm.b_cond("cc", ok_lseek)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_lseek)
    asm.mov(11, 0)  # x11 = file_size

    # Verify min_size <= file_size <= max_size
    ok_size_lo = f"{fn_label}_size_lo_ok"
    asm.cmp(11, 9)
    asm.b_cond("hs", ok_size_lo)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_size_lo)

    asm.ldr(9, SP, 16)  # max_size
    ok_size_hi = f"{fn_label}_size_hi_ok"
    asm.cmp(11, 9)
    asm.b_cond("ls", ok_size_hi)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 3)
    asm.label(ok_size_hi)

    # Rewind fd to offset 0: lseek(fd, 0, SEEK_SET)
    asm.mov(0, 10)
    asm.movz(1, 0)
    asm.movz(2, SEEK_SET)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    ok_rew = f"{fn_label}_rew_ok"
    asm.b_cond("cc", ok_rew)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(ok_rew)

    # Allocate private anonymous memory for immutable copy of input
    asm.movz(0, 0)
    asm.mov(1, 11)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    ok_mmap = f"{fn_label}_mmap_ok"
    asm.b_cond("cc", ok_mmap)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 6)
    asm.label(ok_mmap)
    asm.mov(12, 0)  # x12 = buf_ptr

    # Partial-read-safe loop copying exact file_size bytes from fd into private buf
    asm.mov(13, 12)  # cur_ptr
    asm.mov(14, 11)  # rem
    rd_loop = f"{fn_label}_rd_loop"
    rd_done = f"{fn_label}_rd_done"
    rd_ok = f"{fn_label}_rd_ok"
    rd_nz = f"{fn_label}_rd_nz"
    asm.label(rd_loop)
    asm.cbz(14, rd_done)
    asm.mov(0, 10)
    asm.mov(1, 13)
    asm.mov(2, 14)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", rd_ok)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(rd_ok)
    asm.cbnz(0, rd_nz)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)
    asm.label(rd_nz)
    asm.add(13, 13, 0)
    asm.sub(14, 14, 0)
    asm.b(rd_loop)

    asm.label(rd_done)
    # close(fd)
    asm.mov(0, 10)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    asm.mov(0, 12)
    asm.mov(1, 11)
    asm.ldr(2, SP, 0)
    asm.ldr(3, SP, 8)
    asm.add_imm(SP, SP, 176)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_check_not_same_file_subroutine(asm: Arm64Asm, fn_label: str = "_check_not_same_file") -> None:
    """Fast pre-compute check: exit 4 if out_path equals in_path or resolves to (in_dev, in_ino).

    Input:  x0 = in_path, x1 = out_path, x2 = in_dev (u32 zero-ext), x3 = in_ino (u64)
    Preserves x19-x28, FP, LR. Note: _write_file ALSO re-verifies on the open output fd before
    calling ftruncate(fd, 0), eliminating the TOCTOU window completely.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP+0]=in_dev, [SP+8]=in_ino, [SP+16..159]=stat64 (144 B)
    asm.str(2, SP, 0)
    asm.str(3, SP, 8)

    # 1. Exact path string check
    asm.mov(9, 0)
    asm.mov(10, 1)
    cmp_loop = f"{fn_label}_cmp_loop"
    not_eq_str = f"{fn_label}_not_eq_str"
    same_file = f"{fn_label}_same"
    ok_lbl = f"{fn_label}_ok"

    asm.label(cmp_loop)
    asm.ldrb(11, 9, 0)
    asm.ldrb(12, 10, 0)
    asm.cmp(11, 12)
    asm.b_cond("ne", not_eq_str)
    asm.cbz(11, same_file)
    asm.add_imm(9, 9, 1)
    asm.add_imm(10, 10, 1)
    asm.b(cmp_loop)

    # 2. stat64(out_path, SP + 16): if destination exists and matches (st_dev, st_ino), reject
    asm.label(not_eq_str)
    asm.mov(0, 1)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    asm.b_cond("cs", ok_lbl)  # ENOENT or stat error -> cannot alias existing open input

    asm.ldr_w(9, SP, 16)   # out_dev
    asm.ldr(10, SP, 24)    # out_ino
    asm.ldr(11, SP, 0)     # in_dev
    asm.ldr(12, SP, 8)     # in_ino
    asm.cmp(9, 11)
    asm.b_cond("ne", ok_lbl)
    asm.cmp(10, 12)
    asm.b_cond("ne", ok_lbl)

    asm.label(same_file)
    emit_exit(asm, 4)

    asm.label(ok_lbl)
    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_write_file_subroutine(asm: Arm64Asm, fn_label: str = "_write_file") -> None:
    """TOCTOU-safe output writer: open WITHOUT O_TRUNC, fstat64 alias check, ftruncate(0), write.

    Input:  x0 = path_ptr, x1 = buf_ptr, x2 = total_len, x3 = in_dev, x4 = in_ino
    Preserves x19-x28, FP, LR. Exits with code 4 on open/alias error, 5 on ftruncate/write error.
    """
    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 160)  # [SP+0]=in_dev, [SP+8]=in_ino, [SP+16..159]=stat64 (144 B)
    asm.str(3, SP, 0)
    asm.str(4, SP, 8)
    asm.mov(9, 1)   # x9 = cur_ptr
    asm.mov(10, 2)  # x10 = rem

    # 1. fd = open(path, O_WRONLY | O_CREAT, 0o644) -- NO O_TRUNC!
    asm.movz(1, O_WRONLY_CREAT)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    ok_open = f"{fn_label}_open_ok"
    asm.b_cond("cc", ok_open)
    emit_exit(asm, 4)
    asm.label(ok_open)
    asm.mov(11, 0)  # x11 = fd

    # 2. fstat64(fd, SP + 16) and verify (st_dev, st_ino) != (in_dev, in_ino) BEFORE truncating
    asm.mov(0, 11)
    asm.add_imm(1, SP, 16)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    ok_fstat = f"{fn_label}_fstat_ok"
    asm.b_cond("cc", ok_fstat)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)
    asm.label(ok_fstat)

    asm.ldr_w(12, SP, 16)  # out_dev
    asm.ldr(13, SP, 24)    # out_ino
    asm.ldr(14, SP, 0)     # in_dev
    asm.ldr(15, SP, 8)     # in_ino
    not_alias = f"{fn_label}_not_alias"
    asm.cmp(12, 14)
    asm.b_cond("ne", not_alias)
    asm.cmp(13, 15)
    asm.b_cond("ne", not_alias)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 4)

    # 3. Safe to truncate now: ftruncate(fd, 0)
    asm.label(not_alias)
    asm.mov(0, 11)
    asm.movz(1, 0)
    asm.movz(16, SYS_FTRUNCATE)
    asm.svc(0x80)
    ok_trunc = f"{fn_label}_trunc_ok"
    asm.b_cond("cc", ok_trunc)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)

    # 4. Partial-write-safe write loop
    asm.label(ok_trunc)
    loop_lbl = f"{fn_label}_loop"
    done_lbl = f"{fn_label}_done"
    asm.label(loop_lbl)
    asm.cbz(10, done_lbl)
    asm.mov(0, 11)
    asm.mov(1, 9)
    asm.mov(2, 10)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    ok_w = f"{fn_label}_w_ok"
    asm.b_cond("cc", ok_w)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(ok_w)
    asm.cbnz(0, f"{fn_label}_w_nonzero")
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 5)
    asm.label(f"{fn_label}_w_nonzero")
    asm.add(9, 9, 0)
    asm.sub(10, 10, 0)
    asm.b(loop_lbl)

    asm.label(done_lbl)
    asm.mov(0, 11)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 160)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()
