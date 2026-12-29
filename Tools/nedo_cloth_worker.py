#!/usr/bin/env python3
"""Persistent local NVIDIA NeDO (Apache-2.0) GPU Cloth Worker for Alpy Simulator.

Speaks a compact little-endian binary protocol over stdin/stdout so the Rust
viewport never pays JSON float serialization overhead and runs official
`zhojyu/nedo` (`checkpoints/2026-12-28.pt`) in real time on CUDA GPUs.

Protocol (little-endian):
  Request header: <I magic (0x4E45444F 'NEDO'), <I opcode, <I payload_len
    opcode 1 (INIT):
      <I n_cloth_verts, <I n_cloth_faces, <I n_body_verts, <I n_body_faces,
      <I iterations, <f density, <f tri_ke, <f tri_ka, <f edge_ke, <f friction
      rest_cloth_verts: float32[n_cloth_verts * 3]
      cloth_faces:      int32[n_cloth_faces * 3]
      pin_mask:         uint8[n_cloth_verts]
      body_faces:       int32[n_body_faces * 3]
      init_body_verts:  float32[n_body_verts * 3]
    opcode 2 (STEP):
      <I substeps, <f wind_x, <f wind_y, <f wind_z
      body_verts:       float32[n_body_verts * 3]
      pin_targets:      float32[n_pinned * 3]
    opcode 3 (RESET):
      cloth_verts:      float32[n_cloth_verts * 3]
      body_verts:       float32[n_body_verts * 3]
    opcode 4 (QUIT):
      empty payload

  Response header: <I magic (0x4E45444F), <I status (0=OK, 1=ERR), <I payload_len
    INIT OK payload:  <f init_ms, <I n_pinned, utf8 device_name
    STEP OK payload:  <f step_ms, <f max_depth_mm, <f max_edge_ratio,
                      cloth_verts float32[n_cloth_verts * 3]
    RESET OK payload: empty
    ERR payload:      utf8 error message
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

MAGIC = 0x4E45444F
OP_INIT = 1
OP_STEP = 2
OP_RESET = 3
OP_QUIT = 4
ST_OK = 0
ST_ERR = 1


def read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError("stdin closed")
        ln = len(chunk)
        mv[got : got + ln] = chunk
        got += ln
    return bytes(buf)


def write_resp(stream, status: int, payload: bytes) -> None:
    hdr = struct.pack("<III", MAGIC, status, len(payload))
    stream.write(hdr)
    if payload:
        stream.write(payload)
    stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Alpy Simulator NVIDIA NeDO GPU Cloth Worker")
    parser.add_argument("--nedo-repo", required=True, help="Path to local zhojyu/nedo checkout")
    parser.add_argument("--checkpoint", required=True, help="Path to NeDO .pt checkpoint")
    args = parser.parse_args()

    nedo_repo = Path(args.nedo_repo).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    if not nedo_repo.is_dir():
        sys.stderr.write(f"NeDO repo directory not found: {nedo_repo}\n")
        return 2
    if not ckpt_path.is_file():
        sys.stderr.write(f"NeDO checkpoint not found: {ckpt_path}\n")
        return 2

    # Duplicate fd 1 for binary IPC and redirect OS fd 1 -> fd 2 BEFORE importing torch/warp/triton
    # so even C/CUDA-level stdout writes can never corrupt our binary protocol!
    raw_out_fd = os.dup(1)
    os.dup2(2, 1)
    bin_in = sys.stdin.buffer
    bin_out = os.fdopen(raw_out_fd, "wb", buffering=0)
    sys.stdout = sys.stderr

    sys.path.insert(0, str(nedo_repo))
    import torch
    from nedo.config import inference_weights, load_checkpoint, load_config, resolve_device
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    device = resolve_device()
    base_cfg = load_config(nedo_repo / "config.yaml")
    weights = inference_weights(load_checkpoint(ckpt_path))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device)

    solver = None
    model = None
    state = None
    prev_body = None
    prev_pins = None
    n_cloth_verts = 0
    n_body_verts = 0
    n_pinned = 0
    pin_mask_t = None

    while True:
        try:
            hdr = read_exact(bin_in, 12)
        except EOFError:
            break
        magic, op, plen = struct.unpack("<III", hdr)
        if magic != MAGIC:
            write_resp(bin_out, ST_ERR, f"bad magic: {magic:#x}".encode("utf-8"))
            return 3
        payload = read_exact(bin_in, plen) if plen > 0 else b""

        if op == OP_QUIT:
            write_resp(bin_out, ST_OK, b"")
            break

        try:
            if op == OP_INIT:
                t0 = time.perf_counter()
                (
                    n_cloth_verts,
                    n_cloth_faces,
                    n_body_verts,
                    n_body_faces,
                    iterations,
                    density,
                    tri_ke,
                    tri_ka,
                    edge_ke,
                    friction,
                ) = struct.unpack_from("<IIIIIfffff", payload, 0)
                off = 40

                cv_bytes = n_cloth_verts * 3 * 4
                rest_np = np.frombuffer(payload, dtype=np.float32, count=n_cloth_verts * 3, offset=off).reshape(-1, 3).copy()
                off += cv_bytes

                cf_bytes = n_cloth_faces * 3 * 4
                cfaces_np = np.frombuffer(payload, dtype=np.int32, count=n_cloth_faces * 3, offset=off).reshape(-1, 3).astype(np.int64)
                off += cf_bytes

                pin_np = np.frombuffer(payload, dtype=np.uint8, count=n_cloth_verts, offset=off).astype(bool).copy()
                off += n_cloth_verts

                bf_bytes = n_body_faces * 3 * 4
                bfaces_np = np.frombuffer(payload, dtype=np.int32, count=n_body_faces * 3, offset=off).reshape(-1, 3).astype(np.int64)
                off += bf_bytes

                bv_np = np.frombuffer(payload, dtype=np.float32, count=n_body_verts * 3, offset=off).reshape(-1, 3).copy()

                rest_t = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
                cfaces_t = torch.as_tensor(cfaces_np, dtype=torch.long, device=device)
                pin_mask_t = torch.as_tensor(pin_np, dtype=torch.bool, device=device)
                bfaces_t = torch.as_tensor(bfaces_np, dtype=torch.long, device=device)
                body_t = torch.as_tensor(bv_np, dtype=torch.float32, device=device)
                n_pinned = int(pin_mask_t.sum().item())

                material = replace(
                    base_cfg.material,
                    density=float(density),
                    tri_ke=float(tri_ke),
                    tri_ka=float(tri_ka),
                    edge_ke=float(edge_ke),
                    cloth_friction=float(friction),
                )
                solver_cfg = replace(
                    base_cfg.solver,
                    iterations=max(4, min(25, int(iterations))),
                    collision_backend="grid",
                )
                model = ModelBuilder(rest_t, cfaces_t, pinned=pin_mask_t).build(
                    material=material, config=base_cfg.physics
                )
                solver = Solver(
                    model,
                    network,
                    bfaces_t,
                    config=solver_cfg,
                    prescribe_pins=(n_pinned > 0),
                )
                prev_body = body_t.clone()
                prev_pins = rest_t[pin_mask_t].clone() if n_pinned > 0 else None
                state = State(rest_t.clone(), torch.zeros_like(rest_t))

                # 1 warm-up step so JIT/CUDA graph init finishes during INIT
                ctrl_w = Control(prev_body, prev_body, prev_pins, None)
                with torch.no_grad():
                    solver.step_many(state, [ctrl_w], compute_last_energy=False)
                state = State(rest_t.clone(), torch.zeros_like(rest_t))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                init_ms = (time.perf_counter() - t0) * 1000.0
                resp = struct.pack("<fI", float(init_ms), int(n_pinned)) + dev_name.encode("utf-8")
                write_resp(bin_out, ST_OK, resp)

            elif op == OP_STEP:
                if solver is None or state is None or prev_body is None:
                    write_resp(bin_out, ST_ERR, b"worker not initialized")
                    continue
                t0 = time.perf_counter()
                substeps, wind_x, wind_y, wind_z = struct.unpack_from("<Ifff", payload, 0)
                substeps = max(1, min(12, int(substeps)))
                off = 16
                bv_np = np.frombuffer(payload, dtype=np.float32, count=n_body_verts * 3, offset=off).reshape(-1, 3).copy()
                off += n_body_verts * 3 * 4
                cur_body = torch.as_tensor(bv_np, dtype=torch.float32, device=device)

                if n_pinned > 0:
                    pt_np = np.frombuffer(payload, dtype=np.float32, count=n_pinned * 3, offset=off).reshape(-1, 3).copy()
                    cur_pins = torch.as_tensor(pt_np, dtype=torch.float32, device=device)
                else:
                    cur_pins = None

                # Subtle wind velocity kick on free vertices before substeps
                if abs(wind_x) + abs(wind_y) + abs(wind_z) > 1e-4:
                    wvec = torch.tensor([wind_x, wind_y, wind_z], dtype=torch.float32, device=device)
                    free_m = (~pin_mask_t)[:, None].to(torch.float32)
                    state.velocity.add_(free_m * wvec[None, :] * 0.015)

                controls = []
                b0 = prev_body
                p0 = prev_pins
                for s in range(1, substeps + 1):
                    a = s / float(substeps)
                    b_s = prev_body * (1.0 - a) + cur_body * a
                    p_s = (prev_pins * (1.0 - a) + cur_pins * a) if (cur_pins is not None and p0 is not None) else cur_pins
                    controls.append(Control(b0, b_s, p_s, None))
                    b0 = b_s
                    p0 = p_s

                with torch.no_grad():
                    solver.step_many(state, controls, compute_last_energy=False)
                    # Sanitize any non-finite outliers back to previous pinned/rest positions
                    if not torch.isfinite(state.positions).all():
                        state.positions = torch.where(torch.isfinite(state.positions), state.positions, model.rest)
                        state.velocity.zero_()
                    ratios = model.edge_ratios(state.positions)
                    max_edge_ratio = float(ratios.max().item()) if ratios.numel() > 0 else 1.0
                    # Measure body penetration depth directly on FREE cloth vertices via NeDO's body query
                    max_depth_mm = 0.0
                    if solver.body_query is not None:
                        free_pos = state.positions[~pin_mask_t]
                        if free_pos.shape[0] > 0:
                            planes = solver.body_query.allocate_planes(len(free_pos), device)
                            solver.body_query.query_into(
                                free_pos,
                                cur_body,
                                cur_body,
                                planes,
                                max_dist=1.0e8,
                                cull_radius=1.0e-3,
                                prev_faces=None,
                                refit=True,
                            )
                            gap = ((free_pos[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
                            max_depth_mm = float((-gap).clamp_min(0).max().item() * 1000.0)
                    out_np = np.ascontiguousarray(state.positions.detach().cpu().numpy(), dtype=np.float32)

                prev_body = cur_body
                prev_pins = cur_pins
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                step_ms = (time.perf_counter() - t0) * 1000.0
                resp = struct.pack("<fff", float(step_ms), float(max_depth_mm), float(max_edge_ratio)) + out_np.tobytes()
                write_resp(bin_out, ST_OK, resp)

            elif op == OP_RESET:
                if solver is None or model is None:
                    write_resp(bin_out, ST_ERR, b"worker not initialized")
                    continue
                cv_np = np.frombuffer(payload, dtype=np.float32, count=n_cloth_verts * 3, offset=0).reshape(-1, 3).copy()
                off = n_cloth_verts * 3 * 4
                bv_np = np.frombuffer(payload, dtype=np.float32, count=n_body_verts * 3, offset=off).reshape(-1, 3).copy()
                c_t = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
                b_t = torch.as_tensor(bv_np, dtype=torch.float32, device=device)
                state = State(c_t, torch.zeros_like(c_t))
                prev_body = b_t
                prev_pins = c_t[pin_mask_t].clone() if n_pinned > 0 else None
                write_resp(bin_out, ST_OK, b"")

            else:
                write_resp(bin_out, ST_ERR, f"unknown opcode {op}".encode("utf-8"))
        except Exception as exc:
            write_resp(bin_out, ST_ERR, f"{type(exc).__name__}: {exc}".encode("utf-8"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
