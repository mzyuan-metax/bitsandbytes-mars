"""bitsandbytes Mars HTHPCC dual-track verification probe.

Track A: vs torch reference (quantize/dequantize numerics, int8 GEMM, optimizers).
Track B (vendor): run this same script against the vendor reference wheel for
contract-level comparison (SDK generation differs -> not a bit-level oracle).

All checks print PASS/FAIL + metrics; exit code 0 iff all PASS.
Runtime env requires HPCC_PATH (mars torch USE_HPCC gate).
"""

import sys
import traceback

import torch
import bitsandbytes as bnb
import bitsandbytes.functional as F

torch.manual_seed(0)
DEV = "cuda"
RESULTS = []


def check(name, cond, metrics=""):
    status = "PASS" if cond else "FAIL"
    RESULTS.append((name, status, metrics))
    print(f"[{status}] {name} {metrics}", flush=True)


def rel(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-12)
    return float((a - b).abs().max() / denom)


# ---------------------------------------------------------------- T1 import
def t1_import():
    print(f"== T1 version/backend: bnb={bnb.__version__} torch={torch.__version__}")
    check("T1 import", F.lib is not None, f"backend={getattr(bnb, 'backend', '?')}")


# ------------------------------------------------- T2 int8 GEMM (hcBLASLt)
def t2_igemm():
    M, K, N = 128, 256, 96
    A = torch.randn(M, K, dtype=torch.float16, device=DEV)
    Bw = torch.randn(N, K, dtype=torch.float16, device=DEV)  # linear weight layout
    CA, SCA, ocA = F.int8_vectorwise_quant(A)
    CB, SCB, ocB = F.int8_vectorwise_quant(Bw)
    check("T2a int8_vectorwise_quant dtype", CA.dtype == torch.int8 and CB.dtype == torch.int8,
          f"CA{tuple(CA.shape)} CB{tuple(CB.shape)}")
    # igemm: C = CA @ CB (int8 -> int32), plain layout
    Bt = Bw.t().contiguous()  # [K, N]
    CBt, SCBt, _ = F.int8_vectorwise_quant(Bt)
    C32 = F.igemm(CA, CBt)
    ref = torch.mm(CA.float(), CBt.float())  # exact: int8 products fit fp32 exactly
    check("T2b igemm int32 exact vs torch", torch.equal(C32, ref.to(torch.int32)),
          f"maxdiff={float((C32.float()-ref).abs().max()):.3g}")
    # production path: int8_linear_matmul (linear layout: A[M,K] @ Bw[N,K]^T)
    out32 = F.int8_linear_matmul(CA, CB)
    ref_lin = torch.mm(CA.float(), CB.float().T)
    check("T2c int8_linear_matmul int32 exact", torch.equal(out32, ref_lin.to(torch.int32)),
          f"maxdiff={float((out32.float()-ref_lin).abs().max()):.3g}")
    # dequant path vs fp32 reference (quantization noise bound)
    out = F.int8_mm_dequant(out32, SCA, SCB)
    refA = A.float() @ Bw.float().T
    check("T2d int8_mm_dequant vs fp32 ref", rel(out, refA) < 5e-2, f"rel={rel(out, refA):.3g}")


# ------------------------------------- T3 blockwise quantize roundtrip
def t3_blockwise():
    from bitsandbytes.functional import create_dynamic_map

    # General8bit blockwise quantization uses the "dynamic" 256-entry map
    # (8-Bit Approximations for Parallelism in Deep Learning): normalize by
    # block absmax, snap to nearest codebook value, rescale.
    code_map = create_dynamic_map().to(DEV)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for bs in (64, 128, 256, 512, 1024, 2048, 4096):
            n = bs * 16
            A = torch.randn(n, dtype=dt, device=DEV) * 2.0
            code, qstate = F.quantize_blockwise(A, blocksize=bs)
            Ahat = F.dequantize_blockwise(code, qstate)
            # independent torch oracle: per-block absmax + nearest dynamic-map code
            Ab = A.float().view(-1, bs)
            am = Ab.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
            norm = Ab / am
            idx = (norm.unsqueeze(-1) - code_map).abs().argmin(dim=-1)
            ref2d = code_map[idx] * am
            # dequantize output carries the input dtype -> compare in that dtype
            ref2d = ref2d.to(A.dtype)
            ref = ref2d.view_as(A)
            mism = float((Ahat.view(-1, bs) != ref2d).float().mean())
            e_ref = float((Ahat.float() - ref.float()).abs().max())
            # Contract (see AGENTS.md §6/§7.6): fp32 matches the nearest-code
            # oracle exactly; fp16/bf16 allow a small tie-band (the kernel's
            # binary-search quantizer resolves exact codebook midpoints
            # differently than argmin — identical to the vendor reference).
            if dt == torch.float32:
                ok = mism == 0.0 and e_ref < 1e-6
            else:
                ok = mism < 5e-3 and e_ref < 0.15
            e_in = float((Ahat.float() - A.float()).abs().max() / A.float().abs().max())
            ok = ok and e_in < 0.02
            check(f"T3 blockwise {str(dt).split('.')[-1]} bs={bs}", ok,
                  f"mism={mism:.2e} vs_ref={e_ref:.3g} vs_in={e_in:.3g}")


# ------------------------------------------------- T4 4-bit NF4/FP4
NF4_TABLE = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
             -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
             0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
             0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
             0.7229568362236023, 1.0]


def t4_4bit():
    for qt in ("nf4", "fp4"):
        for bs in (64, 128, 256):
            n = bs * 16
            A = torch.randn(n, dtype=torch.float16, device=DEV)
            code, qs = F.quantize_4bit(A, blocksize=bs, quant_type=qt)
            Ahat = F.dequantize_4bit(code, qs)
            if qt == "nf4":
                # independent torch oracle: nearest NF4 code per block
                Ab = A.float().view(-1, bs)
                am = Ab.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
                norm = Ab / am
                tbl = torch.tensor(NF4_TABLE, device=DEV)
                idx = (norm.unsqueeze(-1) - tbl).abs().argmin(dim=-1)
                ref = tbl[idx] * am
                e = float((Ahat.float().view(-1, bs) - ref).abs().max())
                check(f"T4a nf4 oracle bs={bs}", e < 1e-3, f"maxdiff={e:.3g}")
            e_in = float((Ahat.float() - A.float()).abs().max() / A.float().abs().max())
            check(f"T4b {qt} roundtrip bs={bs}", e_in < 0.25, f"vs_in={e_in:.3g}")
    # 4bit matmul path (MatMul4Bit = dequantize -> linear): verify dequant consistency
    M, K, N = 32, 128, 64
    W = torch.randn(N, K, dtype=torch.float16, device=DEV)
    code, qs = F.quantize_4bit(W, blocksize=64)
    X = torch.randn(M, K, dtype=torch.float16, device=DEV)
    Wd = F.dequantize_4bit(code, qs)
    out = torch.nn.functional.linear(X, Wd)
    ref = X.float() @ W.float().T
    check("T4c 4bit linear vs fp32 ref", rel(out, ref) < 0.15, f"rel={rel(out, ref):.3g}")


# ------------------------------------------------- T5 quantiles (normmap)
def t5_quantiles():
    A = torch.randn(4096, 512, dtype=torch.float16, device=DEV)
    A[:, :8] *= 6.0  # outlier features like LLM activations
    code = F.estimate_quantiles(A)  # 256-entry codebook by default
    nq = code.numel()
    flat = A.float().flatten()
    qref = torch.quantile(flat, (torch.arange(nq, device=DEV).float() + 0.5) / nq)
    dev = float((code.float() - qref).abs().max())
    rng = float(flat.abs().max())
    corr = float(torch.corrcoef(torch.stack([code.float().sort().values, qref.sort().values]))[0, 1])
    check("T5 estimate_quantiles vs torch.quantile", dev < 0.15 * rng and corr > 0.999,
          f"nq={nq} maxdev={dev:.3g} (range={rng:.3g}) corr={corr:.6f}")


# ------------------------------------------------- T6 optimizers
def t6_optim():
    torch.manual_seed(1)
    w0 = torch.randn(64, 64, dtype=torch.float32, device=DEV)
    tgt = torch.randn(64, 64, device=DEV)

    def loss_fn(w):
        return ((w - tgt) ** 2).mean()

    # 32-bit state: should track torch AdamW closely
    wa = w0.clone().requires_grad_(True)
    wb = w0.clone().requires_grad_(True)
    opt_bnb = bnb.optim.AdamW32bit([wa], lr=1e-2)
    opt_torch = torch.optim.AdamW([wb], lr=1e-2)
    for _ in range(100):
        opt_bnb.zero_grad()
        loss_fn(wa).backward()
        opt_bnb.step()
        opt_torch.zero_grad()
        loss_fn(wb).backward()
        opt_torch.step()
    la, lb = float(loss_fn(wa)), float(loss_fn(wb))
    check("T6a AdamW32bit vs torch AdamW", abs(la - lb) / max(lb, 1e-9) < 5e-2,
          f"bnb={la:.6f} torch={lb:.6f}")

    # 8-bit state: convergence sanity (trajectory differs by design)
    wc = w0.clone().requires_grad_(True)
    opt8 = bnb.optim.AdamW8bit([wc], lr=1e-2)
    l0 = float(loss_fn(wc))
    for _ in range(100):
        opt8.zero_grad()
        loss_fn(wc).backward()
        opt8.step()
    l1 = float(loss_fn(wc))
    check("T6b AdamW8bit converges", l1 < 0.5 * l0, f"l0={l0:.4f} l1={l1:.4f}")


# ------------------------------------------------- T7 Linear8bitLt e2e
def t7_linear8bit():
    M, K, N = 64, 256, 128
    X = torch.randn(M, K, dtype=torch.float16, device=DEV)
    W = torch.randn(N, K, dtype=torch.float16, device=DEV) * 0.1
    # inject outlier columns (LLM.int8() scenario)
    W[:, 3] *= 40.0
    W[:, 17] *= 35.0

    lin = bnb.nn.Linear8bitLt(N, K, bias=False, has_fp16_weights=False).to(DEV)
    lin.weight = bnb.nn.Int8Params(W.detach().clone(), requires_grad=False).to(DEV)
    out = lin(X)
    ref = X.float() @ W.float().T
    check("T7 Linear8bitLt (threshold=0)", rel(out, ref) < 5e-2, f"rel={rel(out, ref):.3g}")

    lin2 = bnb.nn.Linear8bitLt(N, K, bias=False, has_fp16_weights=False, threshold=3.0).to(DEV)
    lin2.weight = bnb.nn.Int8Params(W.detach().clone(), requires_grad=False).to(DEV)
    out2 = lin2(X)
    check("T7b Linear8bitLt (threshold=3.0, outliers)", rel(out2, ref) < 5e-2, f"rel={rel(out2, ref):.3g}")


# ------------------------------------------------- T8 transform (col alias)
def t8_transform():
    A = torch.randn(64, 128, dtype=torch.float16, device=DEV)
    ref_t = A.t().contiguous()
    try:
        out, state = F.transform(A, to_order="col")
        check("T8a transform row->col", rel(out, ref_t) < 1e-3, f"rel={rel(out, ref_t):.3g}")
    except Exception as e:
        check("T8a transform row->col", False, f"EXC {type(e).__name__} {e}")
        state = None
    try:
        back, _ = F.transform(out, to_order="row", from_order="col", state=state)
        check("T8b transform col->row roundtrip", rel(back, A) < 1e-3, f"rel={rel(back, A):.3g}")
    except Exception as e:
        check("T8b transform col->row roundtrip", False, f"EXC {type(e).__name__} {e}")
    # col32 alias must equal col behavior (composable with igemm contract)
    try:
        out32, _ = F.transform(A, to_order="col32")
        check("T8c transform row->col32 (col alias)", rel(out32, ref_t) < 1e-3, f"rel={rel(out32, ref_t):.3g}")
    except Exception as e:
        check("T8c transform row->col32 (col alias)", False, f"EXC {type(e).__name__} {e}")
    # extract_outliers with col format
    try:
        Ai = torch.randint(-127, 128, (64, 128), dtype=torch.int8, device=DEV)
        idx = torch.tensor([3, 17, 42], device=DEV, dtype=torch.int32)
        oe = F.extract_outliers(Ai, ((64, 128), "col"), idx)
        ref_e = Ai[:, idx].contiguous()
        check("T8d extract_outliers col", torch.equal(oe, ref_e), f"shape={tuple(oe.shape)}")
    except Exception as e:
        check("T8d extract_outliers col", False, f"EXC {type(e).__name__} {e}")


def main():
    tests = [t1_import, t2_igemm, t3_blockwise, t4_4bit, t5_quantiles, t6_optim, t7_linear8bit, t8_transform]
    for t in tests:
        try:
            t()
        except Exception:
            print(f"[FAIL] {t.__name__} uncaught:\n{traceback.format_exc()}", flush=True)
            RESULTS.append((t.__name__, "FAIL", "uncaught"))
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    print(f"\n== SUMMARY: {n_pass} PASS / {n_fail} FAIL / {len(RESULTS)} total")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())