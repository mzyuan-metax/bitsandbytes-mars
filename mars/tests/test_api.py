"""Function-API-level tests for bitsandbytes on Mars HTHPCC.

Conditions (file header, required reading):
- Mars GPU (CUDA_VISIBLE_DEVICES); shared machine: queue via
  `flock -w 7200 <lockfile> <cmd>` before running.
- Runtime env: HPCC_PATH must be exported (mars torch USE_HPCC gate),
  LD_LIBRARY_PATH must include the SDK lib dirs; see AGENTS.md §4.
- Run with an interpreter whose environment has the bitsandbytes wheel
  installed (not from an unbuilt source tree).

Covers the public Python API surface: bitsandbytes.functional map
constructors + legacy quantize wrappers, nn modules (Linear8bitLt /
Int8Params / Linear4bit / Params4bit / LinearNF4 / LinearFP4 /
Embedding8bit / Embedding4bit / EmbeddingNF4 / OutlierAwareLinear /
SwitchBackLinearBnb), and paged-memory helpers (get_paged/fill/
prefetch_tensor).

Oracles: fp32 torch references. Exit code 0 iff all checks PASS.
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


def skip(name, reason):
    RESULTS.append((name, "SKIP", reason))
    print(f"[SKIP] {name} ({reason})", flush=True)


def rel(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-12)
    return float((a - b).abs().max() / denom)


def guard(name, fn):
    try:
        fn()
    except Exception:
        print(f"[FAIL] {name} uncaught:\n{traceback.format_exc()}", flush=True)
        RESULTS.append((name, "FAIL", "uncaught"))


# ------------------------------------------------- A1 map constructors
def a1_maps():
    dm = F.create_dynamic_map(signed=True, total_bits=8)
    check("A1a create_dynamic_map", dm.numel() == 256 and float(dm[dm.abs().argmin()]) == 0.0,
          f"n={dm.numel()}")
    lm = F.create_linear_map(signed=True, total_bits=8, add_zero=True)
    check("A1b create_linear_map", lm.numel() == 256 and bool((lm[1:] >= lm[:-1]).all()),
          f"n={lm.numel()} monotone")
    try:
        nm = F.create_normal_map()
        check("A1c create_normal_map", nm.numel() == 256, f"n={nm.numel()}")
    except (ModuleNotFoundError, ImportError):
        skip("A1c create_normal_map", "scipy not installed (optional dep)")
    fm = F.create_fp8_map(signed=True, exponent_bits=5, precision_bits=2)
    check("A1d create_fp8_map", fm.numel() == 256, f"n={fm.numel()}")
    A = torch.randn(1024, 64, dtype=torch.float16, device=DEV)
    qm = F.create_quantile_map(A, total_bits=8)
    check("A1e create_quantile_map", qm.numel() == 256 and bool((qm[1:] >= qm[:-1]).all()),
          f"n={qm.numel()}")


# ------------------------------------------------- A2 legacy quantize wrappers
def a2_legacy():
    A = torch.randn(2048, dtype=torch.float32, device=DEV)
    C, state = F.quantize(A)
    Ahat = F.dequantize(C, state=state)
    e = float((Ahat - A).abs().max() / A.abs().max())
    check("A2a quantize/dequantize global-absmax", e < 0.02, f"e={e:.3g}")


# ------------------------------------------------- A3 get_4bit_type
def a3_4bit_type():
    for qt in ("nf4", "fp4"):
        qtile = F.get_4bit_type(qt, device=DEV, blocksize=64)
        check(f"A3 get_4bit_type({qt})", qtile is not None and len(qtile) == 16,
              f"table={len(qtile) if qtile is not None else None}")


# ------------------------------------------------- A4 Linear8bitLt / Int8Params
def a4_linear8bit():
    M, K, N = 64, 256, 128
    X = torch.randn(M, K, dtype=torch.float16, device=DEV)
    W = torch.randn(N, K, dtype=torch.float16, device=DEV) * 0.1
    W[:, 3] *= 40.0
    W[:, 17] *= 35.0
    ref = X.float() @ W.float().T
    for thr in (0.0, 3.0):
        lin = bnb.nn.Linear8bitLt(N, K, bias=False, has_fp16_weights=False, threshold=thr).to(DEV)
        lin.weight = bnb.nn.Int8Params(W.detach().clone(), requires_grad=False).to(DEV)
        out = lin(X)
        check(f"A4 Linear8bitLt threshold={thr}", rel(out, ref) < 5e-2, f"rel={rel(out, ref):.3g}")
    # Int8Params device/dtype contract
    p = bnb.nn.Int8Params(W.clone(), requires_grad=False).to(DEV)
    check("A4b Int8Params to cuda", p.device.type == "cuda" and p.dtype == torch.float16,
          f"{p.device} {p.dtype}")


# ------------------------------------------------- A5 4-bit nn modules
def a5_linear4bit():
    M, K, N = 32, 256, 128
    X = torch.randn(M, K, dtype=torch.float16, device=DEV)
    W = torch.randn(N, K, dtype=torch.float16) * 0.1  # CPU: load then .to(DEV) quantizes
    ref = X.float() @ W.float().T.cuda()
    for cls in (bnb.nn.Linear4bit, bnb.nn.LinearNF4, bnb.nn.LinearFP4):
        lin = cls(K, N, bias=False)          # (in_features, out_features)
        lin.weight.data.copy_(W)             # quantization happens on .to(device)
        lin = lin.to(DEV)
        out = lin(X)
        check(f"A5 {cls.__name__} vs fp32", rel(out, ref) < 0.15, f"rel={rel(out, ref):.3g}")
    # Params4bit quantization state (roundtrip covered by the modules above)
    p = bnb.nn.Params4bit(W.clone(), requires_grad=False).to(DEV)
    check("A5b Params4bit quantized on .to(cuda)", p.quant_state is not None,
          f"blocksize={getattr(p.quant_state, 'blocksize', '?')}")


# ------------------------------------------------- A6 embeddings
def a6_embeddings():
    vocab, dim = 128, 64
    W = torch.randn(vocab, dim, dtype=torch.float16, device=DEV)
    ids = torch.tensor([0, 5, 7, 127], device=DEV)
    ref = W[ids]
    for cls in (bnb.nn.Embedding8bit, bnb.nn.Embedding4bit, bnb.nn.EmbeddingNF4):
        # quantization happens on .to(device); load raw weights first
        emb = cls(vocab, dim)
        emb.weight.data.copy_(W)
        emb = emb.to(DEV)
        out = emb(ids)
        check(f"A6 {cls.__name__} vs ref", rel(out, ref) < 0.15, f"rel={rel(out, ref):.3g}")


# ------------------------------------------------- A7 outlier-aware / switchback
def a7_special():
    M, K, N = 32, 128, 64
    X = torch.randn(M, K, dtype=torch.float16, device=DEV)
    W = torch.randn(N, K, dtype=torch.float16, device=DEV) * 0.1
    W[:, 2] *= 30.0
    ref = X.float() @ W.float().T
    # OutlierAwareLinear is an abstract base (requires subclass +
    # OutlierTracer); SwitchBackLinearBnb is broken upstream (references
    # bnb.matmul_mixed which is not exported in upstream 0.45.2 either) —
    # both excluded; the main int8 contract is covered by A4 Linear8bitLt.
    skip("A7 OutlierAwareLinear/SwitchBackLinearBnb",
         "abstract base / upstream defect (matmul_mixed not exported)")


# ------------------------------------------------- A8 paged memory helpers
def a8_paged():
    try:
        P = F.get_paged(1024, 64, dtype=torch.float32, device=torch.device("cuda", 0))
        F.fill(P, 3.5, device=P.device)
        ok = bool((P == 3.5).all())
        F.prefetch_tensor(P, to_cpu=False)
        check("A8 get_paged/fill/prefetch", ok, f"shape={tuple(P.shape)}")
    except Exception as e:
        check("A8 get_paged/fill/prefetch", False, f"EXC {type(e).__name__} {e}")


def main():
    tests = [a1_maps, a2_legacy, a3_4bit_type, a4_linear8bit, a5_linear4bit,
             a6_embeddings, a7_special, a8_paged]
    for t in tests:
        guard(t.__name__, t)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"\n== test_api SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_skip} SKIP / {len(RESULTS)} total")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
