#!/usr/bin/env python3
"""Generates the CUDA kernels (PTX text) in engine/src/gpu_ptx/. The generated files are committed; run this only to change a kernel:

  python3 engine/tools/gen_ptx.py

Kernel (one per weight format): out[t][r] = sum over 32-element blocks b of  int_dot(W[r][b], Xq[t][b]) * (ws[r][b] * xs[t][b]),
accumulated in block order with separate multiply and add, so the result is bit-identical to the scalar CPU kernel.
A thread block computes a 64-row x 64-token tile with 256 threads, each thread 4 rows x 4 tokens. Per block of 32 elements the tile's
weights, activations and scales are staged in shared memory (rows padded against bank conflicts), then dp4a (int8 dot of 4) does the work.
q4 weights are kept as packed nibbles (stored +8); the +8 is removed with  sum(nibble*a) - 8*sum(a).
"""
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "gpu_ptx")


def gen(q4):
    L = []
    cnt = {"r": 0, "d": 0, "f": 0, "p": 0}

    def R():
        cnt["r"] += 1
        return f"%r{cnt['r']}"

    def D():
        cnt["d"] += 1
        return f"%rd{cnt['d']}"

    def F():
        cnt["f"] += 1
        return f"%f{cnt['f']}"

    def P():
        cnt["p"] += 1
        return f"%p{cnt['p']}"

    e = L.append
    name = "matmul_q4" if q4 else "matmul_q8"
    wb = 16 if q4 else 32            # weight bytes per 32-element block
    wst = 5 if q4 else 9             # shared-memory words per weight row (data words + 1 padding)
    wdata = wb // 4                  # data words per row per block
    e(".version 7.0\n.target sm_61\n.address_size 64\n")
    e(f".visible .entry {name}(\n  .param .u64 pw, .param .u64 pws, .param .u64 pxq, .param .u64 pxs, .param .u64 py,\n"
      "  .param .u32 rows, .param .u32 nb, .param .u32 tokens)\n{")
    e("  .reg .pred %p<64>;\n  .reg .b32 %r<1200>;\n  .reg .b64 %rd<120>;\n  .reg .f32 %f<200>;")
    e(f"  .shared .align 16 .b32 sw[{64 * wst}];\n  .shared .align 16 .b32 sx[{64 * 9}];\n  .shared .align 16 .f32 sws[64];\n  .shared .align 16 .f32 sxs[64];")
    pw, pws, pxq, pxs, py = D(), D(), D(), D(), D()
    for reg, n in ((pw, "pw"), (pws, "pws"), (pxq, "pxq"), (pxs, "pxs"), (py, "py")):
        e(f"  ld.param.u64 {reg}, [{n}];")
    rows, nb, toks = R(), R(), R()
    for reg, n in ((rows, "rows"), (nb, "nb"), (toks, "tokens")):
        e(f"  ld.param.u32 {reg}, [{n}];")
    tid, tx, ty, cx, cy, rowbase, tokbase = R(), R(), R(), R(), R(), R(), R()
    e(f"  mov.u32 {tid}, %tid.x;\n  and.b32 {tx}, {tid}, 15;\n  shr.u32 {ty}, {tid}, 4;\n  mov.u32 {cx}, %ctaid.x;\n  mov.u32 {cy}, %ctaid.y;")
    e(f"  shl.b32 {tokbase}, {cx}, 6;\n  shl.b32 {rowbase}, {cy}, 6;")
    swb, sxb, swsb, sxsb = R(), R(), R(), R()
    e(f"  mov.u32 {swb}, sw;\n  mov.u32 {sxb}, sx;\n  mov.u32 {swsb}, sws;\n  mov.u32 {sxsb}, sxs;")
    ones, mask = R(), R()
    e(f"  mov.u32 {ones}, 0x01010101;\n  mov.u32 {mask}, 0x0F0F0F0F;")
    nbw, nbx, nbs = R(), R(), R()  # bytes per row of weights, of activations, of scales
    e(f"  mul.lo.u32 {nbw}, {nb}, {wb};\n  shl.b32 {nbx}, {nb}, 5;\n  shl.b32 {nbs}, {nb}, 2;")

    def load_item(base, rowlim, tile, bytes_per_row, ptrbase, idx, shbase, stride, wd_mask, shift):
        """One 32-bit word of a tile row per call: returns (pointer reg, valid pred, shared address reg)."""
        rl, wdw, g, pv, off, ptr, sa, t1 = R(), R(), R(), P(), D(), D(), R(), R()
        e(f"  shr.u32 {rl}, {idx}, {shift};\n  and.b32 {wdw}, {idx}, {wd_mask};\n  add.u32 {g}, {tile}, {rl};\n  setp.lt.u32 {pv}, {g}, {rowlim};")
        e(f"  mul.wide.u32 {off}, {g}, {bytes_per_row};\n  add.u64 {ptr}, {ptrbase}, {off};\n  mul.wide.u32 {off}, {wdw}, 4;\n  add.u64 {ptr}, {ptr}, {off};")
        e(f"  mad.lo.u32 {t1}, {rl}, {stride}, {wdw};\n  shl.b32 {t1}, {t1}, 2;\n  add.u32 {sa}, {shbase}, {t1};")
        return ptr, pv, sa

    items = []  # (ptr, pred, shared addr, step bytes)
    if q4:
        w_idx = [tid]
        for idx in w_idx:
            p, pv, sa = load_item(None, rows, rowbase, nbw, pw, idx, swb, wst, 3, 2)
            items.append((p, pv, sa, wb))
    else:
        for add in (0, 256):
            idx = R()
            e(f"  add.u32 {idx}, {tid}, {add};")
            p, pv, sa = load_item(None, rows, rowbase, nbw, pw, idx, swb, wst, 7, 3)
            items.append((p, pv, sa, wb))
    for add in (0, 256):
        idx = R()
        e(f"  add.u32 {idx}, {tid}, {add};")
        p, pv, sa = load_item(None, toks, tokbase, nbx, pxq, idx, sxb, 9, 7, 3)
        items.append((p, pv, sa, 32))
    # scales: threads 0..63 load weight scales, 64..127 activation scales
    sc = []
    for lo, tile, lim, base, shb in ((0, rowbase, rows, pws, swsb), (64, tokbase, toks, pxs, sxsb)):
        loc, g, pr, pin, off, ptr, sa, t1 = R(), R(), P(), P(), D(), D(), R(), R()
        e(f"  sub.u32 {loc}, {tid}, {lo};\n  setp.ge.u32 {pr}, {tid}, {lo};\n  setp.lt.u32 {pin}, {loc}, 64;\n  and.pred {pin}, {pin}, {pr};")
        e(f"  add.u32 {g}, {tile}, {loc};\n  setp.lt.u32 {pr}, {g}, {lim};\n  and.pred {pr}, {pr}, {pin};")
        e(f"  mul.wide.u32 {off}, {g}, {nbs};\n  add.u64 {ptr}, {base}, {off};\n  shl.b32 {t1}, {loc}, 2;\n  add.u32 {sa}, {shb}, {t1};")
        sc.append((ptr, pin, pr, sa))
    acc = [[F() for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            e(f"  mov.f32 {acc[i][j]}, 0f00000000;")
    b = R()
    e(f"  mov.u32 {b}, 0;\nLOOP:\n  setp.ge.u32 %p63, {b}, {nb};\n  @%p63 bra END;")
    for ptr, pv, sa, step in items:
        v = R()
        e(f"  mov.u32 {v}, 0;\n  @{pv} ld.global.u32 {v}, [{ptr}];\n  st.shared.u32 [{sa}], {v};")
    for ptr, pin, pr, sa in sc:
        v = F()
        e(f"  mov.f32 {v}, 0f00000000;\n  @{pr} ld.global.f32 {v}, [{ptr}];\n  @{pin} st.shared.f32 [{sa}], {v};")
    e("  bar.sync 0;")
    # compute
    w = []
    for i in range(4):
        base = R()
        e(f"  mad.lo.u32 {base}, {ty}, {4 * wst * 4}, {swb};\n  add.u32 {base}, {base}, {i * wst * 4};")
        ws_ = []
        for k in range(wdata):
            r_ = R()
            e(f"  ld.shared.u32 {r_}, [{base}+{k * 4}];")
            ws_.append(r_)
        w.append(ws_)
    x = []
    for j in range(4):
        base = R()
        e(f"  mad.lo.u32 {base}, {tx}, {4 * 9 * 4}, {sxb};\n  add.u32 {base}, {base}, {j * 9 * 4};")
        xs_ = []
        for k in range(8):
            r_ = R()
            e(f"  ld.shared.u32 {r_}, [{base}+{k * 4}];")
            xs_.append(r_)
        x.append(xs_)
    wsc, xsc = [], []
    for i in range(4):
        a_, f_ = R(), F()
        e(f"  mad.lo.u32 {a_}, {ty}, 16, {swsb};\n  ld.shared.f32 {f_}, [{a_}+{i * 4}];")
        wsc.append(f_)
    for j in range(4):
        a_, f_ = R(), F()
        e(f"  mad.lo.u32 {a_}, {tx}, 16, {sxsb};\n  ld.shared.f32 {f_}, [{a_}+{j * 4}];")
        xsc.append(f_)
    if q4:
        lohi = []
        for i in range(4):
            lo, hi = [], []
            for k in range(4):
                l_, h_ = R(), R()
                e(f"  and.b32 {l_}, {w[i][k]}, {mask};\n  shr.u32 {h_}, {w[i][k]}, 4;\n  and.b32 {h_}, {h_}, {mask};")
                lo.append(l_)
                hi.append(h_)
            lohi.append((lo, hi))
        sa = []
        for j in range(4):
            s_ = R()
            e(f"  mov.s32 {s_}, 0;")
            for k in range(8):
                e(f"  dp4a.s32.s32 {s_}, {ones}, {x[j][k]}, {s_};")
            sa.append(s_)
    for i in range(4):
        for j in range(4):
            s_ = R()
            e(f"  mov.s32 {s_}, 0;")
            if q4:
                lo, hi = lohi[i]
                for k in range(4):
                    e(f"  dp4a.s32.s32 {s_}, {lo[k]}, {x[j][k]}, {s_};\n  dp4a.s32.s32 {s_}, {hi[k]}, {x[j][k + 4]}, {s_};")
                e(f"  mad.lo.s32 {s_}, {sa[j]}, -8, {s_};")
            else:
                for k in range(8):
                    e(f"  dp4a.s32.s32 {s_}, {w[i][k]}, {x[j][k]}, {s_};")
            t_, sf, p_ = F(), F(), F()
            e(f"  mul.rn.f32 {t_}, {wsc[i]}, {xsc[j]};\n  cvt.rn.f32.s32 {sf}, {s_};\n  mul.rn.f32 {p_}, {sf}, {t_};\n  add.rn.f32 {acc[i][j]}, {acc[i][j]}, {p_};")
    e("  bar.sync 0;")
    for ptr, pv, sa, step in items:
        e(f"  add.u64 {ptr}, {ptr}, {step};")
    for ptr, pin, pr, sa in sc:
        e(f"  add.u64 {ptr}, {ptr}, 4;")
    e(f"  add.u32 {b}, {b}, 1;\n  bra LOOP;\nEND:")
    # store: y[tok * rows + row]
    for i in range(4):
        row, pr = R(), P()
        e(f"  mad.lo.u32 {row}, {ty}, 4, {rowbase};\n  add.u32 {row}, {row}, {i};\n  setp.lt.u32 {pr}, {row}, {rows};")
        for j in range(4):
            tk, pt, idx, off, ad = R(), P(), R(), D(), D()
            e(f"  mad.lo.u32 {tk}, {tx}, 4, {tokbase};\n  add.u32 {tk}, {tk}, {j};\n  setp.lt.u32 {pt}, {tk}, {toks};\n  and.pred {pt}, {pt}, {pr};")
            e(f"  mad.lo.u32 {idx}, {tk}, {rows}, {row};\n  mul.wide.u32 {off}, {idx}, 4;\n  add.u64 {ad}, {py}, {off};\n  @{pt} st.global.f32 [{ad}], {acc[i][j]};")
    e("  ret;\n}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for q4, fn in ((False, "matmul_q8.ptx"), (True, "matmul_q4.ptx")):
        open(os.path.join(OUT, fn), "w").write(gen(q4))
        print("wrote", fn)
