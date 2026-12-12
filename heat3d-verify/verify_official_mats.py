"""Verify exact entry-by-entry parity against official ARCH-COMP Heat3D .mat models + negative control."""
from fractions import Fraction as F
import struct
import subprocess
import urllib.request
import zlib


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def read_el(buf: bytes, pos: int):
    tag1, tag2 = struct.unpack_from("<II", buf, pos)
    if (tag1 >> 16) != 0:
        return tag1 & 0xFFFF, buf[pos + 4 : pos + 4 + (tag1 >> 16)], pos + 8
    dtype, nbytes = tag1, tag2
    pad = (8 - (nbytes % 8)) % 8
    return dtype, buf[pos + 8 : pos + 8 + nbytes], pos + 8 + nbytes + pad


def load_mat_A(fname: str):
    url = (
        "https://gitlab.com/api/v4/projects/goranf%2FARCH-COMP/repository/files/"
        f"2026%2FAFF%2Fcora%2Fcode%2Fcora%2Fmodels%2FCora%2Fheat3D%2F{fname}/raw?ref=master"
    )
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
        data = r.read()
    pos = 128
    while pos + 8 <= len(data):
        dtype, val, pos = read_el(data, pos)
        if dtype == 15:
            val = zlib.decompress(val)
            dtype, val, _ = read_el(val, 0)
        if dtype == 14:
            p = 0
            _, flags, p = read_el(val, p)
            f0, _ = struct.unpack_from("<II", flags, 0)
            mclass = f0 & 0xFF
            _, dims, p = read_el(val, p)
            nrows, ncols = struct.unpack_from("<ii", dims, 0)
            _, name_b, p = read_el(val, p)
            name = name_b.decode("ascii", "ignore")
            if name != "A":
                continue
            entries = {}
            if mclass == 6:
                _, pr_b, p = read_el(val, p)
                pr = struct.unpack(f"<{len(pr_b)//8}d", pr_b)
                for col in range(ncols):
                    for row in range(nrows):
                        v = pr[col * nrows + row]
                        if v != 0.0:
                            entries[(row, col)] = v
            elif mclass == 5:
                _, ir_b, p = read_el(val, p)
                _, jc_b, p = read_el(val, p)
                _, pr_b, p = read_el(val, p)
                ir = struct.unpack(f"<{len(ir_b)//4}i", ir_b)
                jc = struct.unpack(f"<{len(jc_b)//4}i", jc_b)
                pr = struct.unpack(f"<{len(pr_b)//8}d", pr_b)
                for col in range(ncols):
                    for k in range(jc[col], jc[col + 1]):
                        entries[(ir[k], col)] = pr[k]
            return nrows, entries
    raise RuntimeError(f"Matrix A not found in {fname}")


def build_exact_A(m: int):
    a = F((m + 1) ** 2, 100)
    rob = a * F(1, 2 * m + 3)
    N = m**3
    entries = {}
    for z in range(m):
        for y in range(m):
            for x in range(m):
                i = x + y * m + z * m * m
                diag = F(0)
                for nx, ny, nz in ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z), (x, y, z - 1), (x, y, z + 1)):
                    if 0 <= nx < m and 0 <= ny < m and 0 <= nz < m:
                        j = nx + ny * m + nz * m * m
                        entries[(i, j)] = float(a)
                        diag -= a
                if x == m - 1:
                    diag -= rob
                entries[(i, i)] = float(diag)
    return N, entries


def main() -> None:
    for fname, m in (("heat5.mat", 5), ("heat10.mat", 10), ("heat20.mat", 20)):
        N_mat, A_mat = load_mat_A(fname)
        N_ref, A_ref = build_exact_A(m)
        check(N_mat == N_ref, f"{fname}: dimension mismatch {N_mat} vs {N_ref}")
        check(A_mat.keys() == A_ref.keys(), f"{fname}: sparsity pattern mismatch")
        max_diff = max(abs(A_mat[k] - A_ref[k]) for k in A_ref)
        check(max_diff < 1e-13, f"{fname}: max_diff={max_diff} >= 1e-13")
        print(f"OFFICIAL PARITY PASS: {fname} (N={N_mat}, nnz={len(A_mat)}, max_abs_diff={max_diff:.3e})")

    # Negative control: tightening safe threshold below true peak MUST fail cleanly with exit code 2!
    import os
    gpu_bin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heat3d_gpu")
    if os.path.exists(gpu_bin):
        neg = subprocess.run([gpu_bin, "--case", "HEAT01", "--safe-bound", "0.10350"], capture_output=True, text=True)
        check(neg.returncode == 2 and "FAIL" in neg.stdout, f"negative control failed: rc={neg.returncode} out={neg.stdout}")
        print("NEGATIVE CONTROL PASS: heat3d_gpu rejected unsafe threshold 0.10350 < 0.10369885 (rc=2).")

    print("ALL OFFICIAL MATRIX CHECKS PASSED.")


if __name__ == "__main__":
    main()
