#!/usr/bin/env python3
"""
Script sinh du lieu lon cho ca 2 bai toan (luu mac dinh vao data/large_*, duoc .gitignore bo qua):
  - kmeans: Sinh N diem D chieu gom K cum Gaussian blobs (phang, dinh dang CSV khong header/co header).
  - dot:    Sinh 2 vector do dai N (a, b) dang CSV 2 cot.
"""

import argparse
from pathlib import Path
import numpy as np


def generate_kmeans_csv(
    out_path: Path,
    n: int,
    d: int,
    k: int,
    seed: int,
    cluster_std: float,
    center_box: float,
    with_header: bool,
    chunk_size: int = 100_000,
) -> None:
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-center_box, center_box, size=(k, d))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(f"x{j}" for j in range(d)) if with_header else ""

    with out_path.open("w", encoding="utf-8") as f:
        if with_header:
            f.write(header + "\n")

        written = 0
        while written < n:
            cur = min(chunk_size, n - written)
            labels = rng.integers(0, k, size=cur)
            pts = centers[labels] + rng.normal(0.0, cluster_std, size=(cur, d))
            np.savetxt(f, pts, delimiter=",", fmt="%.6f")
            written += cur


def generate_dot_csv(
    out_path: Path,
    n: int,
    seed: int,
    with_header: bool,
    chunk_size: int = 250_000,
) -> None:
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        if with_header:
            f.write("a,b\n")

        written = 0
        while written < n:
            cur = min(chunk_size, n - written)
            pairs = rng.uniform(-1.0, 1.0, size=(cur, 2))
            np.savetxt(f, pairs, delimiter=",", fmt="%.8f")
            written += cur


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh du lieu CSV co lon cho Dot Product va K-Means."
    )
    parser.add_argument("--task", choices=["kmeans", "dot"], default="kmeans")
    parser.add_argument("--n", type=int, default=1_000_000, help="So diem / do dai vector")
    parser.add_argument("--d", type=int, default=8, help="So chieu (cho kmeans)")
    parser.add_argument("--k", type=int, default=16, help="So cum (cho kmeans)")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngau nhien co dinh")
    parser.add_argument("--std", type=float, default=1.0, help="Do lech chuan moi cum")
    parser.add_argument("--box", type=float, default=20.0, help="Pham vi tam cum [-box, box]")
    parser.add_argument("--no-header", action="store_true", help="Khong ghi dong tieu de")
    parser.add_argument("--out", type=Path, default=None, help="Duong dan file CSV dau ra")
    args = parser.parse_args()

    if args.n <= 0 or args.d <= 0 or args.k <= 0:
        raise ValueError("--n, --d, --k phai > 0")

    root_dir = Path(__file__).resolve().parent.parent
    with_header = not args.no_header

    if args.task == "kmeans":
        out_path = args.out or (
            root_dir / "data" / f"large_kmeans_N{args.n}_D{args.d}_K{args.k}.csv"
        )
        generate_kmeans_csv(
            out_path, args.n, args.d, args.k, args.seed, args.std, args.box, with_header
        )
        print(f"[OK] Da sinh du lieu K-Means: {out_path} (N={args.n}, D={args.d}, K={args.k})")
        print(f"     Chay thu: build\\kmeans.exe --input \"{out_path}\" --k {args.k}")
    else:
        out_path = args.out or (root_dir / "data" / f"large_dot_N{args.n}.csv")
        generate_dot_csv(out_path, args.n, args.seed, with_header)
        print(f"[OK] Da sinh du lieu Dot Product: {out_path} (N={args.n})")


if __name__ == "__main__":
    main()
