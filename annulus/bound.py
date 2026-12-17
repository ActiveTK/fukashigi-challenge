#!/usr/bin/env python3
import sys
from math import isqrt, log2


def read(path):
    rows = [x.split() for x in open(path) if x.strip()]
    f = [int(x) for x in rows[-1]]
    if len(f) != 11:
        sys.exit("bound: %s is not a strip --norm record" % path)
    return f[0], f[1], f[2], f[3:]


def main():
    a = read(sys.argv[1])
    b = read(sys.argv[2]) if len(sys.argv) > 2 else a
    if a[1] != b[1]:
        sys.exit("bound: strip heights differ")
    sq = sum(v * v for v in a[3]) * sum(v * v for v in b[3]) << (2 * (a[2] + b[2]))
    u = isqrt(sq)
    if u * u < sq:
        u += 1
    print("# strips %dx%d and %dx%d vertices, board %dx%d, log2 %.9f" % (a[0], a[1], b[0], b[1], a[0] + b[0], a[1], log2(u)))
    print(u)


if __name__ == "__main__":
    main()
