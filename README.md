# fukashigi-challenge

English | [日本語](README.ja.md)

CUDA code for counting self-avoiding paths between opposite corners of an n × n grid ([OEIS A007764](https://oeis.org/A007764)), using frontier-based dynamic programming. In Japan the problem is famous from the 2012 video ["Time with class! Let's count!"](https://www.youtube.com/watch?v=Q4gTV4r0zRs) (フカシギの数え方). This project is a collaboration with <a href="https://kicky.jet9.app/">Kicky1618</a>.

Blog post (Japanese): https://note.activetk.jp/etc/fukashigi-challenge

## a(28): 27 × 27 squares

a(28) has 177 digits:

`109276227781641438773140825189073366698375750781415234587430038568878817805240411721164792545279603174461792609953735587143587104229597918313325900312636283963930548312008024064`

Computed on one node with eight H200 GPUs (NVLink).

### To check the result

The program counts paths modulo primes, and the full value is recovered with the Chinese remainder theorem. a(28) uses the 38 largest primes below 2^16. Dropping any one of them gives the same value.

Primes and residues ([log](results/27/res.txt)):

```
(65521, 12487), (65519, 24264), (65497, 3401), (65479, 51408), (65449, 8106), (65447, 13070), (65437, 63994), (65423, 26953), (65419, 34735), (65413, 34390), (65407, 23191), (65393, 15409), (65381, 7090), (65371, 59907), (65357, 2053), (65353, 47099), (65327, 57527), (65323, 43367), (65309, 51526), (65293, 44297), (65287, 30597), (65269, 53729), (65267, 8896), (65257, 55831), (65239, 57622), (65213, 6270), (65203, 43200), (65183, 8069), (65179, 24373), (65173, 32648), (65171, 62988), (65167, 35046), (65147, 727), (65141, 9452), (65129, 3596), (65123, 4732), (65119, 2328), (65111, 44134)
```

To rebuild a(28) from the residues:

```
make
./build/fukashigi-cpu --crt results/27/res.txt
```

The output should match [results/27/report.txt](results/27/report.txt). The binary used for the run is in the [27x27 release](https://github.com/ActiveTK/fukashigi-challenge/releases/tag/27x27).

## a(29): 28 × 28 squares

a(29) has 190 digits:

`2092263800717127401902212100591675801163858901489181744233338255925945060611149035421292060631998830879666669397221426393793359965861363809896850862595043920193495374549205797267603038013016`

The 41 primes were split across these nodes, all with NVLink:

- 65521 and 65519 through 65407 (11 primes): two nodes with eight B300 GPUs each
- 65393: one node with eight H200 GPUs
- the other 29: one node with eight B300 GPUs

### To check the result

Same method as a(28), with the 41 largest primes below 2^16. Dropping any one of them gives the same value.

Primes and residues ([log](results/28/res.txt)):

```
(65521, 61582), (65519, 42858), (65497, 54564), (65479, 58153), (65449, 9496), (65447, 63110), (65437, 24324), (65423, 1120), (65419, 1612), (65413, 39093), (65407, 22905), (65393, 9604), (65381, 4848), (65371, 2779), (65357, 16173), (65353, 53427), (65327, 33399), (65323, 6079), (65309, 60327), (65293, 10972), (65287, 34161), (65269, 65191), (65267, 2136), (65257, 52776), (65239, 16538), (65213, 25625), (65203, 8397), (65183, 762), (65179, 29526), (65173, 40943), (65171, 63890), (65167, 53432), (65147, 53419), (65141, 34176), (65129, 56167), (65123, 58811), (65119, 5323), (65111, 55883), (65101, 15315), (65099, 31732), (65089, 30988)
```

To rebuild a(29) from the residues:

```
make
./build/fukashigi-cpu --crt results/28/res.txt
```

The output should match [results/28/report.txt](results/28/report.txt). The binary used for the run is in the [28x28 release](https://github.com/ActiveTK/fukashigi-challenge/releases/tag/28x28).
