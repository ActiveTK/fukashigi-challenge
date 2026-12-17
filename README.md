# fukashigi-challenge

English | [日本語](README.ja.md)

CUDA code for counting self-avoiding paths between opposite corners of an n × n grid ([OEIS A007764](https://oeis.org/A007764)), using frontier-based dynamic programming. In Japan the problem is famous from the 2012 video ["Time with class! Let's count!"](https://www.youtube.com/watch?v=Q4gTV4r0zRs) (フカシギの数え方). This project is a collaboration with <a href="https://kicky.jet9.app/">Kicky1618</a> and [Shymohn](https://x.com/Shymohn).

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

## a(30): 29 × 29 squares

a(30) has 204 digits:

`121918849493826580814851893964542517391333410993245184501909993235306345448525347320298105061089091669322734800655304425377818460188615824395170991897986666817620128680983171105720279986134590253947473100`

Computed with the program in [annulus/](annulus/), written by Shymohn, on H100 and RTX 5090 GPUs.

### To check the result

a(30) is rebuilt with the Chinese remainder theorem from its residues modulo the 42 largest primes below 2^16 and 253, together with a(30) ≡ 0 (mod 4), which follows from the symmetry of the square. The product of these moduli is larger than the upper bound for a(30) in [results/29/bound.txt](results/29/bound.txt), so the value is unique. The residues modulo 251, 247, 63997, 63977 and 63949 serve as checks; the last three were computed separately on three RTX 5090 GPUs. All of them agree with the value.

Moduli and residues ([log](results/29/res.txt)):

```
(65521, 10284), (65519, 55975), (65497, 41180), (65479, 59106), (65449, 2419), (65447, 63054), (65437, 40129), (65423, 3823), (65419, 41977), (65413, 41310), (65407, 28515), (65393, 14703), (65381, 36975), (65371, 16977), (65357, 9347), (65353, 60853), (65327, 13376), (65323, 10136), (65309, 2623), (65293, 32496), (65287, 9068), (65269, 55031), (65267, 16864), (65257, 62056), (65239, 10644), (65213, 43307), (65203, 32199), (65183, 45267), (65179, 15489), (65173, 17423), (65171, 23721), (65167, 51201), (65147, 53820), (65141, 33652), (65129, 45355), (65123, 6649), (65119, 1895), (65111, 65070), (65101, 24907), (65099, 54632), (65089, 34434), (65071, 55843), (253, 177)
```

Residues used as checks:

```
(251, 19), (247, 128), (63997, 1246), (63977, 37147), (63949, 29850)
```

To rebuild a(30) from the residues:

```
make
./build/fukashigi-cpu --crt results/29/res.txt --assume 4:0 --check 251,247,63997,63977,63949 --bound results/29/bound.txt
```

The output should match [results/29/report.txt](results/29/report.txt). To recompute the upper bound:

```
g++ -std=c++20 -O3 -DNDEBUG -fopenmp -o build/strip annulus/src/strip.cpp -ldl -pthread
./build/strip 15 30 --norm | tail -n 1 > build/strip_15_30.txt
python3 annulus/bound.py build/strip_15_30.txt
```

The output should match [results/29/bound.txt](results/29/bound.txt). The program used for the residues modulo 63997, 63977 and 63949 is in the [29x29 release](https://github.com/ActiveTK/fukashigi-challenge/releases/tag/29x29).

## a(31): 30 × 30 squares

a(31) has 218 digits:

`21621676277912147751550351153060332081241479991194732860685231877691001712038824014752804689052338729390932897321225318221764078209871106211483598714626625257020940061625173543382839473838055785119679262601576847913708`

Computed with the program in [annulus/](annulus/) on 36 GPUs: 28 RTX 5090 and 8 RTX 4090.

### To check the result

a(31) is rebuilt with the Chinese remainder theorem from its residues modulo the 45 largest primes below 2^16 and 253, together with a(31) ≡ 0 (mod 2): reflecting a path in the main diagonal pairs the paths whose first step goes right with those whose first step goes down. The product of these moduli is larger than the upper bound for a(31) in [results/30/bound.txt](results/30/bound.txt), so the value is unique. The residues modulo 251 and 247 serve as checks and agree with the value.

Moduli and residues ([log](results/30/res.txt)):

```
(65521, 49422), (65519, 22924), (65497, 31367), (65479, 12338), (65449, 18471), (65447, 47896), (65437, 38872), (65423, 59709), (65419, 7058), (65413, 62393), (65407, 60353), (65393, 26127), (65381, 41268), (65371, 44997), (65357, 57306), (65353, 35861), (65327, 37035), (65323, 34829), (65309, 23050), (65293, 44223), (65287, 5977), (65269, 6791), (65267, 42554), (65257, 693), (65239, 6279), (65213, 55173), (65203, 38789), (65183, 35712), (65179, 33665), (65173, 3319), (65171, 6542), (65167, 51285), (65147, 28137), (65141, 16021), (65129, 15222), (65123, 45194), (65119, 61366), (65111, 38644), (65101, 24065), (65099, 17560), (65089, 22445), (65071, 39637), (65063, 62808), (65053, 8322), (65033, 51747), (253, 228)
```

Residues used as checks:

```
(251, 148), (247, 113)
```

To rebuild a(31) from the residues:

```
make
./build/fukashigi-cpu --crt results/30/res.txt --assume 2:0 --check 251,247 --bound results/30/bound.txt
```

The output should match [results/30/report.txt](results/30/report.txt). To recompute the upper bound:

```
g++ -std=c++20 -O3 -DNDEBUG -fopenmp -o build/strip annulus/src/strip.cpp -ldl -pthread
./build/strip 15 31 --norm | tail -n 1 > build/strip_15_31.txt
./build/strip 16 31 --norm | tail -n 1 > build/strip_16_31.txt
python3 annulus/bound.py build/strip_15_31.txt build/strip_16_31.txt
```

The output should match [results/30/bound.txt](results/30/bound.txt). The program used for all residues is in the [30x30 release](https://github.com/ActiveTK/fukashigi-challenge/releases/tag/30x30).
