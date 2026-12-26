# Positive quadrature rules on the sphere: degrees 33, 42 and 43

Cyrus White (whiteshade15)

Three quadrature rules on the unit sphere S² with positive weights. To our knowledge, each uses fewer points than the best rule previously published for its degree.

| Degree | Points | Symmetry | Best earlier value we found | Source |
|---|---|---|---|---|
| 33 | **376** | inversion | 380 | Popov 2019 [2], repeated in [3] |
| 42 | **618** | D3 rotations | 619 | Gräf's rules, Zenodo copy [5] |
| 43 | **634** | inversion | 660 | Popov 2023 [4] |

Popov's tables in [1], [2] and [3] stop at degree 35. Gräf's main table [6] does not list degrees 33, 42 or 43. We may have missed a table; corrections are welcome.

## What these are, and are not

These are numerical solutions in double precision, not exact proofs that such rules exist, and we do not claim that they are optimal. In a separate 40-digit check, the largest residual over all required degrees is below 3e-15.

## Files

- `rules/degree<d>_<N>.txt`: one point per line, `x y z weight`, 17 significant digits. The weights sum to 1; multiply them by 4π for the surface integral.
- `verify.py`: the check, which shares no code with the search. Run `python3 verify.py rules/degree33_376.txt` (needs mpmath, under two minutes per file).
- `search/`: the search code. Run `python3 search.py 60 S2:33::0:188 D3:42:00:0:103 S2:43::0:317` in that folder (needs numpy and scipy).

## Method

Choose a symmetry group, count the free parameters against the number of invariant polynomials to get a target number of points, start from random points spread out by repulsion, then solve the moment equations by Levenberg-Marquardt.

## License

[CC BY 4.0](LICENSE): you may share and adapt this work, including commercially, if you credit Cyrus White (whiteshade15).

## References

1. A. S. Popov, Cubature formulas on a sphere invariant under the dihedral group of rotations with inversion D5d, Sib. Electron. Math. Rep. 15 (2018), 389–396. doi:10.17377/semi.2018.15.035
2. A. S. Popov, Cubature formulas on a sphere that are invariant under the transformations of the dihedral group of rotations with inversion D3d, Sib. Electron. Math. Rep. 16 (2019), 1196–1204. doi:10.33048/semi.2019.16.081
3. A. S. Popov, Cubature formulas on the sphere that are invariant under the transformations of the dihedral groups of rotations with inversion, Sib. Electron. Math. Rep. 18 (2021), 703–709. doi:10.33048/semi.2021.18.050
4. A. S. Popov, Search for the best cubature formulas on the sphere invariant under the icosahedral rotation group, Numer. Anal. Appl. 16 (2023). doi:10.1134/S1995423923040067
5. Efficient spherical quadrature rules with positive weights (rules by M. Gräf), Zenodo (2023). https://zenodo.org/records/10042399
6. M. Gräf, Quadrature rules on manifolds, TU Chemnitz. https://www-user.tu-chemnitz.de/~potts/workgroup/graef/quadrature/index.php.en
   See also M. Gräf, Efficient Algorithms for the Computation of Optimal Quadrature Points on Riemannian Manifolds, PhD thesis, TU Chemnitz (2013).
