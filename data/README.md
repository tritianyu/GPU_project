# Power-flow data

The six files below are unmodified numeric MATPOWER v2 cases from the
[MATPOWER 8.1 release](https://github.com/MATPOWER/matpower/releases/tag/8.1).
Their header comments retain their source, conversion history, warnings and
citation requests. The upstream [license notice](https://github.com/MATPOWER/matpower/blob/8.1/LICENSE)
is included as LICENSE.matpower. It explicitly excludes case data from the
MATPOWER code license. Preserve the individual notices.

| Case | Source file |
|---|---|
| IEEE 118 | [case118.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case118.m) |
| IEEE 300 | [case300.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case300.m) |
| PEGASE 1354 | [case1354pegase.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case1354pegase.m) |
| PEGASE 2869 | [case2869pegase.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case2869pegase.m) |
| PEGASE 9241 | [case9241pegase.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case9241pegase.m) |
| PEGASE 13659 | [case13659pegase.m](https://github.com/MATPOWER/matpower/blob/8.1/data/case13659pegase.m) |

SHA256SUMS records the local checksums of the downloaded files and license.
Run `(cd data && sha256sum -c SHA256SUMS)` after transfer.

The IEEE cases originate in the [University of Washington archive](https://labs.ece.uw.edu/pstca/).
PEGASE provides fictitious benchmark networks for research. Its file headers request
citations to [Josz et al.](https://arxiv.org/abs/1603.01533) and
[Fliscounakis et al.](https://doi.org/10.1109/TPWRS.2013.2251015).
Both are included in the report.

The additional check3.m is a hand-constructed reference-bus unit test.
Its only active path runs through the reference. It is separate from the
six-case experimental set and from the upstream file checksums.
