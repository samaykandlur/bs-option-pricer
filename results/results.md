## Cross-validation (S=100, T=1, r=5%, vol=20%)

| Option | K | Black-Scholes | Binomial (2000 steps) | Monte Carlo (1M paths) +/- 95% CI | BS inside MC CI? |
|---|---|---|---|---|---|
| call | 80 | 24.5888 | 24.5885 | 24.5883 +/- 0.0017 | yes |
| call | 90 | 16.6994 | 16.6997 | 16.7010 +/- 0.0024 | yes |
| call | 100 | 10.4506 | 10.4496 | 10.4503 +/- 0.0054 | yes |
| call | 110 | 6.0401 | 6.0407 | 6.0382 +/- 0.0044 | yes |
| call | 120 | 3.2475 | 3.2478 | 3.2479 +/- 0.0023 | yes |
| put | 80 | 0.6872 | 0.6869 | 0.6867 +/- 0.0017 | yes |
| put | 90 | 2.3101 | 2.3103 | 2.3117 +/- 0.0024 | yes |
| put | 100 | 5.5735 | 5.5725 | 5.5733 +/- 0.0054 | yes |
| put | 110 | 10.6753 | 10.6759 | 10.6734 +/- 0.0044 | yes |
| put | 120 | 17.3950 | 17.3953 | 17.3954 +/- 0.0023 | yes |

Max |binomial - BS| = 0.00100. BS inside every MC 95% CI: True.

Variance reduction at 1M paths: std error 0.01473 -> 0.00275 (about 29x fewer paths for the same accuracy).

Implied vol: 1998 random options, max abs error 2.3e-07, median 4 / max 15 iterations, 0.62 ms per solve.

Vectorised Black-Scholes: 1,000,000 prices in 0.094 s.
