| Method | Exact (100) | Functional (100) | Exact (10) | Functional (10) | Median evaluations to an exact solve |
|---|---|---|---|---|---|
| GP (no seeding) | 18.3 (16–20) | 47.3 (46–50) | 3.7 (3–5) | 6.0 (4–8) | 2,387 |
| GP + 100 random seeds (control) | 28.0 (25–33) | 63.3 (61–65) | 5.7 (5–7) | 7.3 (7–8) | 1,888 |
| GP + 10 model seeds (2%) | 48.0 (46–50) | 74.3 (71–78) | 7.3 (7–8) | 8.7 (8–9) | 744 |
| GP + 100 model seeds (20%) | 48.0 (47–49) | 74.7 (71–79) | 7.7 (7–8) | 8.7 (8–9) | 744 |
| Model alone (best of 256) | 38.0 (38–38) | 47.3 (46–48) | 7.0 (7–7) | 7.0 (7–7) | 221 |

| Comparison | Metric | Difference (equations) | 95% CI | Better / worse | Wilcoxon p |
|---|---|---|---|---|---|
| gp+nn20 vs gp | exact | +29.7 | [+22.3, +37.0] | 44 / 0 | 4.1e-09 |
| gp+nn20 vs gp | functional | +27.3 | [+20.7, +34.0] | 50 / 2 | 7.7e-10 |
| gp+nn2 vs gp | exact | +29.7 | [+22.3, +37.0] | 43 / 0 | 6.2e-09 |
| gp+nn2 vs gp | functional | +27.0 | [+20.3, +33.7] | 49 / 3 | 1.4e-09 |
| gp+nn20 vs gp+rand20 | exact | +20.0 | [+13.7, +26.3] | 34 / 1 | 2.9e-07 |
| gp+nn20 vs gp+rand20 | functional | +11.3 | [+5.0, +17.7] | 28 / 7 | 0.0011 |
| gp+rand20 vs gp | exact | +9.7 | [+5.0, +14.7] | 21 / 3 | 0.0002 |
| gp+rand20 vs gp | functional | +16.0 | [+10.0, +22.3] | 38 / 8 | 6.4e-06 |
