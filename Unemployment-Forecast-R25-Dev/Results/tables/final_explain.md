
### Q1 share of |Shapley| by horizon (without 2020-21)
| input group | h=1 | h=2 | h=3 | h=4 |
|---|---|---|---|---|
| own unemployment history | 6% | 9% | 12% | 10% |
| youth and prime-age unemployment | 7% | 5% | 5% | 6% |
| participation and employment | 8% | 9% | 9% | 10% |
| long-term unemployment share | 5% | 6% | 6% | 6% |
| education composition | 13% | 14% | 15% | 17% |
| unemployment by education | 19% | 19% | 19% | 22% |
| labour-market flows | 18% | 20% | 21% | 23% |
| regime flags (break, COVID) | 3% | 4% | 4% | 6% |
| country identity | 22% | 15% | 10% | 0% |

### Q2 share by country group, h=1
| input group | Europe | Balkans | Pacific Alliance | Other Latin America |
|---|---|---|---|---|
| own unemployment history | 5% | 10% | 5% | 4% |
| youth and prime-age unemployment | 7% | 11% | 4% | 3% |
| participation and employment | 8% | 8% | 11% | 10% |
| long-term unemployment share | 4% | 6% | 7% | 13% |
| education composition | 13% | 5% | 16% | 19% |
| unemployment by education | 16% | 30% | 24% | 21% |
| labour-market flows | 23% | 11% | 0% | 0% |
| regime flags (break, COVID) | 3% | 2% | 3% | 9% |
| country identity | 22% | 17% | 29% | 20% |

### Q2 share by country group, h=4
| input group | Europe | Balkans | Pacific Alliance | Other Latin America |
|---|---|---|---|---|
| own unemployment history | 9% | 23% | 10% | 4% |
| youth and prime-age unemployment | 6% | 6% | 4% | 4% |
| participation and employment | 9% | 9% | 15% | 14% |
| long-term unemployment share | 5% | 8% | 10% | 14% |
| education composition | 17% | 8% | 22% | 22% |
| unemployment by education | 20% | 26% | 34% | 28% |
| labour-market flows | 28% | 13% | 0% | 0% |
| regime flags (break, COVID) | 5% | 6% | 5% | 13% |
| country identity | 0% | 0% | 0% | 0% |

### Q3 COVID folds against the others
| input group | other folds h=1 | 2020-21 h=1 | other folds h=4 | 2020-21 h=4 |
|---|---|---|---|---|
| own unemployment history | 6% | 6% | 10% | 12% |
| youth and prime-age unemployment | 7% | 10% | 6% | 9% |
| participation and employment | 8% | 6% | 10% | 9% |
| long-term unemployment share | 5% | 6% | 6% | 10% |
| education composition | 13% | 11% | 17% | 22% |
| unemployment by education | 19% | 15% | 22% | 21% |
| labour-market flows | 18% | 8% | 23% | 13% |
| regime flags (break, COVID) | 3% | 5% | 6% | 4% |
| country identity | 22% | 33% | 0% | 0% |

### Q4 Spearman(Shapley value, 4-quarter change of the group's own variable at the origin), without 2020-21
| input group (variable) | h=1 | h=4 | n |
|---|---|---|---|
| own unemployment history (une15) | +0.24 | +0.18 | 973 |
| youth and prime-age unemployment (une1524) | +0.07 | +0.11 | 972 |
| participation and employment (part15) | +0.13 | +0.11 | 973 |
| long-term unemployment share (ltu12) | +0.01 | -0.05 | 879 |
| unemployment by education (une_bas) | +0.19 | +0.19 | 970 |
| education composition (share_adv) | +0.06 | +0.08 | 970 |

### Q5 post-hoc country graph from attribution profiles
similarity stability, folds 2012-16 vs 2017-22: corr 0.40 (25 countries)
cluster 1: CHL (Pac), COL (Pac), DOM (Oth), MEX (Pac), MNE (Bal), PER (Pac), SRB (Bal), URY (Oth)
cluster 2: AUT (Eur), BEL (Eur), CHE (Eur), DEU (Eur), FIN (Eur), SWE (Eur)
cluster 3: CYP (Eur), CZE (Eur), GRC (Eur), HUN (Eur), LTU (Eur), NLD (Eur), POL (Eur), PRT (Eur), ROU (Eur), SVN (Eur)
cluster 4: ITA (Eur), MKD (Bal), NOR (Eur), TUR (Eur)

### Q6 what the deep part adds (post-hoc reading), without 2020-21
| h | var share skip | deep | seasonal | MAE full | MAE without deep | MAE without seasonal |
|---|---|---|---|---|---|---|
| 1 | 3% | 22% | 76% | 0.412 | 0.456 | 0.606 |
| 2 | 1% | 41% | 58% | 0.554 | 0.612 | 0.752 |
| 3 | 7% | 61% | 32% | 0.616 | 0.746 | 0.765 |
| 4 | 1% | 99% | 0% | 0.632 | 1.000 | 0.632 |
deep term helps most where (MAE without deep - full, h=4, by group): {'Europe': 0.418, 'Balkans': 0.472, 'Pacific Alliance': 0.096, 'Other Latin America': 0.197}

### Q7 post-hoc Hamiltonian reading of the flows (European origins with flows, without 2020-21)
n=169; median |affinity| 0.602; median spectral gap 0.103
Spearman with |phi_flows| h=1 -0.08, h=4 -0.04; with signed phi_flows h=1 +0.03, h=4 +0.01  [|circulation affinity|]
Spearman with |phi_flows| h=1 +0.09, h=4 +0.06; with signed phi_flows h=1 -0.01, h=4 +0.01  [circulation affinity (signed)]
Spearman with |phi_flows| h=1 -0.48, h=4 -0.46; with signed phi_flows h=1 -0.53, h=4 -0.49  [relaxation rate (spectral gap)]
