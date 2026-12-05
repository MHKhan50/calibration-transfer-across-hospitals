## Without target labels (whole target hospital)

| Model | Site | n | Prevalence | Method | Brier | ECE | Mean risk − rate | Slope |
|---|---|---|---|---|---|---|---|---|
| logistic | Cleveland | 303 | 0.46 | none | 0.158 | 0.086 | +0.068 | 0.97 |
| logistic | Cleveland | 303 | 0.46 | source-platt | 0.162 | 0.102 | +0.082 | 1.22 |
| logistic | Cleveland | 303 | 0.46 | source-isotonic | 0.180 | 0.122 | +0.090 | 0.92 |
| logistic | Hungary | 294 | 0.36 | none | 0.147 | 0.132 | +0.132 | 1.02 |
| logistic | Hungary | 294 | 0.36 | source-platt | 0.158 | 0.162 | +0.162 | 1.31 |
| logistic | Hungary | 294 | 0.36 | source-isotonic | 0.159 | 0.154 | +0.148 | 1.15 |
| logistic | Switzerland | 123 | 0.93 | none | 0.185 | 0.298 | -0.298 | 0.68 |
| logistic | Switzerland | 123 | 0.93 | source-platt | 0.191 | 0.319 | -0.319 | 0.80 |
| logistic | Switzerland | 123 | 0.93 | source-isotonic | 0.186 | 0.306 | -0.306 | 0.63 |
| logistic | VA Long Beach | 200 | 0.74 | none | 0.165 | 0.100 | -0.014 | 0.61 |
| logistic | VA Long Beach | 200 | 0.74 | source-platt | 0.164 | 0.081 | -0.021 | 0.66 |
| logistic | VA Long Beach | 200 | 0.74 | source-isotonic | 0.157 | 0.074 | -0.015 | 0.63 |
| random_forest | Cleveland | 303 | 0.46 | none | 0.168 | 0.110 | +0.087 | 1.37 |
| random_forest | Cleveland | 303 | 0.46 | source-platt | 0.170 | 0.119 | +0.094 | 1.40 |
| random_forest | Cleveland | 303 | 0.46 | source-isotonic | 0.185 | 0.139 | +0.101 | 1.07 |
| random_forest | Hungary | 294 | 0.36 | none | 0.156 | 0.142 | +0.142 | 1.20 |
| random_forest | Hungary | 294 | 0.36 | source-platt | 0.162 | 0.162 | +0.157 | 1.23 |
| random_forest | Hungary | 294 | 0.36 | source-isotonic | 0.169 | 0.167 | +0.146 | 1.00 |
| random_forest | Switzerland | 123 | 0.93 | none | 0.178 | 0.315 | -0.315 | 1.07 |
| random_forest | Switzerland | 123 | 0.93 | source-platt | 0.191 | 0.332 | -0.332 | 1.06 |
| random_forest | Switzerland | 123 | 0.93 | source-isotonic | 0.189 | 0.322 | -0.319 | 0.89 |
| random_forest | VA Long Beach | 200 | 0.74 | none | 0.172 | 0.099 | -0.059 | 0.66 |
| random_forest | VA Long Beach | 200 | 0.74 | source-platt | 0.174 | 0.109 | -0.046 | 0.55 |
| random_forest | VA Long Beach | 200 | 0.74 | source-isotonic | 0.176 | 0.100 | -0.041 | 0.52 |

## With n labelled target patients (200 random draws; median Brier on the remaining patients; share of draws that beat no recalibration in brackets)

### logistic

| Site | n | none | intercept | temperature | platt | isotonic |
|---|---|---|---|---|---|---|
| Cleveland | 10 | 0.158 | 0.159 (47%) | 0.165 (9%) | 0.187 (12%) | 0.192 (4%) |
| Cleveland | 25 | 0.158 | 0.154 (71%) | 0.160 (16%) | 0.159 (45%) | 0.168 (9%) |
| Cleveland | 50 | 0.158 | 0.154 (82%) | 0.159 (28%) | 0.155 (62%) | 0.165 (22%) |
| Cleveland | 100 | 0.158 | 0.152 (92%) | 0.158 (30%) | 0.152 (83%) | 0.158 (55%) |
| Hungary | 10 | 0.148 | 0.131 (76%) | 0.154 (4%) | 0.156 (38%) | 0.157 (32%) |
| Hungary | 25 | 0.147 | 0.128 (94%) | 0.149 (5%) | 0.132 (80%) | 0.145 (55%) |
| Hungary | 50 | 0.148 | 0.127 (98%) | 0.148 (12%) | 0.127 (98%) | 0.138 (82%) |
| Hungary | 100 | 0.145 | 0.124 (99%) | 0.146 (18%) | 0.124 (98%) | 0.131 (92%) |
| Switzerland | 10 | 0.186 | 0.067 (100%) | 0.193 (17%) | 0.069 (98%) | 0.069 (98%) |
| Switzerland | 25 | 0.186 | 0.059 (100%) | 0.187 (32%) | 0.062 (100%) | 0.067 (100%) |
| Switzerland | 50 | 0.187 | 0.059 (100%) | 0.187 (46%) | 0.061 (100%) | 0.066 (100%) |
| VA Long Beach | 10 | 0.165 | 0.173 (26%) | 0.168 (36%) | 0.189 (16%) | 0.195 (6%) |
| VA Long Beach | 25 | 0.165 | 0.170 (36%) | 0.165 (48%) | 0.170 (36%) | 0.177 (12%) |
| VA Long Beach | 50 | 0.165 | 0.167 (55%) | 0.162 (63%) | 0.163 (58%) | 0.167 (34%) |
| VA Long Beach | 100 | 0.165 | 0.167 (54%) | 0.162 (70%) | 0.161 (70%) | 0.165 (52%) |

### random_forest

| Site | n | none | intercept | temperature | platt | isotonic |
|---|---|---|---|---|---|---|
| Cleveland | 10 | 0.168 | 0.167 (51%) | 0.175 (12%) | 0.186 (30%) | 0.192 (13%) |
| Cleveland | 25 | 0.168 | 0.161 (78%) | 0.170 (19%) | 0.161 (68%) | 0.174 (20%) |
| Cleveland | 50 | 0.169 | 0.160 (89%) | 0.169 (28%) | 0.158 (86%) | 0.167 (50%) |
| Cleveland | 100 | 0.168 | 0.159 (96%) | 0.168 (39%) | 0.155 (98%) | 0.161 (79%) |
| Hungary | 10 | 0.157 | 0.142 (75%) | 0.162 (16%) | 0.161 (44%) | 0.164 (35%) |
| Hungary | 25 | 0.156 | 0.137 (93%) | 0.158 (34%) | 0.141 (86%) | 0.146 (68%) |
| Hungary | 50 | 0.157 | 0.136 (99%) | 0.157 (42%) | 0.137 (98%) | 0.140 (94%) |
| Hungary | 100 | 0.155 | 0.134 (98%) | 0.156 (37%) | 0.133 (98%) | 0.134 (96%) |
| Switzerland | 10 | 0.179 | 0.067 (100%) | 0.186 (8%) | 0.068 (100%) | 0.069 (100%) |
| Switzerland | 25 | 0.179 | 0.055 (100%) | 0.181 (12%) | 0.060 (100%) | 0.065 (100%) |
| Switzerland | 50 | 0.180 | 0.054 (100%) | 0.180 (21%) | 0.056 (100%) | 0.063 (100%) |
| VA Long Beach | 10 | 0.172 | 0.174 (45%) | 0.179 (10%) | 0.190 (20%) | 0.199 (5%) |
| VA Long Beach | 25 | 0.172 | 0.171 (64%) | 0.175 (18%) | 0.175 (44%) | 0.186 (15%) |
| VA Long Beach | 50 | 0.171 | 0.169 (80%) | 0.172 (17%) | 0.168 (65%) | 0.174 (40%) |
| VA Long Beach | 100 | 0.172 | 0.167 (87%) | 0.172 (37%) | 0.165 (78%) | 0.170 (58%) |

