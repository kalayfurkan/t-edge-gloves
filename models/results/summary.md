# Results

Written by `run.py`, do not edit. A number is how many test recordings the model named right in that round. The number in front of a
model is its folder. Every single answer: `answers.csv`.

| Model | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Round 6 | Round 7 | Round 8 | Round 9 | Round 10 | Average | All rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Fused DTW | 46 | 49 | 46 | 49 | 47 | 41 | 45 | 44 | 46 | 48 | 46.1 | 461 of 500 = 92.2% |
| 2 DTW and convolution, averaged | 49 | 50 | 50 | 49 | 50 | 50 | 48 | 48 | 48 | 50 | 49.2 | 492 of 500 = 98.4% |
| 3 DTW, finger values limited to 0-1 | 47 | 48 | 47 | 48 | 47 | 49 | 47 | 45 | 45 | 48 | 47.1 | 471 of 500 = 94.2% |
| 4 Convolution | 49 | 50 | 50 | 49 | 50 | 48 | 48 | 48 | 48 | 50 | 49.0 | 490 of 500 = 98.0% |
| 5 Trees | 49 | 50 | 50 | 50 | 50 | 47 | 47 | 45 | 47 | 49 | 48.4 | 484 of 500 = 96.8% |
| 6 The recorder's first DTW | 46 | 48 | 46 | 46 | 46 | 47 | 46 | 43 | 44 | 45 | 45.7 | 457 of 500 = 91.4% |
| 7 Fable's model | 50 | 50 | 49 | 50 | 50 | 49 | 47 | 48 | 47 | 50 | 49.0 | 490 of 500 = 98.0% |
| 8 Astra Fuse-R | 50 | 50 | 50 | 49 | 49 | 50 | 48 | 49 | 48 | 50 | 49.3 | 493 of 500 = 98.6% |
| 9 Astra DBA-Scale | 49 | 49 | 49 | 49 | 49 | 50 | 48 | 49 | 46 | 50 | 48.8 | 488 of 500 = 97.6% |
| *Test recordings* | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | | |
| *Training recordings* | 463 | 495 | 495 | 495 | 495 | 495 | 495 | 495 | 495 | 495 | | |

## Misread recordings

The numbers are the folders of the models that gave this answer.

| Round | Word | Person | Recording | Read as |
|---|---|---|---|---|
| 1 | better | fuat | better_fuat_20261230_203034 | best (1) |
| 1 | eat_1 | fuat | eat_1_fuat_20261230_210553 | money_2 (1) |
| 1 | hot | furkan | hot_furkan_20261229_222733 | dont_like (1 2 3 4 5 6) |
| 1 | my | furkan | my_furkan_20261229_222042 | please (1) |
| 1 | let_me_see | fuat | let_me_see_fuat_20261230_211509 | see (3 6 9) |
| 1 | think_ponder | fuat | think_ponder_fuat_20261230_205002 | boy (3 6) |
| 1 | like | furkan | like_furkan_20261229_222532 | dont_like (6) |
| 2 | must | furkan | must_furkan_20261229_202515 | should (1 3 6) |
| 2 | understand | furkan | understand_furkan_20261229_203605 | should (3) |
| 2 | three | furkan | three_furkan_20261229_203316 | let_me_see (6) |
| 2 | please | furkan | please_furkan_20261230_181424 | my (9) |
| 3 | always | furkan | always_furkan_20261230_181119 | something (1) |
| 3 | money_2 | furkan | money_2_furkan_20261229_222158 | eat_1 (1 3 6) |
| 3 | oh_I_see | fuat | oh_I_see_fuat_20261223_012258 | I_love_you (1) |
| 3 | toothbrush-ca | furkan | toothbrush-ca_furkan_20261229_203509 | boy (1) |
| 3 | eat_1 | furkan | eat_1_furkan_20261229_130243 | wrong_1 (3) |
| 3 | let_me_see | fuat | let_me_see_fuat_20261229_113836 | see (3 6) |
| 3 | deaf_1 | furkan | deaf_1_furkan_20261229_200730 | point_index (6) |
| 3 | my | furkan | my_furkan_20261229_202550 | please (6) |
| 3 | hold | furkan | hold_furkan_20261228_153536 | eat_1 (7) |
| 3 | better | furkan | better_furkan_20261229_223720 | best (9) |
| 4 | best | fuat | best_fuat_20261228_180349 | better (1) |
| 4 | dont_like | furkan | dont_like_furkan_20261229_223221 | hot (2 3 4 6 8 9) |
| 4 | my | furkan | my_furkan_20261226_151643 | thank_you (3 6) |
| 4 | see | furkan | see_furkan_20261226_151827 | let_me_see (6) |
| 4 | soon_1 | fuat | soon_1_fuat_20261224_224118 | friday (6) |
| 5 | always | furkan | always_furkan_20261229_223851 | one (1) |
| 5 | let_me_see | furkan | let_me_see_furkan_20261228_153740 | three (1 3 6) |
| 5 | something | furkan | something_furkan_20261229_221359 | tell (1), one (6) |
| 5 | money_2 | furkan | money_2_furkan_20261229_202423 | eat_1 (3 6) |
| 5 | think_ponder | furkan | think_ponder_furkan_20261229_203226 | water (3) |
| 5 | one | fuat | one_fuat_20261230_185644 | tell (6) |
| 5 | see | fuat | see_fuat_20261224_154820 | water (8 9) |
| 6 | always | furkan | always_furkan_20261229_125755 | tell (1) |
| 6 | best | furkan | best_furkan_20261230_181151 | better (1 4 5 7) |
| 6 | eat_1 | furkan | eat_1_furkan_20261229_223035 | wrong_1 (1) |
| 6 | friday | furkan | friday_furkan_20261229_130427 | soon_1 (1 6) |
| 6 | let_me_see | furkan | let_me_see_furkan_20261226_151318 | see (1) |
| 6 | me | furkan | me_furkan_20261226_151502 | we (1 6) |
| 6 | money_2 | furkan | money_2_furkan_20261231_151418 | dog (1 5) |
| 6 | point_index | furkan | point_index_furkan_20261231_144903 | me (1 5) |
| 6 | something | fuat | something_fuat_20261230_210431 | always (1) |
| 6 | better | furkan | better_furkan_20261229_125907 | best (3 4 6) |
| 7 | better | fuat | better_fuat_20261224_202100 | best (1 3 5 7) |
| 7 | dog | fuat | dog_fuat_20261229_113543 | money_2 (1 2 5 8 9) |
| 7 | oh_I_see | fuat | oh_I_see_fuat_20261223_010805 | I_love_you (1) |
| 7 | something | furkan | something_furkan_20261229_125720 | eat_1 (1), always (4 7) |
| 7 | tomorrow | furkan | tomorrow_furkan_20261226_152330 | better (1 2 3 4 5 6 7 8 9) |
| 7 | must | furkan | must_furkan_20261228_154220 | toothbrush-ca (3 6) |
| 7 | always | fuat | always_fuat_20261229_112921 | something (6) |
| 7 | see | fuat | see_fuat_20261224_215915 | let_me_see (6) |
| 8 | best | furkan | best_furkan_20261229_200458 | better (1 2 3 4 5 6 7) |
| 8 | better | furkan | better_furkan_20261228_151958 | best (1 2 3 5) |
| 8 | deaf_1 | furkan | deaf_1_furkan_20261226_150539 | see (1), one (3 6), point_index (4 5 7 8 9) |
| 8 | something | furkan | something_furkan_20261229_202937 | eat_1 (1) |
| 8 | soon_1 | fuat | soon_1_fuat_20261224_194323 | thank_you (1 6) |
| 8 | think_ponder | furkan | think_ponder_furkan_20261228_154858 | toothbrush-ca (1 3 5 6) |
| 8 | see | fuat | see_fuat_20261229_114109 | let_me_see (3 6) |
| 8 | money_2 | furkan | money_2_furkan_20261230_181353 | hold (5) |
| 8 | my | fuat | my_fuat_20261224_224046 | please (6) |
| 8 | tell | fuat | tell_fuat_20261230_185340 | one (6) |
| 9 | always | furkan | always_furkan_20261229_200412 | something (1 7) |
| 9 | best | furkan | best_furkan_20261229_125843 | better (1 2 3 4 5 7 8 9) |
| 9 | point_index | furkan | point_index_furkan_20261229_202759 | deaf_1 (1 2 3 4 5 6 7 8 9) |
| 9 | think_ponder | furkan | think_ponder_furkan_20261229_221021 | boy (1 5) |
| 9 | let_me_see | furkan | let_me_see_furkan_20261229_201909 | three (3 6) |
| 9 | like | furkan | like_furkan_20261226_151447 | please (3), my (6) |
| 9 | must | furkan | must_furkan_20261226_151612 | should (3 6) |
| 9 | better | furkan | better_furkan_20261228_230121 | best (6) |
| 9 | please | furkan | please_furkan_20261229_221702 | my (6 9) |
| 9 | I_love_you | furkan | I_love_you_furkan_20261226_151230 | where (9) |
| 10 | money_2 | furkan | money_2_furkan_20261231_144829 | dog (1) |
| 10 | oh_I_see | fuat | oh_I_see_fuat_20261223_005009 | I_love_you (1) |
| 10 | see | furkan | see_furkan_20261229_202837 | let_me_see (3 6) |
| 10 | who | furkan | who_furkan_20261226_152514 | understand (3 6) |
| 10 | deaf_1 | furkan | deaf_1_furkan_20261229_125942 | tomorrow (5) |
| 10 | dog | furkan | dog_furkan_20261229_200757 | money_2 (6) |
| 10 | let_me_see | fuat | let_me_see_fuat_20261226_002310 | see (6) |
| 10 | please | furkan | please_furkan_20261229_202706 | my (6) |
