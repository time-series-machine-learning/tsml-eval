# STRIDER on LSSH-98: rolling one-step forecasts

Files expected 392, found 392, missing 0.
Files without 30 origins: 0.

Naive recomputed against stored Naive MSE: largest relative difference 7.3e-14.

## Mean ranks with the 12 stored methods (98 series, methods complete on all: STRIDER, d-STRIDER, STRIDER-RankSplit, d-STRIDER-RankSplit)

**MSE** (98 series)

| Method | Mean rank |
|---|---|
| d-DrCIF | 5.38 |
| d-QUANT | 5.64 |
| SCUM | 6.17 |
| Ridge | 6.52 |
| d-STRIDER-RankSplit | 7.80 |
| AutoARIMA | 7.88 |
| AutoETS | 8.00 |
| d-STRIDER | 8.04 |
| STRIDER-RankSplit | 8.26 |
| QUANT | 8.60 |
| Naive | 8.78 |
| STRIDER | 8.88 |
| d-TimeCNN | 9.67 |
| DrCIF | 10.04 |
| NBeats | 11.38 |
| TimeCNN | 14.97 |

**MAE** (98 series)

| Method | Mean rank |
|---|---|
| d-DrCIF | 4.64 |
| d-QUANT | 5.15 |
| SCUM | 6.34 |
| Ridge | 6.78 |
| AutoARIMA | 7.64 |
| AutoETS | 7.69 |
| d-STRIDER-RankSplit | 7.83 |
| Naive | 7.84 |
| d-STRIDER | 8.04 |
| QUANT | 8.64 |
| STRIDER-RankSplit | 8.90 |
| STRIDER | 9.34 |
| d-TimeCNN | 9.77 |
| DrCIF | 10.74 |
| NBeats | 11.40 |
| TimeCNN | 15.27 |

**sMAPE** (STRIDER methods and Naive only: sMAPE is not stored for the other methods)

| Method | Mean rank |
|---|---|
| Naive | 2.45 |
| d-STRIDER-RankSplit | 2.97 |
| d-STRIDER | 3.12 |
| STRIDER-RankSplit | 3.14 |
| STRIDER | 3.32 |

## MAE relative to Naive, geometric mean over series

| Method | Relative MAE |
|---|---|
| d-DrCIF | 0.724 |
| d-QUANT | 0.734 |
| Ridge | 0.827 |
| SCUM | 0.849 |
| d-STRIDER-RankSplit | 0.868 |
| d-STRIDER | 0.879 |
| QUANT | 0.903 |
| AutoETS | 0.928 |
| AutoARIMA | 0.939 |
| STRIDER-RankSplit | 0.967 |
| STRIDER | 0.973 |
| d-TimeCNN | 0.985 |
| Naive | 1.000 |
| DrCIF | 1.052 |
| NBeats | 1.384 |
| TimeCNN | 6.297 |

## Pairwise on MSE: wins/losses, geometric mean MSE ratio, Wilcoxon on log ratio (unadjusted)

| Method | Against | Lower MSE on | Higher on | Left out (MSE 0) | MSE ratio | p |
|---|---|---|---|---|---|---|
| d-STRIDER | d-DrCIF | 28 | 70 | 0 | 1.373 | 3.16e-09 |
| d-STRIDER | d-QUANT | 26 | 72 | 0 | 1.369 | 5.4e-08 |
| d-STRIDER | Ridge | 40 | 58 | 0 | 1.135 | 0.0255 |
| d-STRIDER | SCUM | 42 | 56 | 0 | 1.037 | 0.145 |
| d-STRIDER | Naive | 54 | 44 | 0 | 0.682 | 0.0367 |
| d-STRIDER-RankSplit | d-DrCIF | 27 | 71 | 0 | 1.341 | 4.25e-08 |
| d-STRIDER-RankSplit | d-QUANT | 25 | 73 | 0 | 1.338 | 5.85e-08 |
| d-STRIDER-RankSplit | Ridge | 35 | 63 | 0 | 1.109 | 0.0204 |
| d-STRIDER-RankSplit | SCUM | 38 | 60 | 0 | 1.014 | 0.163 |
| d-STRIDER-RankSplit | Naive | 52 | 46 | 0 | 0.666 | 0.0451 |
| STRIDER | d-STRIDER | 47 | 51 | 0 | 1.147 | 0.0519 |
| STRIDER-RankSplit | d-STRIDER-RankSplit | 44 | 54 | 0 | 1.156 | 0.0601 |
| d-STRIDER-RankSplit | d-STRIDER | 60 | 38 | 0 | 0.977 | 0.0239 |
| STRIDER-RankSplit | STRIDER | 65 | 33 | 0 | 0.985 | 0.0507 |

## Series where a STRIDER method has higher MSE than Ridge or Naive

- STRIDER worse than Naive on 51: m4_monthly_dataset_T26710 (10.74x), traffic_hourly_dataset_T5 (6.18x), electricity_hourly_dataset_T3 (3.77x), traffic_hourly_dataset_T1 (3.60x), m4_monthly_dataset_T17051 (3.55x), wind_farms_minutely_dataset_without_missing_values_T4 (3.50x), m4_monthly_dataset_T47915 (3.30x), m4_daily_dataset_T3597 (2.56x), weather_dataset_T2 (2.49x), saugeenday_dataset_T1 (2.38x), m4_daily_dataset_T1605 (2.35x), wind_farms_minutely_dataset_without_missing_values_T1 (2.33x), m4_monthly_dataset_T37238 (2.24x), weather_dataset_T1 (2.14x), m4_monthly_dataset_T37248 (2.06x), wind_farms_minutely_dataset_without_missing_values_T3 (2.03x), m4_daily_dataset_T1 (1.69x), m4_weekly_dataset_T60 (1.65x), m4_daily_dataset_T1614 (1.63x), m4_weekly_dataset_T55 (1.57x), oikolab_weather_dataset_T3 (1.56x), oikolab_weather_dataset_T4 (1.55x), m4_daily_dataset_T1607 (1.54x), oikolab_weather_dataset_T2 (1.52x), m4_daily_dataset_T1606 (1.47x), m4_monthly_dataset_T27138 (1.39x), m4_daily_dataset_T131 (1.33x), m4_monthly_dataset_T27175 (1.27x), m4_daily_dataset_T145 (1.26x), m4_monthly_dataset_T145 (1.25x), m4_monthly_dataset_T186 (1.25x), m4_monthly_dataset_T27170 (1.23x), m4_monthly_dataset_T180 (1.22x), traffic_hourly_dataset_T4 (1.21x), solar_10_minutes_dataset_T4 (1.20x), m4_daily_dataset_T1634 (1.18x), m4_monthly_dataset_T37070 (1.18x), m4_weekly_dataset_T227 (1.16x), m4_daily_dataset_T2036 (1.16x), m4_daily_dataset_T2 (1.14x), london_smart_meters_dataset_without_missing_values_T1 (1.14x), m4_daily_dataset_T2041 (1.12x), m4_monthly_dataset_T17146 (1.12x), m4_weekly_dataset_T249 (1.11x), m4_daily_dataset_T1604 (1.10x), m4_weekly_dataset_T2 (1.06x), m4_monthly_dataset_T17132 (1.05x), m4_weekly_dataset_T1 (1.04x), m4_daily_dataset_T1650 (1.02x), m4_daily_dataset_T130 (1.02x), m4_daily_dataset_T1615 (1.01x)
- STRIDER worse than Ridge on 66: m4_hourly_dataset_T172 (8.63x), m4_weekly_dataset_T56 (8.63x), m4_monthly_dataset_T17088 (7.84x), oikolab_weather_dataset_T1 (4.70x), m4_hourly_dataset_T171 (4.17x), m4_hourly_dataset_T170 (3.88x), electricity_hourly_dataset_T3 (3.44x), australian_electricity_demand_dataset_T1 (3.23x), elecdemand_dataset_T1 (3.16x), m4_daily_dataset_T3595 (2.90x), m4_monthly_dataset_T47915 (2.80x), m4_weekly_dataset_T62 (2.63x), m4_weekly_dataset_T225 (2.52x), m4_weekly_dataset_T227 (2.47x), m4_weekly_dataset_T249 (2.47x), m4_daily_dataset_T1605 (2.34x), oikolab_weather_dataset_T3 (2.33x), m4_monthly_dataset_T17051 (2.33x), m4_daily_dataset_T3597 (2.32x), m4_monthly_dataset_T37248 (2.30x), saugeenday_dataset_T1 (2.20x), oikolab_weather_dataset_T2 (2.17x), m4_weekly_dataset_T1 (2.11x), m4_weekly_dataset_T250 (2.04x), weather_dataset_T2 (2.03x), m4_monthly_dataset_T37238 (2.02x), m4_weekly_dataset_T226 (1.86x), m4_weekly_dataset_T20 (1.83x), m4_monthly_dataset_T180 (1.79x), m4_weekly_dataset_T224 (1.73x), m4_daily_dataset_T1 (1.63x), australian_electricity_demand_dataset_T3 (1.60x), m4_weekly_dataset_T19 (1.56x), m4_daily_dataset_T1606 (1.54x), australian_electricity_demand_dataset_T2 (1.54x), traffic_hourly_dataset_T1 (1.49x), m4_monthly_dataset_T26710 (1.48x), m4_weekly_dataset_T61 (1.48x), weather_dataset_T1 (1.45x), m4_weekly_dataset_T60 (1.45x), m4_weekly_dataset_T21 (1.40x), m4_monthly_dataset_T17132 (1.36x), m4_daily_dataset_T1607 (1.34x), weather_dataset_T4 (1.33x), oikolab_weather_dataset_T4 (1.32x), solar_10_minutes_dataset_T4 (1.31x), m4_daily_dataset_T1614 (1.29x), m4_weekly_dataset_T2 (1.29x), traffic_hourly_dataset_T4 (1.28x), solar_10_minutes_dataset_T2 (1.21x), m4_daily_dataset_T2036 (1.20x), weather_dataset_T5 (1.19x), m4_weekly_dataset_T55 (1.18x), us_births_dataset_T1 (1.17x), solar_10_minutes_dataset_T3 (1.13x), electricity_hourly_dataset_T1 (1.13x), m4_daily_dataset_T1634 (1.12x), london_smart_meters_dataset_without_missing_values_T1 (1.10x), london_smart_meters_dataset_without_missing_values_T2 (1.09x), m4_daily_dataset_T131 (1.09x), m4_daily_dataset_T130 (1.08x), m4_daily_dataset_T145 (1.08x), traffic_hourly_dataset_T3 (1.06x), m4_daily_dataset_T1615 (1.01x), solar_10_minutes_dataset_T5 (1.01x), m4_monthly_dataset_T17146 (1.01x)
- d-STRIDER worse than Naive on 44: m4_monthly_dataset_T17051 (17.54x), electricity_hourly_dataset_T3 (11.68x), wind_farms_minutely_dataset_without_missing_values_T4 (5.64x), wind_farms_minutely_dataset_without_missing_values_T3 (3.97x), wind_farms_minutely_dataset_without_missing_values_T1 (3.92x), m4_monthly_dataset_T26710 (3.74x), traffic_hourly_dataset_T5 (3.68x), weather_dataset_T1 (2.27x), weather_dataset_T2 (1.83x), traffic_hourly_dataset_T1 (1.60x), m4_monthly_dataset_T47915 (1.45x), m4_daily_dataset_T1615 (1.45x), m4_monthly_dataset_T145 (1.40x), m4_daily_dataset_T1605 (1.37x), m4_monthly_dataset_T186 (1.37x), m4_daily_dataset_T6 (1.35x), traffic_hourly_dataset_T2 (1.35x), m4_daily_dataset_T2037 (1.32x), m4_monthly_dataset_T27175 (1.26x), m4_daily_dataset_T130 (1.25x), m4_monthly_dataset_T27170 (1.23x), m4_monthly_dataset_T27186 (1.22x), m4_monthly_dataset_T37070 (1.19x), m4_daily_dataset_T2036 (1.18x), saugeenday_dataset_T1 (1.18x), m4_daily_dataset_T1650 (1.18x), m4_daily_dataset_T1 (1.17x), m4_weekly_dataset_T1 (1.16x), m4_daily_dataset_T1604 (1.15x), m4_monthly_dataset_T17132 (1.15x), m4_daily_dataset_T2 (1.13x), m4_daily_dataset_T1634 (1.12x), m4_monthly_dataset_T37238 (1.12x), m4_weekly_dataset_T60 (1.11x), m4_weekly_dataset_T249 (1.11x), m4_daily_dataset_T2041 (1.08x), kdd_cup_2018_dataset_without_missing_values_T1 (1.07x), m4_daily_dataset_T145 (1.07x), m4_daily_dataset_T131 (1.05x), london_smart_meters_dataset_without_missing_values_T3 (1.05x), m4_monthly_dataset_T37248 (1.04x), m4_weekly_dataset_T55 (1.04x), m4_weekly_dataset_T2 (1.03x), m4_monthly_dataset_T17146 (1.03x)
- d-STRIDER worse than Ridge on 58: m4_monthly_dataset_T17051 (11.53x), electricity_hourly_dataset_T3 (10.66x), m4_monthly_dataset_T17088 (5.06x), m4_hourly_dataset_T171 (4.30x), m4_weekly_dataset_T250 (2.63x), m4_weekly_dataset_T249 (2.47x), m4_hourly_dataset_T172 (2.40x), m4_weekly_dataset_T1 (2.35x), m4_weekly_dataset_T61 (2.33x), m4_weekly_dataset_T20 (2.08x), electricity_hourly_dataset_T1 (2.07x), m4_daily_dataset_T3595 (1.97x), m4_weekly_dataset_T224 (1.93x), m4_weekly_dataset_T226 (1.92x), m4_weekly_dataset_T19 (1.92x), m4_weekly_dataset_T225 (1.80x), oikolab_weather_dataset_T1 (1.80x), m4_weekly_dataset_T62 (1.67x), m4_weekly_dataset_T248 (1.64x), weather_dataset_T5 (1.57x), weather_dataset_T1 (1.54x), wind_farms_minutely_dataset_without_missing_values_T4 (1.49x), weather_dataset_T2 (1.49x), m4_monthly_dataset_T17132 (1.49x), m4_hourly_dataset_T170 (1.49x), m4_daily_dataset_T1615 (1.44x), weather_dataset_T4 (1.42x), wind_farms_minutely_dataset_without_missing_values_T3 (1.40x), m4_daily_dataset_T1605 (1.37x), electricity_hourly_dataset_T2 (1.37x), us_births_dataset_T1 (1.35x), m4_monthly_dataset_T180 (1.35x), m4_weekly_dataset_T21 (1.35x), m4_daily_dataset_T130 (1.32x), australian_electricity_demand_dataset_T1 (1.30x), london_smart_meters_dataset_without_missing_values_T3 (1.29x), australian_electricity_demand_dataset_T2 (1.28x), m4_weekly_dataset_T2 (1.26x), m4_monthly_dataset_T47915 (1.24x), m4_daily_dataset_T2036 (1.22x), london_smart_meters_dataset_without_missing_values_T2 (1.20x), traffic_hourly_dataset_T3 (1.19x), sunspot_dataset_without_missing_values_T1 (1.17x), m4_daily_dataset_T2037 (1.16x), m4_monthly_dataset_T37248 (1.16x), m4_daily_dataset_T1 (1.13x), saugeenday_dataset_T1 (1.09x), m4_monthly_dataset_T27186 (1.08x), m4_daily_dataset_T1650 (1.07x), m4_daily_dataset_T1634 (1.07x), m4_daily_dataset_T6 (1.06x), kdd_cup_2018_dataset_without_missing_values_T1 (1.06x), solar_10_minutes_dataset_T4 (1.04x), pedestrian_counts_dataset_T3 (1.01x), m4_monthly_dataset_T37238 (1.01x), solar_10_minutes_dataset_T2 (1.01x), oikolab_weather_dataset_T2 (1.00x), oikolab_weather_dataset_T3 (1.00x)
- STRIDER-RankSplit worse than Naive on 46: m4_monthly_dataset_T26710 (11.00x), traffic_hourly_dataset_T5 (6.47x), wind_farms_minutely_dataset_without_missing_values_T4 (5.16x), electricity_hourly_dataset_T3 (4.56x), m4_monthly_dataset_T47915 (3.79x), m4_daily_dataset_T3597 (3.11x), m4_monthly_dataset_T17051 (2.97x), wind_farms_minutely_dataset_without_missing_values_T1 (2.72x), weather_dataset_T2 (2.43x), traffic_hourly_dataset_T1 (2.07x), m4_daily_dataset_T1605 (2.05x), saugeenday_dataset_T1 (1.95x), wind_farms_minutely_dataset_without_missing_values_T3 (1.95x), m4_monthly_dataset_T37238 (1.92x), weather_dataset_T1 (1.91x), m4_monthly_dataset_T37248 (1.87x), m4_weekly_dataset_T55 (1.85x), oikolab_weather_dataset_T4 (1.70x), m4_weekly_dataset_T60 (1.52x), m4_daily_dataset_T1607 (1.51x), m4_daily_dataset_T1614 (1.50x), m4_daily_dataset_T1 (1.50x), oikolab_weather_dataset_T3 (1.46x), m4_daily_dataset_T1606 (1.43x), m4_monthly_dataset_T37070 (1.32x), m4_monthly_dataset_T27138 (1.31x), m4_daily_dataset_T2036 (1.28x), m4_monthly_dataset_T186 (1.27x), m4_monthly_dataset_T180 (1.26x), m4_daily_dataset_T131 (1.23x), m4_monthly_dataset_T27175 (1.22x), m4_daily_dataset_T1634 (1.18x), m4_daily_dataset_T2037 (1.18x), m4_monthly_dataset_T17146 (1.17x), m4_monthly_dataset_T145 (1.17x), m4_daily_dataset_T145 (1.17x), m4_monthly_dataset_T27170 (1.13x), traffic_hourly_dataset_T2 (1.12x), london_smart_meters_dataset_without_missing_values_T1 (1.11x), m4_daily_dataset_T1604 (1.09x), m4_weekly_dataset_T249 (1.07x), m4_daily_dataset_T2 (1.06x), m4_weekly_dataset_T1 (1.03x), m4_monthly_dataset_T17132 (1.02x), solar_10_minutes_dataset_T5 (1.01x), m4_daily_dataset_T1650 (1.01x)
- STRIDER-RankSplit worse than Ridge on 65: m4_weekly_dataset_T56 (8.49x), m4_monthly_dataset_T17088 (8.11x), m4_hourly_dataset_T172 (8.01x), m4_hourly_dataset_T170 (7.02x), oikolab_weather_dataset_T1 (5.86x), elecdemand_dataset_T1 (4.32x), electricity_hourly_dataset_T3 (4.16x), m4_hourly_dataset_T171 (3.76x), australian_electricity_demand_dataset_T1 (3.44x), m4_monthly_dataset_T47915 (3.22x), m4_weekly_dataset_T225 (2.96x), m4_daily_dataset_T3597 (2.82x), m4_daily_dataset_T3595 (2.62x), m4_weekly_dataset_T249 (2.40x), m4_weekly_dataset_T62 (2.19x), oikolab_weather_dataset_T3 (2.18x), m4_monthly_dataset_T37248 (2.09x), m4_weekly_dataset_T1 (2.09x), m4_daily_dataset_T1605 (2.04x), weather_dataset_T2 (1.99x), m4_monthly_dataset_T17051 (1.95x), m4_weekly_dataset_T227 (1.90x), m4_weekly_dataset_T20 (1.88x), m4_monthly_dataset_T180 (1.85x), saugeenday_dataset_T1 (1.80x), m4_weekly_dataset_T250 (1.74x), m4_monthly_dataset_T37238 (1.73x), m4_weekly_dataset_T19 (1.66x), m4_weekly_dataset_T226 (1.65x), australian_electricity_demand_dataset_T3 (1.56x), m4_monthly_dataset_T26710 (1.51x), m4_daily_dataset_T1606 (1.49x), m4_weekly_dataset_T224 (1.48x), m4_daily_dataset_T1 (1.45x), oikolab_weather_dataset_T4 (1.45x), australian_electricity_demand_dataset_T2 (1.43x), m4_weekly_dataset_T55 (1.39x), m4_weekly_dataset_T21 (1.38x), wind_farms_minutely_dataset_without_missing_values_T4 (1.37x), m4_weekly_dataset_T61 (1.35x), oikolab_weather_dataset_T2 (1.35x), m4_weekly_dataset_T60 (1.34x), m4_daily_dataset_T2036 (1.32x), m4_monthly_dataset_T17132 (1.32x), m4_daily_dataset_T1607 (1.32x), weather_dataset_T4 (1.31x), weather_dataset_T1 (1.30x), m4_weekly_dataset_T2 (1.21x), m4_daily_dataset_T1614 (1.19x), electricity_hourly_dataset_T1 (1.19x), weather_dataset_T5 (1.18x), us_births_dataset_T1 (1.15x), solar_10_minutes_dataset_T3 (1.12x), m4_daily_dataset_T1634 (1.12x), solar_10_minutes_dataset_T2 (1.11x), london_smart_meters_dataset_without_missing_values_T1 (1.07x), london_smart_meters_dataset_without_missing_values_T2 (1.07x), solar_10_minutes_dataset_T4 (1.06x), m4_monthly_dataset_T17146 (1.05x), m4_daily_dataset_T2037 (1.04x), traffic_hourly_dataset_T3 (1.03x), solar_10_minutes_dataset_T5 (1.03x), m4_monthly_dataset_T37070 (1.01x), m4_daily_dataset_T131 (1.00x), electricity_hourly_dataset_T2 (1.00x)
- d-STRIDER-RankSplit worse than Naive on 46: m4_monthly_dataset_T17051 (19.69x), wind_farms_minutely_dataset_without_missing_values_T1 (5.57x), electricity_hourly_dataset_T3 (5.28x), wind_farms_minutely_dataset_without_missing_values_T3 (4.83x), wind_farms_minutely_dataset_without_missing_values_T4 (4.15x), traffic_hourly_dataset_T5 (3.03x), m4_monthly_dataset_T26710 (3.02x), weather_dataset_T1 (2.25x), weather_dataset_T2 (1.98x), m4_monthly_dataset_T186 (1.48x), m4_monthly_dataset_T47915 (1.41x), m4_daily_dataset_T2037 (1.39x), m4_daily_dataset_T1615 (1.34x), m4_daily_dataset_T6 (1.31x), m4_monthly_dataset_T145 (1.30x), traffic_hourly_dataset_T2 (1.29x), m4_daily_dataset_T2036 (1.26x), m4_daily_dataset_T1606 (1.25x), traffic_hourly_dataset_T1 (1.23x), m4_daily_dataset_T1650 (1.22x), m4_monthly_dataset_T27170 (1.22x), saugeenday_dataset_T1 (1.21x), m4_daily_dataset_T1605 (1.20x), m4_daily_dataset_T3597 (1.20x), m4_weekly_dataset_T1 (1.19x), kdd_cup_2018_dataset_without_missing_values_T1 (1.19x), m4_weekly_dataset_T60 (1.18x), m4_daily_dataset_T130 (1.18x), m4_monthly_dataset_T27186 (1.17x), m4_monthly_dataset_T27175 (1.14x), m4_monthly_dataset_T17132 (1.13x), m4_daily_dataset_T1634 (1.13x), m4_daily_dataset_T1 (1.12x), m4_monthly_dataset_T37070 (1.12x), m4_monthly_dataset_T37238 (1.12x), london_smart_meters_dataset_without_missing_values_T1 (1.11x), m4_daily_dataset_T2041 (1.10x), weather_dataset_T3 (1.10x), m4_weekly_dataset_T249 (1.09x), m4_daily_dataset_T1604 (1.09x), m4_daily_dataset_T2 (1.09x), m4_monthly_dataset_T17146 (1.08x), london_smart_meters_dataset_without_missing_values_T3 (1.05x), m4_daily_dataset_T145 (1.05x), m4_monthly_dataset_T122 (1.01x), m4_daily_dataset_T131 (1.01x)
- d-STRIDER-RankSplit worse than Ridge on 63: m4_monthly_dataset_T17051 (12.94x), electricity_hourly_dataset_T3 (4.81x), m4_monthly_dataset_T17088 (4.46x), m4_hourly_dataset_T171 (4.21x), m4_weekly_dataset_T249 (2.44x), m4_weekly_dataset_T1 (2.42x), m4_hourly_dataset_T172 (2.38x), m4_weekly_dataset_T250 (2.20x), oikolab_weather_dataset_T1 (2.08x), m4_weekly_dataset_T61 (2.05x), m4_daily_dataset_T3595 (1.91x), electricity_hourly_dataset_T1 (1.86x), m4_weekly_dataset_T20 (1.86x), m4_weekly_dataset_T62 (1.83x), m4_weekly_dataset_T19 (1.77x), wind_farms_minutely_dataset_without_missing_values_T3 (1.70x), m4_weekly_dataset_T224 (1.67x), m4_weekly_dataset_T225 (1.66x), weather_dataset_T2 (1.62x), m4_weekly_dataset_T248 (1.61x), weather_dataset_T1 (1.53x), m4_weekly_dataset_T226 (1.52x), m4_monthly_dataset_T17132 (1.47x), weather_dataset_T5 (1.42x), m4_hourly_dataset_T170 (1.40x), m4_weekly_dataset_T21 (1.37x), m4_monthly_dataset_T180 (1.36x), m4_daily_dataset_T1615 (1.34x), m4_daily_dataset_T1606 (1.31x), us_births_dataset_T1 (1.30x), m4_daily_dataset_T2036 (1.30x), london_smart_meters_dataset_without_missing_values_T3 (1.30x), australian_electricity_demand_dataset_T2 (1.27x), m4_daily_dataset_T130 (1.25x), m4_daily_dataset_T2037 (1.23x), london_smart_meters_dataset_without_missing_values_T2 (1.21x), traffic_hourly_dataset_T3 (1.21x), m4_daily_dataset_T1605 (1.20x), m4_monthly_dataset_T47915 (1.19x), m4_weekly_dataset_T2 (1.19x), weather_dataset_T4 (1.19x), weather_dataset_T3 (1.18x), kdd_cup_2018_dataset_without_missing_values_T1 (1.17x), sunspot_dataset_without_missing_values_T1 (1.17x), electricity_hourly_dataset_T2 (1.14x), australian_electricity_demand_dataset_T1 (1.12x), saugeenday_dataset_T1 (1.12x), wind_farms_minutely_dataset_without_missing_values_T1 (1.11x), m4_daily_dataset_T1650 (1.11x), wind_farms_minutely_dataset_without_missing_values_T4 (1.10x), oikolab_weather_dataset_T3 (1.09x), m4_daily_dataset_T1 (1.09x), m4_daily_dataset_T3597 (1.08x), m4_daily_dataset_T1634 (1.08x), london_smart_meters_dataset_without_missing_values_T1 (1.07x), m4_monthly_dataset_T27186 (1.04x), m4_weekly_dataset_T60 (1.04x), solar_10_minutes_dataset_T2 (1.04x), m4_monthly_dataset_T37248 (1.03x), m4_daily_dataset_T6 (1.03x), traffic_hourly_dataset_T4 (1.03x), solar_10_minutes_dataset_T4 (1.02x), m4_monthly_dataset_T37238 (1.01x)

## Cost

| Method | Total fit h | Total predict s | Largest peak GB | Longest task h |
|---|---|---|---|---|
| STRIDER | 95.5 | 13 | 1.99 | 3.82 |
| d-STRIDER | 164.0 | 14 | 2.00 | 7.75 |
| STRIDER-RankSplit | 90.0 | 12 | 2.00 | 3.06 |
| d-STRIDER-RankSplit | 162.8 | 13 | 2.02 | 7.07 |

Peak memory is the process maximum resident set size over the 30 refits, including the interpreter and imports.
