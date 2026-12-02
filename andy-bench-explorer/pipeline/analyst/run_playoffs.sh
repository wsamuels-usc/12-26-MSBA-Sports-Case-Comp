cd "${BENCH_WORK:-.}"
for y in 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025; do
  f=$(ls clean/${y}-*_combined_stats.csv); python3 -I "$(dirname "$0")/playoff_pipeline.py" $f analyst/playoff_seasons/${y}.pkl
done
echo ALLDONE
