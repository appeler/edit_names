# Edit Names

When a surname is missing from a reference file, how well can similar spellings predict the race and ethnicity shares recorded for that surname? We tested this on Florida voter registrations by holding out entire surnames. Ranking neighbors by the number of letter edits gave closer estimates of the seven category shares and identified the most common category for 1,003 more surnames than ranking the same candidates by shared letter pairs.

## Results on unseen surnames

All four rules used the same 783,973 training surnames and 43,434 test surnames from February 2017. Each test surname counts equally. Share error measures the error in the predicted shares. We square the difference for each surname and category, average over all seven categories and all test surnames, then take the square root. Lower is better. Accuracy measures how often the largest predicted share belongs to the most frequently recorded category.

| How we choose neighbors | Share error (RMSE) | Correct surnames | Accuracy |
| --- | ---: | ---: | ---: |
| Use the same 25 most frequent training surnames for everyone | 0.2822 | 25,737 | 59.26% |
| Five nearest by shared letter pairs (cosine similarity) | 0.2132 | 33,637 | 77.44% |
| Three nearest by shared letter pairs, after the similarity cutoff | 0.2208 | 33,030 | 76.05% |
| Three nearest by letter edits, after the same cutoff | **0.2070** | **34,033** | **78.36%** |

The last two rows isolate what edit distance adds. They use the same candidates, neighbor count, tie rule, and averaging rule. Edit ranking corrected 2,737 predictions and introduced 1,734 errors, a net gain of 2.31 percentage points. Against the five-neighbor cosine rule the gain was 0.91 points.

The two scores answer different questions. Among 20,866 Florida records with the surname Lee, 56% were recorded as non-Hispanic White, 26% as non-Hispanic Black, and 11% as Asian. Predicting 56% White or 100% White earns the same classification credit if White is the largest predicted share. The share error distinguishes those predictions. At the other extreme, 52% of the 868,669 distinct surnames appeared once, so their observed shares describe a single registration.

Accuracy also varies by category. Among surnames whose most common category was non-Hispanic White, edit ranking recovered 91%. The corresponding figures were 78% for Hispanic, 41% for non-Hispanic Black, 22% for Asian, 2% for Other, under 1% for Multiracial, and 0% for American Indian or Alaska Native. These results describe surnames in the 2017 Florida file.

## How the comparison works

1. Trim surrounding spaces, lowercase each surname, and count records in each of the seven categories. Exclude blank surnames and missing or unknown categories. Split distinct surnames into training, validation, and test sets with a fixed seed. The comparison uses the historical neighbor counts.
2. Learn which adjacent character pairs to use and how to weight them from the training surnames. Cosine similarity measures how closely two surnames' weighted character-pair counts align.
3. For the matched rules, keep every training surname with cosine similarity of at least 0.6. Rank these candidates by cosine similarity or by the number of single-letter insertions, deletions, and substitutions needed to turn one name into the other. Take the three nearest, including everyone tied for third. When fewer qualify, take them all. The separate five-neighbor cosine rule takes up to five positive matches, breaking a fifth-place tie alphabetically.
4. Average the selected surnames' category shares, giving each neighbor equal weight. If none qualify, use the average shares across training surnames. For the accuracy calculation, ties for the largest share go to the first category in alphabetical order by its source label.

## Reproduce the comparison

Download the February 2017 voter **detail** archive and use the preparation script to produce a CSV with `name_last` and `race`. The benchmark reads the compressed CSV directly. The pinned dependencies work with Python 3.13 and 3.14. [Florida voter archive](https://doi.org/10.7910/DVN/UBIG3F) · [CSV preparation script](https://github.com/appeler/ethnicolr/blob/bfc6c2c2b87a4bfc51a30bb1a27554f6b98c4859/scripts/data-acquisition/fl_voter_reg/prepare_fl_data.py)

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python notebooks/benchmark.py /path/to/fl_reg_name_race.csv.gz
```

The command prints the table, the paired gains and losses, and recall for each category. The notebooks use the same implementation for [edit distance](notebooks/knn_cosine_levenshtein_threadpool.ipynb), [record-weighted neighbors](notebooks/knn_cosine_levenshtein_threadpool_with_weighted_mean.ipynb), and the [popular-name baseline](notebooks/knn_popular_names.ipynb). Set `FLORIDA_2017_CSV` or `FLORIDA_2022_CSV` to the full path when running a notebook. The [2022 Jaccard notebook](notebooks/knn_last_name_2022_jaccard_lsh.ipynb) compares two rules on the same split within 2022. Testing a frozen 2017 reference list on newly appearing 2022 surnames remains an open question.

The original notebooks reported an error of 0.16 for the five-neighbor cosine rule. That calculation omitted Other and averaged a separately computed error for each surname. The table above uses the pooled seven-category error throughout. [Original notebooks and outputs](https://github.com/appeler/edit_names/tree/51cc37949fc26f73e7c0858cd2ffc95f0f7b2ca3/notebooks)

### Authors

Suriyan Laohaprapanon, Bashar Naji, and Gaurav Sood

<!-- adjacent:start -->

## 🔗 Adjacent Repositories

- [appeler/sound_names](https://github.com/appeler/sound_names) — Sound Names: Predict Race and Ethnicity Based on the Sequence of Sounds
- [appeler/instate](https://github.com/appeler/instate) — instate: predict the state of residence from last name using the indian electoral rolls
- [appeler/parsernaam](https://github.com/appeler/parsernaam) — AI name parsing. Predict first or last name using a DL model.
- [appeler/graphic_names](https://github.com/appeler/graphic_names) — Infer the gender of person with a particular first name using Google image search and Clarifai
- [appeler/ethnicolr](https://github.com/appeler/ethnicolr) — Canonical package for name-based race and ethnicity estimates using Census, voter-file, and Wikipedia/Wikidata models.

_Powered by [Adjacent](https://github.com/gojiplus/adjacent)_

<!-- adjacent:end -->
