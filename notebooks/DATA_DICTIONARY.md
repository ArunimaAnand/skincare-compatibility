# Skincare Mismatch — Data Dictionary

Built by `data_cleaning.ipynb` (Edith). Files live in the shared Drive folder `CSE258/final/data/clean/`.
Rows: 909,541 reviews · 2,261 products · 2,044 product families.

## Rules for every model
1. **Target:** `y_negative = 1` if the reviewer did not recommend the product (`is_recommended == 0`).
2. **Never use as inputs:** the review's own `rating`, `review_title`, `review_text`, `helpfulness`, feedback counts, or `is_recommended` (they contain the answer). They are kept for EDA only.
3. **History rates** come only from `features_A` / `features_B` (training labels from strictly earlier days only). Do not compute your own from the full data.
4. **Split A results:** score only validation/test rows with `product_in_train == True`, and report how many were dropped.
5. **Split B results:** score only validation/test rows with `family_in_train == False` (new products), train on all training rows. Same dates as Split A.

## Files
| File | One row per | Join key |
|---|---|---|
| `reviews_clean.parquet` | review | `row_id`, `product_id` |
| `products_clean.parquet` | product | `product_id` |
| `split_A.csv` | review | `row_id` |
| `split_B.csv` | review | `row_id` |
| `split_B_products.csv` | product | `product_id` |
| `features_A.parquet` | review | `row_id` (use with Split A) |
| `features_B.parquet` | review | `row_id` (use with Split B) |
| `cleaning_log.csv`, `split_summary.csv` | — | report tables |

## reviews_clean
| Column | Meaning | Use |
|---|---|---|
| `row_id` | stable review ID (`r0000001`, ...), fixed sort order | key |
| `author_id`, `product_id` | reviewer and product IDs | keys |
| `submission_time` | review date | splitting / EDA |
| `y_negative` | 1 = did not recommend | **target** |
| `is_recommended` | original label (`y_negative = 1 - is_recommended`) | never an input |
| `skin_type_clean` | dry / oily / combination / normal / unknown | input |
| `skin_tone_clean`, `eye_color_clean`, `hair_color_clean` | reviewer profile, `unknown` if missing | input |
| `review_year`, `review_month` | from `submission_time` | EDA / optional input |
| `rating`, `review_title`, `review_text`, `helpfulness`, `total_*_feedback_count` | the review itself | **EDA only** |

## products_clean
| Column | Meaning | Use |
|---|---|---|
| `product_id`, `product_name`, `brand_id`, `brand_name` | identity | key / input (brand) |
| `product_family_id`, `family_size` | products with identical parsed ingredient lists (e.g. mini + full size) | Split B grouping |
| `secondary_category`, `tertiary_category` | category (High Tech Tools and Wellness excluded) | input |
| `price_usd`, `price_band` | price; `price_band` 1-5 = quintile over products (1 = cheapest) | input |
| `size` | size text | optional |
| `limited_edition`, `online_only`, `sephora_exclusive` | 0/1 product flags | input |
| `is_kit` | ingredient text has several headed parts (sets, kits) | input / filter |
| `has_highlights`, `has_skin_claim` | product has any highlight tag / any "Best for ... Skin" tag | input |
| `best_for_dry`, `best_for_oily`, `best_for_combination`, `best_for_normal` | product claims to suit that skin type | input (match with reviewer skin type) |
| `hl_*` | one 0/1 column per highlight tag used by at least 50 products: `hl_aha_glycolic_acid`, `hl_alcohol_free`, `hl_clean_at_sephora`, `hl_clean_planet_positive`, `hl_cruelty_free`, `hl_fragrance_free`, `hl_gluten_free`, `hl_good_for_acne_blemishes`, `hl_good_for_anti_aging`, `hl_good_for_dark_circles`, `hl_good_for_dark_spots`, `hl_good_for_dryness`, `hl_good_for_dullness_uneven_texture`, `hl_good_for_loss_of_firmness`, `hl_good_for_pores`, `hl_good_for_redness`, `hl_hyaluronic_acid`, `hl_hydrating`, `hl_hypoallergenic`, `hl_lactic_acid`, `hl_niacinamide`, `hl_oil_free`, `hl_plumping`, `hl_retinol`, `hl_salicylic_acid`, `hl_spf`, `hl_vegan`, `hl_vitamin_c`, `hl_without_mineral_oil`, `hl_without_parabens`, `hl_without_phthalates`, `hl_without_silicones`, `hl_without_sulfates_sls_sles` | input |
| `ingredients` | raw ingredient text (parse with Brianna's `parse_ingredients`) | ingredient features |
| `highlights` | raw highlight list | reference |
| `product_first_review_date` | date of the first clean review | EDA only |

Removed on purpose: catalog `rating`, `reviews`, `loves_count` (snapshot aggregates that include future reviews) and `new`, `out_of_stock` (2023 status flags). The "Community Favorite" highlight is also removed (from `hl_*` and `has_highlights`), because Sephora awards it from community reception after launch, so the 2023 snapshot reflects later reviews.

## split_A / split_B / split_B_products
| Column | Meaning |
|---|---|
| `split` | `train` / `val` / `test` |
| `product_in_train` (Split A only) | the product has at least one training review; score only `True` rows |

Split A: by review date, 70/15/15 of reviews; validation/test rows of products with training reviews (`product_in_train`). Split B: the same dates and training rows; validation/test rows of product families with no training reviews (`family_in_train == False`), i.e. products launched after the training period.

## features_A / features_B
| Column | Meaning |
|---|---|
| `hist_global` | training non-recommendation rate |
| `hist_cat`, `hist_cat_skin`, `hist_brand`, `hist_prod`, `hist_prod_skin` | smoothed rate for the row's category / category x skin type / brand / product / product x skin type |
| `n_cat`, `n_cat_skin`, `n_brand`, `n_prod`, `n_prod_skin` | training reviews behind each rate (0 = parent-rate fallback) |

Smoothing: `(negatives + 20 x parent rate) / (reviews + 20)`. Parents: category -> global, category x skin -> category, brand -> category, product -> category, product x skin -> category x skin.
Every row counts only training reviews from strictly earlier days. Split B training rows also skip their own product family, so product-level features are always the fallback, as for unseen test products.
