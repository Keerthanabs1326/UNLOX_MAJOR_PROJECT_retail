# Test Cases — The Data-Driven Social Engagement Initiative

Automated tests live in `tests/test_suite.py` and run with `pytest -v`.

| ID | Test Case | Module | Expected Result |
|---|---|---|---|
| TC-01 | Upload retail Excel schema into content validator | Validation | Rejected with `is_retail_mismatch=True` |
| TC-02 | Upload empty DataFrame or missing required columns | Validation | Rejected with descriptive error & missing column list |
| TC-03 | Deduplicate `content_id`, reject invalid dates, clamp negatives | Validation / Preprocessing | Clean DataFrame returned with counts logged |
| TC-04 | Validate blank comment removal & trend schema | Validation | Blank rows dropped, required columns checked |
| TC-05 | Compute engagement rate, save-to-share ratio & weighted Viral Score | Preprocessing | Non-negative rates; Viral Score ∈ [0, 1] |
| TC-06 | SQLite schema creation, upsert, duplicate skipping & comments round-trip | Database | Records persisted accurately; duplicates skipped |
| TC-07 | Performance tracker filtering, KPI summary & monotonic rankings | Module 1 | Filtered rows & rankings match selected criteria |
| TC-08 | Virality ML pipeline leakage check & 3-model comparison | Module 2 | Zero target-leakage features; probabilities sum to 1 |
| TC-09 | Insufficient data guard for ML training (< 30 rows) | Module 2 | Raises explicit `ValueError` |
| TC-10 | NLP text cleaning (URLs, mentions, symbols) & trigger matching | Module 3 | Clean tokens & expected problem-awareness phrases |
| TC-11 | Train & evaluate separate Sentiment and Relatability classifiers | Module 3 | Both models train cleanly and achieve valid accuracy |
| TC-12 | Welch's t-test, Mann-Whitney U, Chi-Square & tiny-sample warning | Module 4 | Significant vs inconclusive outcomes handled properly |
| TC-13 | Strategy insights & 7-day content calendar generation | Module 5 | Returns 7 evidence-backed daily recommendations |
| TC-14 | Trend momentum leaderboard & Holt-Winters forecast intervals | Module 7 | 8-week forecast generated with `upper >= lower` |
| TC-15 | Official API clients reject calls without configured credentials | Data Collection | Raise `RuntimeError` without fabricating fake data |
