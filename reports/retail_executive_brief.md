# Retail Analytics & AI-Powered Sales Forecasting — Executive Strategy Brief

## Headline Verified KPIs (2023-01-01 to 2024-12-31)

- **Total Transactions:** 73,000 (0 missing, 0 duplicates)
- **Net Revenue:** ₹4,113.38 Cr
- **Gross Sales:** ₹4,570.81 Cr
- **Discount Leakage:** ₹457.43 Cr (avg 10.01%, 10.01% effective)
- **Units Sold:** 1,817,305
- **Average Order Value:** ₹563,476
- **Average Store Rating:** 4.249 / 5.0
- **Returning Customer Share:** 60.0%

## Backtested Forecasting Winners

- **Monthly (6-mo horizon):** **Moving Average** — Projected Total: **₹1,034.01 Cr**
- **Weekly (12-wk horizon):** **Damped Holt ETS** — Projected Total: **₹472.62 Cr**

## Store Segmentation (K-Means, k=3)

- **Silhouette Score:** `0.349` | **PCA 2D Variance Explained:** `72.3%`

## Store Revenue Ranking

| Rank | Store | Region | Revenue (₹ Cr) | Share (%) | Rating |
|------|-------|--------|----------------|-----------|--------|
| 1 | Delhi | North | ₹522.31 | 12.70% | 4.251 |
| 2 | Bangalore | South | ₹518.63 | 12.61% | 4.251 |
| 3 | Mumbai | West | ₹516.97 | 12.57% | 4.250 |
| 4 | Chennai | South | ₹516.59 | 12.56% | 4.251 |
| 5 | Pune | West | ₹516.19 | 12.55% | 4.245 |
| 6 | Kolkata | East | ₹510.78 | 12.42% | 4.248 |
| 7 | Ahmedabad | West | ₹507.83 | 12.35% | 4.250 |
| 8 | Hyderabad | South | ₹504.08 | 12.25% | 4.249 |

## Key Data-Backed Insights

1. **Top Store Outperforms Lowest by 3.6%** — **Delhi** leads with **₹522.31 Cr** in net revenue versus **Hyderabad** (**₹504.08 Cr**). Replicate Delhi's category mix and promo timing in underperforming locations.
2. **Discount Leakage Totals ₹457.43 Cr (Avg 10.0% Off)** — Transactions with ≥15% discount average **17.6% lower net revenue** per line item than full-price sales. Test capping steep discounts on high-demand SKUs to protect margin.
3. **Promotions Drive -0.08% Difference in Avg Units/Transaction** — Promotional orders move **24.88** units on average vs **24.90** non-promo units. Pair promotions strictly with slower-moving inventory instead of applying them blanket-wide.
4. **Holiday Transaction Avg Value: -2.5% vs Regular Days** — Holiday orders average **₹5.49 L** vs **₹5.64 L** on regular days across **897** holiday transactions. Plan stock replenishment 3–4 weeks ahead of peak dates.
5. **Low-Stock Alert: 8,039 Records Below 100 Units On Hand** — **Fashion** carries the highest revenue exposure (**₹92.93 Cr**) in low-stock rows (`Stock_On_Hand < 100`). Prioritize automated reorder triggers for top-selling SKUs.
6. **Leading Payment Mode: Credit Card (25.3% Share)** — **Credit Card** processes **₹1,040.75 Cr** in total net revenue. Ensure seamless checkout reliability and targeted cashback tie-ups for top digital modes.
7. **Peak Month: Jan 2023 | Slowest Month: Feb 2024** — **Jan 2023** reached **₹182.73 Cr** (z=+1.83), while **Feb 2024** dipped to **₹156.78 Cr** (z=-2.36).