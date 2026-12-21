# Data Dictionary — The Data-Driven Social Engagement Initiative

All active analytics tables are defined in `database/schema.sql` (SQLite default, PostgreSQL-compatible SQLAlchemy Core).

## 1. `social_content`
| Column | Type | Description |
|---|---|---|
| `content_id` | TEXT (PK) | Unique identifier (e.g., `IG_0001`, `YT_0002`) |
| `platform` | TEXT | Source platform (`Instagram`, `YouTube`) |
| `topic` | TEXT | Struggle/content category (e.g., `Social Anxiety`, `Burnout & Work-Life Balance`) |
| `content_type` | TEXT | Format (`Reel`, `Short`, `Carousel`, `Long-Form Video`, `Static Post`) |
| `caption` | TEXT | Post caption or video title/description |
| `hashtags` | TEXT | Space-separated hashtags |
| `posting_date` | TEXT | ISO date `YYYY-MM-DD` |
| `posting_hour` | INTEGER | Local hour of posting (0–23) |
| `duration_seconds` | INTEGER | Video length in seconds (0 for static/carousel) |
| `hook_type` | TEXT | Opening hook strategy (`Visual Hook`, `Text Hook`, `Question Hook`, `Story Hook`) |
| `caption_style` | TEXT | Caption approach (`Empathetic Story`, `Relatable One-Liner`, etc.) |
| `data_source` | TEXT | Provenance label (`synthetic_demo`, `uploaded_user_data`, `api_live_*`) |
| `upload_batch_id` | TEXT | Ingestion batch tracking ID |

## 2. `content_metrics`
| Column | Type | Description |
|---|---|---|
| `content_id` | TEXT (FK/UNIQUE) | Foreign key to `social_content.content_id` |
| `likes` | INTEGER | Passive like count |
| `comments` | INTEGER | Comment count |
| `shares` | INTEGER | High-intent share/send count (default Viral weight: `0.35`) |
| `saves` | INTEGER | High-intent save/bookmark count (default Viral weight: `0.30`) |
| `impressions` | INTEGER | Total content displays |
| `reach` | INTEGER | Unique accounts reached |
| `views` | INTEGER | Video/content view count |
| `retention_rate` | REAL | Average watch retention % (0–100) |
| `follower_count` | INTEGER | Account follower count after post |
| `follower_growth` | INTEGER | Net new followers attributed to post |
| `engagement_rate` | REAL | `(likes + comments + shares + saves) / reach * 100` (fallback: impressions, views) |
| `save_to_share_ratio` | REAL | `saves / max(shares, 1)` |
| `viral_score` | REAL | Weighted sum of log1p Min-Max normalized engagement signals (0–1) |
| `viral_tier` | TEXT | Tertile label: `Low`, `Medium`, `High` |

## 3. `audience_comments` & `sentiment_predictions`
| Column | Type | Description |
|---|---|---|
| `comment_id` | TEXT (PK) | Unique comment identifier |
| `content_id` | TEXT | Associated post identifier |
| `comment_text` | TEXT | Raw user comment text |
| `true_sentiment` | TEXT | Optional ground-truth sentiment label (for supervised training) |
| `true_relatability` | TEXT | Optional ground-truth relatability label (independent of sentiment) |
| `cleaned_text` | TEXT | Preprocessed text after URL/mention/symbol & stopword cleaning |
| `predicted_sentiment` | TEXT | `Positive`, `Neutral`, or `Negative` |
| `sentiment_polarity` | REAL | TextBlob polarity score `[-1, 1]` |
| `predicted_relatability` | TEXT | `Relatable`, `Neutral`, or `Not Relatable` |
| `relatability_score` | REAL | Probability/score of being Relatable `[0, 1]` |
| `linguistic_triggers` | TEXT | Matched problem-awareness phrases (e.g., `felt seen`, `literally me`) |
| `emotion_tag` | TEXT | Detected emotional engagement category |

## 4. `virality_predictions`, `ab_experiments`, `recommendations`, `trend_records`, `upload_logs`
- `virality_predictions`: Audit log of draft predictions with class probabilities (`prob_low`, `prob_medium`, `prob_high`).
- `ab_experiments`: Stored hypothesis test metadata (`test_used`, `statistic`, `p_value`, `effect_size`, `winner`).
- `recommendations`: Generated 7-day strategy calendar entries with quantitative rationales.
- `trend_records`: Weekly hashtag mention volume, engagement index, momentum %, and optional forecast bands (`forecast_lower`, `forecast_upper`).
- `upload_logs`: Ingestion audit log tracking accepted, rejected, and duplicate rows.
