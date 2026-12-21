"""Data collection module: API integration interfaces, CSV/Excel loaders, and synthetic demo data generator.

IMPORTANT:
- Live Instagram Graph API and YouTube Data API integrations are structured cleanly
  using official REST endpoints and environment-variable credentials ONLY.
- No scraping that violates platform Terms of Service is performed.
- No fake live API responses are ever fabricated. When credentials are missing,
  methods raise clear informational errors / return structured status dictionaries.
- Synthetic demonstration datasets are explicitly tagged with data_source='synthetic_demo'.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

import config
from modules.data_preprocessing import compute_derived_metrics, compute_viral_coefficient


class InstagramGraphAPIClient:
    """Official Instagram Graph API v19.0 integration interface (requires Business Account + Token)."""

    BASE_URL = "https://graph.facebook.com/v19.0"

    def __init__(
        self,
        access_token: str | None = None,
        business_account_id: str | None = None,
    ) -> None:
        self.access_token = access_token if access_token is not None else config.INSTAGRAM_ACCESS_TOKEN
        self.business_account_id = (
            business_account_id if business_account_id is not None else config.INSTAGRAM_BUSINESS_ACCOUNT_ID
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.access_token and self.business_account_id)

    def get_status(self) -> dict[str, Any]:
        return {
            "platform": "Instagram Graph API",
            "configured": self.is_configured,
            "required_env_vars": ["INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_BUSINESS_ACCOUNT_ID"],
            "permissions_needed": ["instagram_basic", "instagram_manage_insights", "pages_show_list"],
            "status_message": (
                "Credentials detected (not verified live until fetch is invoked)."
                if self.is_configured
                else "Not configured. Set environment variables or upload an official Instagram Insights CSV export."
            ),
        }

    def fetch_media_insights(self, limit: int = 25) -> pd.DataFrame:
        """Fetch recent Instagram media records and insights via the official Graph API."""
        if not self.is_configured:
            raise RuntimeError(
                "Instagram Graph API credentials are missing. Configure INSTAGRAM_ACCESS_TOKEN and "
                "INSTAGRAM_BUSINESS_ACCOUNT_ID in your .env file, or use the CSV Upload workflow."
            )
        media_url = f"{self.BASE_URL}/{self.business_account_id}/media"
        params = {
            "fields": "id,caption,media_type,timestamp,like_count,comments_count,permalink",
            "limit": min(int(limit), 100),
            "access_token": self.access_token,
        }
        resp = requests.get(media_url, params=params, timeout=20)
        resp.raise_for_status()
        items = resp.json().get("data", [])

        rows: list[dict[str, Any]] = []
        for item in items:
            media_id = item.get("id")
            insights_map: dict[str, float] = {}
            try:
                ins_resp = requests.get(
                    f"{self.BASE_URL}/{media_id}/insights",
                    params={
                        "metric": "impressions,reach,saved,shares",
                        "access_token": self.access_token,
                    },
                    timeout=15,
                )
                if ins_resp.status_code == 200:
                    for metric in ins_resp.json().get("data", []):
                        values = metric.get("values", [{}])
                        insights_map[metric["name"]] = values[0].get("value", 0) if values else 0
            except requests.RequestException:
                pass

            rows.append(
                {
                    "content_id": f"IG_{media_id}",
                    "platform": "Instagram",
                    "topic": "Uncategorized",
                    "content_type": str(item.get("media_type", "REEL")).title(),
                    "caption": str(item.get("caption", "") or ""),
                    "posting_date": str(item.get("timestamp", ""))[:10],
                    "likes": int(item.get("like_count", 0) or 0),
                    "comments": int(item.get("comments_count", 0) or 0),
                    "shares": int(insights_map.get("shares", 0)),
                    "saves": int(insights_map.get("saved", 0)),
                    "impressions": int(insights_map.get("impressions", 0)),
                    "reach": int(insights_map.get("reach", 0)),
                    "views": int(insights_map.get("impressions", 0)),
                    "retention_rate": 0.0,
                    "data_source": "api_live_instagram",
                }
            )
        return pd.DataFrame(rows)


class YouTubeDataAPIClient:
    """Official YouTube Data API v3 integration interface (requires API key + Channel ID)."""

    BASE_URL = "https://www.googleapis.com/youtube/v3"

    def __init__(self, api_key: str | None = None, channel_id: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else config.YOUTUBE_API_KEY
        self.channel_id = channel_id if channel_id is not None else config.YOUTUBE_CHANNEL_ID

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.channel_id)

    def get_status(self) -> dict[str, Any]:
        return {
            "platform": "YouTube Data API v3",
            "configured": self.is_configured,
            "required_env_vars": ["YOUTUBE_API_KEY", "YOUTUBE_CHANNEL_ID"],
            "permissions_needed": ["YouTube Data API v3 enabled in Google Cloud Console"],
            "status_message": (
                "Credentials detected (not verified live until fetch is invoked)."
                if self.is_configured
                else "Not configured. Set environment variables or upload a YouTube Studio CSV export."
            ),
        }

    def fetch_channel_videos(self, max_results: int = 25) -> pd.DataFrame:
        """Fetch recent YouTube video statistics via the official Data API v3."""
        if not self.is_configured:
            raise RuntimeError(
                "YouTube Data API credentials are missing. Configure YOUTUBE_API_KEY and "
                "YOUTUBE_CHANNEL_ID in your .env file, or use the CSV Upload workflow."
            )
        search_resp = requests.get(
            f"{self.BASE_URL}/search",
            params={
                "key": self.api_key,
                "channelId": self.channel_id,
                "part": "snippet",
                "order": "date",
                "type": "video",
                "maxResults": min(int(max_results), 50),
            },
            timeout=20,
        )
        search_resp.raise_for_status()
        video_items = search_resp.json().get("items", [])
        video_ids = [v["id"]["videoId"] for v in video_items if "videoId" in v.get("id", {})]
        if not video_ids:
            return pd.DataFrame()

        stats_resp = requests.get(
            f"{self.BASE_URL}/videos",
            params={
                "key": self.api_key,
                "id": ",".join(video_ids),
                "part": "statistics,snippet,contentDetails",
            },
            timeout=20,
        )
        stats_resp.raise_for_status()

        rows: list[dict[str, Any]] = []
        for item in stats_resp.json().get("items", []):
            stats = item.get("statistics", {})
            snip = item.get("snippet", {})
            views = int(stats.get("viewCount", 0) or 0)
            rows.append(
                {
                    "content_id": f"YT_{item.get('id')}",
                    "platform": "YouTube",
                    "topic": "Uncategorized",
                    "content_type": "Long-Form Video",
                    "caption": str(snip.get("title", "") or ""),
                    "posting_date": str(snip.get("publishedAt", ""))[:10],
                    "likes": int(stats.get("likeCount", 0) or 0),
                    "comments": int(stats.get("commentCount", 0) or 0),
                    "shares": 0,  # Requires YouTube Analytics API OAuth
                    "saves": 0,
                    "impressions": views,
                    "reach": views,
                    "views": views,
                    "retention_rate": 0.0,
                    "data_source": "api_live_youtube",
                }
            )
        return pd.DataFrame(rows)


def get_api_integration_status() -> list[dict[str, Any]]:
    """Return live configuration status for supported external APIs."""
    return [
        InstagramGraphAPIClient().get_status(),
        YouTubeDataAPIClient().get_status(),
    ]


class PermittedHTMLMetadataParser:
    """ToS-safe BeautifulSoup parser for permitted local HTML exports / saved pages.

    Never bypasses logins, rate limits, CAPTCHAs, or platform Terms of Service.
    Use strictly on HTML exports you own or are permitted to process.
    """

    @staticmethod
    def extract_opengraph_metadata(html_content: str) -> dict[str, str]:
        """Extract standard OpenGraph / meta title, description, and hashtags from HTML."""
        soup = BeautifulSoup(html_content or "", "html.parser")
        meta_out: dict[str, str] = {
            "title": soup.title.string.strip() if soup.title and soup.title.string else "",
            "description": "",
            "og_type": "",
            "hashtags": "",
        }
        for tag in soup.find_all("meta"):
            prop = str(tag.get("property", "") or tag.get("name", "")).lower()
            content = str(tag.get("content", "") or "").strip()
            if not content:
                continue
            if prop in {"og:title", "twitter:title"} and not meta_out["title"]:
                meta_out["title"] = content
            elif prop in {"og:description", "description", "twitter:description"}:
                meta_out["description"] = content
            elif prop == "og:type":
                meta_out["og_type"] = content

        combined = f"{meta_out['title']} {meta_out['description']}"
        tags = sorted({tok for tok in combined.split() if tok.startswith("#") and len(tok) > 1})
        meta_out["hashtags"] = " ".join(tags)
        return meta_out


# ---------------------------------------------------------------------------
# Realistic Synthetic Demonstration Data Generators
# ---------------------------------------------------------------------------

TOPIC_PROFILES: dict[str, dict[str, Any]] = {
    "Social Anxiety": {
        "mult": 1.38,
        "share_bias": 1.45,
        "save_bias": 1.25,
        "rel_prob": 0.72,
        "hashtags": "#SocialAnxiety #RelatableStruggles #OverthinkingClub #MentalHealthMatters #IntrovertLife",
        "hooks": [
            "POV: You rehearsed your coffee order 6 times and still messed it up",
            "Nobody talks about the exhaustion after a 2-hour hangout",
            "Why canceling plans feels like winning the lottery",
            "When they say 'let's go around the room and introduce ourselves'",
        ],
        "trend_base": 420,
        "trend_slope": 16.5,
    },
    "Burnout & Work-Life Balance": {
        "mult": 1.30,
        "share_bias": 1.30,
        "save_bias": 1.48,
        "rel_prob": 0.69,
        "hashtags": "#BurnoutRecovery #WorkLifeBalance #QuietQuitting #CareerStress #RestIsProductive",
        "hooks": [
            "Signs your 'tired' isn't physical — it's emotional burnout",
            "Why Sunday evenings hit harder than Monday mornings",
            "You're not lazy, your nervous system is stuck in survival mode",
            "The corporate phrase that quietly ruins your weekend",
        ],
        "trend_base": 390,
        "trend_slope": 18.0,
    },
    "Imposter Syndrome": {
        "mult": 1.22,
        "share_bias": 1.18,
        "save_bias": 1.42,
        "rel_prob": 0.66,
        "hashtags": "#ImposterSyndrome #CareerGrowth #SelfDoubt #YoungProfessionals #MindsetShift",
        "hooks": [
            "That fear everyone will realize you're just figuring it out too",
            "3 quiet habits of high-achievers fighting imposter syndrome",
            "Why compliments feel uncomfortable when you doubt your worth",
            "What I wish someone told me during my first job review",
        ],
        "trend_base": 310,
        "trend_slope": 12.0,
    },
    "Overthinking & Self-Doubt": {
        "mult": 1.34,
        "share_bias": 1.42,
        "save_bias": 1.36,
        "rel_prob": 0.74,
        "hashtags": "#Overthinking #2AMThoughts #MentalClarity #SelfAwareness #AnxietyRelief",
        "hooks": [
            "Replaying a 3-second awkward conversation from 2019 at 2 AM",
            "Your brain confuses 'uncertainty' with 'danger' — here's proof",
            "Stop reading into the period at the end of their text",
            "How to interrupt an overthinking spiral in under 60 seconds",
        ],
        "trend_base": 460,
        "trend_slope": 14.2,
    },
    "Dating & Relationships": {
        "mult": 1.05,
        "share_bias": 1.12,
        "save_bias": 0.92,
        "rel_prob": 0.48,
        "hashtags": "#ModernDating #HealthyRelationships #AttachmentStyles #DatingStruggles #EmotionalMaturity",
        "hooks": [
            "Green flags that feel boring when you're used to chaos",
            "Why texting back fast shouldn't feel like a risk",
            "The difference between chemistry and anxiety in dating",
            "Stop confusing mixed signals with mystery",
        ],
        "trend_base": 510,
        "trend_slope": -4.0,
    },
    "Financial Stress": {
        "mult": 1.18,
        "share_bias": 1.08,
        "save_bias": 1.45,
        "rel_prob": 0.62,
        "hashtags": "#MoneyAnxiety #PersonalFinance #AdultingStruggles #BudgetingTips #SalaryTransparency",
        "hooks": [
            "Checking your bank app with one eye half-closed is a universal experience",
            "Why 'treat yourself' costs more than just money",
            "The hidden emotional toll of living paycheck to paycheck",
            "3 realistic money boundaries for your mid-20s",
        ],
        "trend_base": 350,
        "trend_slope": 15.0,
    },
    "Friendship & Loneliness": {
        "mult": 1.24,
        "share_bias": 1.38,
        "save_bias": 1.18,
        "rel_prob": 0.65,
        "hashtags": "#AdultFriendships #FeelingAlone #ConnectionMatters #Community #GrowingUp",
        "hooks": [
            "Nobody warns you how lonely making friends after college feels",
            "The hardest part of growing up is outgrowing old group chats",
            "Send this to the friend you can go 3 months without texting",
            "Why you feel lonely even in a crowded room",
        ],
        "trend_base": 290,
        "trend_slope": 11.4,
    },
    "Productivity & Procrastination": {
        "mult": 0.96,
        "share_bias": 0.88,
        "save_bias": 1.22,
        "rel_prob": 0.44,
        "hashtags": "#Procrastination #DeepWork #FocusTips #AtomicHabits #StudyWithMe",
        "hooks": [
            "Procrastination isn't poor time management — it's emotional avoidance",
            "The 5-minute reset that beats a 3-hour to-do list",
            "Why aesthetic morning routines sometimes kill real momentum",
            "How to finish tasks when motivation is at zero",
        ],
        "trend_base": 440,
        "trend_slope": -2.5,
    },
}

# Comment templates with independent (sentiment, relatability) labels
COMMENT_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("Positive", "Relatable"): [
        "I literally felt seen watching this, thank you for putting my exact feelings into words!",
        "This hits so close to home and honestly made me feel way less alone today.",
        "Saving this forever! Thought it was just me dealing with {topic_low}, so comforting.",
        "Sending this to my best friend right away, this is literally our whole week.",
        "Finally someone explained {topic_low} without sounding preachy. So relatable and helpful!",
        "I needed this reminder so badly tonight. Truly grateful for this page.",
        "Oh wow I relate to every single second of this, instant save and share!",
    ],
    ("Neutral", "Relatable"): [
        "Me watching this at 2am knowing I have work in 5 hours.",
        "Literally me every single day, didn't expect to get called out like this.",
        "Why does this describe my exact week with {topic_low}?",
        "Same exact thing happened to me yesterday, it's weirdly accurate.",
        "Felt this in my soul, still trying to figure out how to deal with {topic_low}.",
        "That moment when you realize it's not just your own brain doing this.",
    ],
    ("Negative", "Relatable"): [
        "Ugh I hate how relatable this is, {topic_low} has been exhausting me all month.",
        "This hurts because it's too real, I'm so tired of fighting {topic_low} alone.",
        "Sadly this is literally my life right now and it feels overwhelming.",
        "Painfully accurate... waking up stressed about {topic_low} is draining.",
        "I'm struggling hard with this exact spiral lately, honestly burned out.",
    ],
    ("Positive", "Not Relatable"): [
        "Great editing and super clean lighting on this video!",
        "Love the typography and pacing, awesome production quality!",
        "Amazing camera work, keep up the great content!",
        "Nice audio choice and smooth transitions, subscribed!",
        "Really well-structured explanation and crisp visuals, well done!",
    ],
    ("Neutral", "Neutral"): [
        "Interesting perspective on {topic_low}, never thought of it that way.",
        "Thanks for sharing, what mic or app did you use to edit this?",
        "Could you post a part 2 explaining the background research?",
        "Makes sense in theory, curious how it applies across age groups.",
        "Okay noted, I'll think about this one.",
        "Watched from recommendation feed, decent summary overall.",
    ],
    ("Positive", "Neutral"): [
        "Good reminder, appreciate you posting thoughtful videos!",
        "Helpful overview of {topic_low}, nice job overall.",
        "Glad people are talking more openly about this topic.",
        "Solid tips, definitely worth keeping in mind.",
    ],
    ("Negative", "Not Relatable"): [
        "This feels way too generic and doesn't match my experience at all.",
        "Honestly disagree with this take, sounds like pop psychology buzzwords.",
        "Audio is a bit too loud and the text moved way too fast to read.",
        "Unfollowing, this doesn't really apply to real-world situations.",
        "Not relatable at all, feels staged for clicks.",
    ],
    ("Negative", "Neutral"): [
        "A little oversimplified for something as nuanced as {topic_low}.",
        "Not sure I agree with the conclusion here, needs more context.",
        "Heard this same advice five times this week already.",
    ],
}


def generate_synthetic_social_content(n_posts: int = 320, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic Instagram & YouTube content logs."""
    rng = np.random.default_rng(seed)
    end_date = datetime(2026, 12, 15)
    start_date = end_date - timedelta(days=520)

    dates = sorted([start_date + timedelta(days=int(rng.integers(0, 520))) for _ in range(n_posts)])
    base_followers = 12_500

    rows: list[dict[str, Any]] = []
    current_followers = base_followers

    for i, post_dt in enumerate(dates):
        topic = str(rng.choice(config.TOPICS, p=[0.16, 0.14, 0.12, 0.15, 0.12, 0.11, 0.11, 0.09]))
        platform = str(rng.choice(config.PLATFORMS, p=[0.62, 0.38]))
        if platform == "Instagram":
            content_type = str(rng.choice(["Reel", "Carousel", "Static Post"], p=[0.55, 0.30, 0.15]))
            duration = int(rng.integers(18, 75)) if content_type == "Reel" else 0
        else:
            content_type = str(rng.choice(["Short", "Long-Form Video"], p=[0.58, 0.42]))
            duration = int(rng.integers(22, 65)) if content_type == "Short" else int(rng.integers(360, 840))

        hook_type = str(rng.choice(config.HOOK_TYPES, p=[0.34, 0.24, 0.22, 0.20]))
        caption_style = str(rng.choice(config.CAPTION_STYLES, p=[0.28, 0.24, 0.20, 0.16, 0.12]))
        posting_hour = int(rng.choice([9, 12, 15, 18, 19, 20, 21, 22], p=[0.07, 0.10, 0.08, 0.16, 0.19, 0.18, 0.14, 0.08]))

        profile = TOPIC_PROFILES[topic]
        hook_text = str(rng.choice(profile["hooks"]))

        # Structural effects so ML & A/B testing detect real, reproducible signal
        format_mult = {
            "Reel": 1.32,
            "Short": 1.28,
            "Carousel": 1.16,
            "Long-Form Video": 0.94,
            "Static Post": 0.78,
        }[content_type]
        hook_mult = {
            "Visual Hook": 1.22,
            "Story Hook": 1.16,
            "Question Hook": 1.04,
            "Text Hook": 0.92,
        }[hook_type]
        style_mult = {
            "Empathetic Story": 1.24,
            "Relatable One-Liner": 1.14,
            "Listicle / Tips": 1.05,
            "Direct Question CTA": 1.02,
            "Myth-Busting": 0.96,
        }[caption_style]
        hour_mult = 1.20 if posting_hour in (19, 20, 21) else (1.06 if posting_hour in (12, 18, 22) else 0.88)
        weekend_mult = 1.10 if post_dt.weekday() >= 4 else 1.0
        noise = float(rng.lognormal(mean=0.0, sigma=0.34))

        growth_scale = 1.0 + (i / max(1, n_posts)) * 0.85
        impressions = int(
            np.clip(
                6_500 * growth_scale * profile["mult"] * format_mult * hook_mult * hour_mult * weekend_mult * noise,
                1_200,
                260_000,
            )
        )
        reach = int(impressions * rng.uniform(0.72, 0.91))
        views = int(impressions * rng.uniform(0.84, 1.05)) if content_type in ("Reel", "Short", "Long-Form Video") else reach

        quality = profile["mult"] * format_mult * hook_mult * style_mult * hour_mult * float(rng.uniform(0.72, 1.32))
        er_base = np.clip(0.032 * quality, 0.012, 0.165)

        likes = int(max(20, reach * er_base * 0.56 * rng.uniform(0.85, 1.15)))
        comments = int(max(2, reach * er_base * 0.09 * rng.uniform(0.75, 1.30)))
        shares = int(max(4, reach * er_base * 0.17 * profile["share_bias"] * rng.uniform(0.70, 1.35)))
        saves = int(max(5, reach * er_base * 0.21 * profile["save_bias"] * rng.uniform(0.70, 1.35)))

        retention_rate = float(
            np.clip(
                (62 if content_type in ("Reel", "Short") else (48 if content_type == "Long-Form Video" else 55))
                + (hook_mult - 1.0) * 32
                + (profile["mult"] - 1.15) * 18
                + rng.normal(0, 7.5),
                22.0,
                96.0,
            )
        )

        # Follower growth correlates realistically with shares & saves
        follower_growth = int(
            max(
                2,
                round(
                    (shares * 0.19 + saves * 0.14 + comments * 0.08 + likes * 0.015) * rng.uniform(0.75, 1.25)
                ),
            )
        )
        current_followers += follower_growth

        caption = (
            f"{hook_text}. If you've ever dealt with {topic.lower()}, save this for later or send it to "
            f"someone who needs to feel understood today. Have you experienced this too?"
            if caption_style in ("Empathetic Story", "Direct Question CTA")
            else f"{hook_text}. Breaking down {topic.lower()} in plain words. {profile['hashtags']}"
        )

        rows.append(
            {
                "content_id": f"{'IG' if platform == 'Instagram' else 'YT'}_{i+1:04d}",
                "platform": platform,
                "topic": topic,
                "content_type": content_type,
                "caption": caption,
                "hashtags": profile["hashtags"],
                "posting_date": post_dt.strftime("%Y-%m-%d"),
                "posting_hour": posting_hour,
                "duration_seconds": duration,
                "hook_type": hook_type,
                "caption_style": caption_style,
                "likes": likes,
                "comments": comments,
                "shares": shares,
                "saves": saves,
                "impressions": impressions,
                "reach": reach,
                "views": views,
                "retention_rate": round(retention_rate, 2),
                "follower_count": current_followers,
                "follower_growth": follower_growth,
                "data_source": "synthetic_demo",
            }
        )

    df = pd.DataFrame(rows)
    df = compute_derived_metrics(df)
    df = compute_viral_coefficient(df)
    return df


def generate_synthetic_comments(content_df: pd.DataFrame, comments_per_post: int = 3, seed: int = 42) -> pd.DataFrame:
    """Generate labeled synthetic comments where Sentiment and Relatability are distinct axes."""
    rng = np.random.default_rng(seed + 10)
    rows: list[dict[str, Any]] = []
    cid_counter = 1

    keys = list(COMMENT_TEMPLATES.keys())

    for _, post in content_df.iterrows():
        topic = str(post["topic"])
        rel_prob = TOPIC_PROFILES.get(topic, {}).get("rel_prob", 0.55)
        n_c = int(rng.integers(max(2, comments_per_post - 1), comments_per_post + 2))
        post_dt = pd.to_datetime(post["posting_date"])

        # Probability weights tuned so Positive+Not Relatable and Negative+Relatable both appear meaningfully
        probs = np.array(
            [
                0.34 * rel_prob,          # Positive, Relatable
                0.24 * rel_prob,          # Neutral, Relatable
                0.20 * rel_prob,          # Negative, Relatable
                0.18 * (1.0 - rel_prob),  # Positive, Not Relatable
                0.28 * (1.0 - rel_prob),  # Neutral, Neutral
                0.20 * (1.0 - rel_prob),  # Positive, Neutral
                0.18 * (1.0 - rel_prob),  # Negative, Not Relatable
                0.16 * (1.0 - rel_prob),  # Negative, Neutral
            ]
        )
        probs = probs / probs.sum()

        for _ in range(n_c):
            idx = int(rng.choice(len(keys), p=probs))
            sentiment, relatability = keys[idx]
            template = str(rng.choice(COMMENT_TEMPLATES[(sentiment, relatability)]))
            text = template.format(topic_low=topic.lower())
            cmt_dt = post_dt + timedelta(days=int(rng.integers(0, 6)))
            rows.append(
                {
                    "comment_id": f"CMT_{cid_counter:05d}",
                    "content_id": post["content_id"],
                    "platform": post["platform"],
                    "topic": topic,
                    "comment_text": text,
                    "comment_date": cmt_dt.strftime("%Y-%m-%d"),
                    "true_sentiment": sentiment,
                    "true_relatability": relatability,
                    "data_source": "synthetic_demo",
                }
            )
            cid_counter += 1

    return pd.DataFrame(rows)


def generate_synthetic_trends(n_weeks: int = 36, seed: int = 42) -> pd.DataFrame:
    """Generate simulated weekly hashtag & topic mention trends for forecasting demo."""
    rng = np.random.default_rng(seed + 25)
    end_week = datetime(2026, 12, 14)
    start_week = end_week - timedelta(weeks=n_weeks - 1)

    rows: list[dict[str, Any]] = []
    for topic, profile in TOPIC_PROFILES.items():
        primary_tag = profile["hashtags"].split()[0]
        base = float(profile["trend_base"])
        slope = float(profile["trend_slope"])

        for w in range(n_weeks):
            wk_dt = start_week + timedelta(weeks=w)
            seasonality = 35.0 * np.sin(2 * np.pi * w / 12.0)
            volume = int(max(60, round(base + slope * w + seasonality + rng.normal(0, 26))))
            eng_idx = round(volume * float(rng.uniform(1.1, 1.55)) * profile["mult"], 1)
            rows.append(
                {
                    "week_start": wk_dt.strftime("%Y-%m-%d"),
                    "topic": topic,
                    "hashtag": primary_tag,
                    "mention_volume": volume,
                    "engagement_index": eng_idx,
                    "growth_rate_pct": 0.0,
                    "is_forecast": 0,
                    "forecast_lower": None,
                    "forecast_upper": None,
                    "data_source": "synthetic_demo",
                }
            )

    df = pd.DataFrame(rows).sort_values(["topic", "week_start"]).reset_index(drop=True)
    df["growth_rate_pct"] = (
        df.groupby("topic")["mention_volume"].pct_change().fillna(0.0) * 100.0
    ).round(2)
    return df


def generate_example_content_series() -> pd.DataFrame:
    """Deliverable E: Example 10-episode 'The Unspoken 20s' creative content series."""
    episodes = [
        ("SER_001", "Social Anxiety", "Reel", "Visual Hook", "Empathetic Story", 38, "POV: Rehearsing 'Here' 12 times before attendance"),
        ("SER_002", "Burnout & Work-Life Balance", "Reel", "Story Hook", "Empathetic Story", 45, "The Sunday Scaries aren't laziness — it's nervous system fatigue"),
        ("SER_003", "Overthinking & Self-Doubt", "Short", "Visual Hook", "Relatable One-Liner", 32, "Replaying a 2-second text typo at 2:14 AM"),
        ("SER_004", "Imposter Syndrome", "Carousel", "Text Hook", "Listicle / Tips", 0, "5 signs you're actually competent (even if you feel like a fraud)"),
        ("SER_005", "Friendship & Loneliness", "Reel", "Story Hook", "Empathetic Story", 52, "Why making friends after 22 feels like a part-time job"),
        ("SER_006", "Financial Stress", "Short", "Visual Hook", "Relatable One-Liner", 29, "Opening my banking app with emotional support music"),
        ("SER_007", "Dating & Relationships", "Carousel", "Question Hook", "Direct Question CTA", 0, "Green flags vs butterflies: which one feels calm?"),
        ("SER_008", "Productivity & Procrastination", "Long-Form Video", "Story Hook", "Myth-Busting", 480, "Why your 5 AM routine failed (and what works instead)"),
        ("SER_009", "Overthinking & Self-Doubt", "Reel", "Visual Hook", "Empathetic Story", 41, "How to stop turning silence into a worst-case story"),
        ("SER_010", "Burnout & Work-Life Balance", "Short", "Visual Hook", "Listicle / Tips", 36, "3 micro-breaks that actually restore your energy"),
    ]
    rows = []
    for ep_id, topic, fmt, hook, style, dur, title in episodes:
        rows.append(
            {
                "episode_id": ep_id,
                "series_name": "The Unspoken 20s",
                "topic": topic,
                "content_format": fmt,
                "hook_type": hook,
                "caption_style": style,
                "duration_seconds": dur,
                "working_title": title,
                "target_emotion": "Recognition & Relief",
                "primary_kpi": "Shares + Saves",
                "data_source": "example_content_series",
            }
        )
    return pd.DataFrame(rows)


def ensure_synthetic_datasets_exist(force_regenerate: bool = False) -> dict[str, Path]:
    """Create and persist all synthetic demo CSVs if missing (or when forced)."""
    if force_regenerate or not config.SYNTHETIC_CONTENT_CSV.exists():
        content_df = generate_synthetic_social_content(n_posts=320, seed=42)
        content_df.to_csv(config.SYNTHETIC_CONTENT_CSV, index=False)
        content_df.to_csv(config.PROCESSED_DATA_DIR / "cleaned_social_content.csv", index=False)
    else:
        content_df = pd.read_csv(config.SYNTHETIC_CONTENT_CSV)

    if force_regenerate or not config.SYNTHETIC_COMMENTS_CSV.exists():
        comments_df = generate_synthetic_comments(content_df, comments_per_post=3, seed=42)
        comments_df.to_csv(config.SYNTHETIC_COMMENTS_CSV, index=False)

    if force_regenerate or not config.SYNTHETIC_TRENDS_CSV.exists():
        trends_df = generate_synthetic_trends(n_weeks=36, seed=42)
        trends_df.to_csv(config.SYNTHETIC_TRENDS_CSV, index=False)

    if force_regenerate or not config.SYNTHETIC_CONTENT_SERIES_CSV.exists():
        series_df = generate_example_content_series()
        series_df.to_csv(config.SYNTHETIC_CONTENT_SERIES_CSV, index=False)

    return {
        "content": config.SYNTHETIC_CONTENT_CSV,
        "comments": config.SYNTHETIC_COMMENTS_CSV,
        "trends": config.SYNTHETIC_TRENDS_CSV,
        "series": config.SYNTHETIC_CONTENT_SERIES_CSV,
    }
