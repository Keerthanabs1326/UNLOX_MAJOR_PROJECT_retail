# API Integration Guide — Instagram Graph API & YouTube Data API v3

This project adheres strictly to **official APIs and permitted user data exports**. It does **not** perform unauthorized scraping violating platform Terms of Service, and it **never** fabricates live API responses when credentials are absent.

## 1. Environment Configuration (`.env`)

Copy `.env.example` to `.env` in the project root and populate only the keys you have:

```env
# Optional PostgreSQL connection (defaults to local SQLite if omitted)
# DATABASE_URL=postgresql+psycopg2://username:password@localhost:5432/social_engagement

# Official Instagram Graph API v19.0
INSTAGRAM_ACCESS_TOKEN=
INSTAGRAM_BUSINESS_ACCOUNT_ID=

# Official YouTube Data API v3
YOUTUBE_API_KEY=
YOUTUBE_CHANNEL_ID=
```

Never commit `.env` or paste access tokens into Python files.

## 2. Instagram Graph API Requirements

1. Convert your Instagram account to a **Business** or **Creator** account and link it to a Facebook Page.
2. Create an app in the [Meta Developer Portal](https://developers.facebook.com/).
3. Request scopes: `instagram_basic`, `instagram_manage_insights`, `pages_show_list`.
4. Generate a long-lived User/Page access token and retrieve the linked Instagram Business Account ID.
5. Client interface: `modules/data_collection.py::InstagramGraphAPIClient.fetch_media_insights()`.

## 3. YouTube Data API v3 Requirements

1. Create a project in [Google Cloud Console](https://console.cloud.google.com/).
2. Enable **YouTube Data API v3** and create an API Key (restricted to YouTube Data API v3).
3. Find your Channel ID (`UC...`) under YouTube Studio → Settings → Channel → Advanced.
4. Note: `shares` and average `retention_rate` require OAuth 2.0 via the **YouTube Analytics API**; export directly from YouTube Studio CSV for immediate full metrics.
5. Client interface: `modules/data_collection.py::YouTubeDataAPIClient.fetch_channel_videos()`.

## 4. Recommended Zero-Credential Workflow (Permitted Exports)

Use the **Data Upload & Management** page inside the Streamlit app to upload CSV or Excel exports downloaded from Instagram Insights / Meta Business Suite or YouTube Studio. Downloadable canonical templates are provided directly inside the app.
