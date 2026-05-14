#!/usr/bin/env python3
"""
STORY IDENTIFICATION PIPELINE (Standalone)
Runs Phase 1 and 1.6 in sequence:
1. Translate & Extract Keywords
1.1 NER Extraction
1.5 Story Cluster Analysis (Gemini)
1.6 News Story Search Grounding (Gemini)

Usage:
python story_identification_pipeline.py \
    --input-file input.xlsx \
    --groq-api-key YOUR_GROQ_KEY \
    --gemini-api-key YOUR_GEMINI_KEY
"""

import pandas as pd
import numpy as np
import json
import time
import requests
import re
import argparse
import sys
import os
import ssl
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()

# Bypass SSL verification for NLTK downloads on Mac
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

import nltk
import itertools
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict

import google.generativeai as genai

import uuid
from pathlib import Path

# Phase 1 imports
try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False
    print("WARNING: deep-translator not installed!")

# Score weights per confidence tier
KEYWORD_WEIGHTS = {"high": 3, "medium": 1, "low": 0}  # low is ignored in scoring

# Minimum score to consider a match valid
# i.e. at least one high keyword hit, or 3 medium keyword hits
MATCH_THRESHOLD = 3


class VideoCategorizer:
    """Standalone pipeline for story identification"""
    
    def __init__(self, openai_api_key: str = None, 
                 groq_api_key: str = None,
                 gemini_api_key: str = None,
                 openai_model: str = 'gpt-4o-mini',
                 groq_model: str = 'llama-3.1-8b-instant'):
        
        self.openai_api_key = openai_api_key
        self.groq_api_key = groq_api_key
        self.gemini_api_key = gemini_api_key
        self.groq_model = groq_model
        self.openai_model = openai_model
        
        # Phase 1: Translation
        if not TRANSLATOR_AVAILABLE:
            raise ImportError("deep-translator required: pip install deep-translator")
        self.translator = GoogleTranslator(source='auto', target='en')
        
        # Stop words and filters
        self.stop_words = {
            'breaking', 'latest', 'update', 'updates', 'live', 'viral',
            'trending', 'subscribe', 'like', 'share', 'follow', 'video',
            'watch', 'new', 'today', 'now', 'full', 'exclusive', 'special',
            'big', 'top', 'daily', 'express', 'india', 'tv', 'channel',
            'viralvideo', 'shorts', 'short', 'reel', 'reels', 'youtubeshorts',
            'trendingvideo', 'breakingnews', 'livenews', 'news',
            'the', 'a', 'an', 'and', 'or', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'be',
            'it', 'its', 'this', 'that', 'about', 'has', 'have', 'had',
            'will', 'can', 'should', 'would', 'not', 'but', 'if', 'vs'
        }
        
        self.social_media_terms = {
            'viral', 'viralvideo', 'trending', 'trendingvideo', 'shorts',
            'short', 'youtubeshorts', 'reels', 'reel', 'subscribe',
            'youtube', 'instagram', 'facebook', 'twitter', 'tiktok'
        }
        
        # List of News Anchors and Channels to ignore in NER results
        self.ignore_news_entities = {
            'aaj tak', 'abp news', 'republic tv', 'zee news', 'ndtv', 'news18', 
            'india tv', 'news nation', 'times now', 'mirror now', 'dd news',
            'bharat24', 'tv9 bharatvarsh', 'news24', 'lallantop', 'tv9',
            'news18 india', 'republic bharat', 'zee bharat', 'ndtv india',
            'sudhir chaudhary', 'arnab goswami', 'rubika liyaquat', 
            'anjana om kashyap', 'rajat sharma', 'ravish kumar', 
            'sandeep chaudhary', 'chitra tripathi', 'sayeed ansari', 'shweta singh',
            'syed suhail', 'sucherita kukreti', 'nishant chaturvedi', 'sucharita kukreti',
            'shaurya', 'palki sharma', 'sushant sinha', 'chitra', 'suhail', 
            'sucherita', 'arnab', 'rubika', 'sayeed', 'nishant', 'syed', 'kukreti'
        }
        
        self.anchor_keywords = {
            'suhail', 'syed', 'sucherita', 'kukreti', 'arnab', 'rubika',
            'nishant', 'sayeed', 'chitra', 'sudhir', 'sandeep', 'sushant',
            'palki', 'shaurya', 'sucharita'
        }
        
        # NER Resources
        try:
            nltk.data.find('chunkers/maxent_ne_chunker_tab')
        except LookupError:
            nltk.download('punkt')
            nltk.download('punkt_tab')
            nltk.download('averaged_perceptron_tagger')
            nltk.download('averaged_perceptron_tagger_eng')
            nltk.download('maxent_ne_chunker')
            nltk.download('maxent_ne_chunker_tab')
            nltk.download('words')
            
        print("✓ Pipeline initialized successfully")

    # ---------------------------------------------------------------------------
    # Helpers — Registry I/O
    # ---------------------------------------------------------------------------

    def _parse_json_response(self, text: str) -> dict:
        """Robustly parse JSON from a model response that may have markdown fences."""
        text = text.strip()
        # Find the JSON block
        if "```json" in text:
            text = text.split("```json")[-1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[-1].split("```")[0].strip()
        
        try:
            data = json.loads(text)
            if isinstance(data, list):
                # If it's a list, return the first dictionary found
                for item in data:
                    if isinstance(item, dict):
                        return item
                return {}
            return data if isinstance(data, dict) else {}
        except Exception:
            # Fallback: if JSON fails, try finding { and } if they exist
            try:
                start = text.find("{")
                end = text.rfind("}")
                if start != -1 and end != -1:
                    data = json.loads(text[start:end+1])
                    return data if isinstance(data, dict) else {}
            except Exception:
                pass
            return {}

    def _load_registry(self, registry_path: str) -> Dict:
        """Load the story registry from disk, or return an empty registry."""
        path = Path(registry_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"stories": []}

    def _save_registry(self, registry: Dict, registry_path: str):
        """Persist the story registry to disk."""
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=4, ensure_ascii=False)

    def _active_stories_summary(self, registry: Dict) -> List[Dict]:
        """Return a lightweight summary of active/stale stories for the matching prompt."""
        summaries = []
        for story in registry.get("stories", []):
            if story.get("status") == "closed":
                continue
            timeline_summary = [
                {
                    "event_id": e["event_id"],
                    "event_title": e["event_title"],
                    "date": e["date"],
                }
                for e in story.get("timeline", [])
            ]
            summaries.append({
                "story_id": story["story_id"],
                "story_title": story["story_title"],
                "canonical_entities": story["canonical_entities"],
                "status": story["status"],
                "last_updated": story["last_updated"],
                "timeline_summary": timeline_summary,
            })
        return summaries

    def _mark_stale_stories(self, registry: Dict, stale_hours: int = 24) -> Dict:
        """
        Mark stories as stale if not updated within stale_hours.
        Close stories that have been stale for more than 48 hours.
        """
        now = datetime.now()
        for story in registry.get("stories", []):
            if story.get("status") == "closed":
                continue
            try:
                last_updated = datetime.fromisoformat(story["last_updated"])
                hours_since = (now - last_updated).total_seconds() / 3600
                if hours_since > 48:
                    story["status"] = "closed"
                elif hours_since > stale_hours:
                    story["status"] = "stale"
            except (ValueError, TypeError):
                pass
        return registry

    # ---------------------------------------------------------------------------
    # Helpers — Keyword scoring
    # ---------------------------------------------------------------------------

    def _score_title_against_event(self, title: str, event: Dict) -> int:
        """
        Score a video title against a single timeline event's event_keywords.
        Returns an integer score. Higher = stronger match to this specific event.
        """
        title_lower = title.lower()
        event_keywords = event.get("event_keywords", {"high": [], "medium": [], "low": []})
        score = 0
        for tier, weight in KEYWORD_WEIGHTS.items():
            for kw in event_keywords.get(tier, []):
                if kw.lower() in title_lower:
                    score += weight
        return score

    def tag_video_to_story(
        self,
        video_title: str,
        video_publish_datetime: str,
        registry: Dict,
    ) -> Optional[Dict]:
        """
        Tag a single video to the best matching story and timeline event.
        """
        try:
            video_dt = datetime.fromisoformat(video_publish_datetime)
        except (ValueError, TypeError):
            video_dt = None

        best_match = None
        best_score = 0

        for story in registry.get("stories", []):
            if story.get("status") == "closed":
                continue

            candidate_score = 0
            candidate_event = None

            for event in reversed(story.get("timeline", [])):
                if video_dt:
                    try:
                        event_dt = datetime.fromisoformat(event["date"])
                        if video_dt < event_dt:
                            continue
                    except (ValueError, TypeError):
                        pass

                score = self._score_title_against_event(video_title, event)
                if score > candidate_score:
                    candidate_score = score
                    candidate_event = event

            if candidate_score >= MATCH_THRESHOLD and candidate_score > best_score:
                best_score = candidate_score
                best_match = {
                    "story_id": story["story_id"],
                    "story_title": story["story_title"],
                    "event_id": candidate_event["event_id"],
                    "event_title": candidate_event["event_title"],
                    "event_date": candidate_event["date"],
                    "score": candidate_score,
                    "keywords": story.get("keywords", {}),
                }

        return best_match

    def tag_videos_batch(
        self,
        videos_df: pd.DataFrame,
        registry_path: str = "story_registry.json",
        update_registry: bool = True,
    ) -> pd.DataFrame:
        """
        Tag a batch of videos from a DataFrame against the story registry.
        """
        registry = self._load_registry(registry_path)
        
        # Build a fast lookup: event_id → (story_idx, event_idx)
        event_index: Dict[str, Tuple[int, int]] = {}
        if update_registry:
            for s_idx, story in enumerate(registry.get("stories", [])):
                for e_idx, event in enumerate(story.get("timeline", [])):
                    event_index[event["event_id"]] = (s_idx, e_idx)

        story_tags = []
        
        for idx, row in videos_df.iterrows():
            title = row.get("english_title", row.get("title", ""))
            # Assuming current date if publish_datetime is missing for scoring/temporal guard
            pub_dt = row.get("publish_datetime", datetime.now().isoformat())
            video_id = row.get("video_id", f"vid_{idx}")

            tag = self.tag_video_to_story(title, pub_dt, registry)
            story_tags.append(tag)

            if tag and update_registry and video_id:
                coords = event_index.get(tag["event_id"])
                if coords:
                    s_idx, e_idx = coords
                    tagged_list = registry["stories"][s_idx]["timeline"][e_idx].setdefault(
                        "videos_tagged", []
                    )
                    if video_id not in tagged_list:
                        tagged_list.append(video_id)

        videos_df["story_tag"] = story_tags
        
        if update_registry:
            self._save_registry(registry, registry_path)

        matched = sum(1 for tag in story_tags if tag)
        print(f"  Tagged {matched}/{len(videos_df)} videos to story timeline events")
        return videos_df

    # ---------------------------------------------------------------------------
    # Prompts
    # ---------------------------------------------------------------------------

    def _build_matching_prompt(self, cluster_entities: str, active_stories: List[Dict]) -> str:
        return f"""You are a news story registry agent.

You are given a new entity cluster from a fresh batch of video titles,
and a list of currently active or stale stories from previous batches.

Your job is to decide if this cluster matches an existing story,
and if so, whether there is a new development worth capturing.

---

New Cluster Entities: {cluster_entities}

Active Stories:
{json.dumps(active_stories, indent=2)}

---

MATCH if:
- The new cluster shares 2+ specific named entities with an existing story, OR
- The cluster entities clearly refer to the same event even with different
  surface forms (e.g. "PM" vs "Modi", "BJP" vs "Bharatiya Janata")

NEW DEVELOPMENT if matched AND any of:
- New named entities have appeared alongside the existing ones
- The latest timeline event is more than 6 hours old
- The story has clearly progressed (new statement, decision, escalation, reversal)

NO MATCH if:
- Fewer than 2 specific entities overlap
- The only overlap is on generic entities (India, government, minister, state)

---

Return ONLY valid JSON:

{{
  "decision": "matched_no_update | matched_new_development | new_story",
  "matched_story_id": "uuid or null",
  "matched_event_id": "uuid of closest timeline event or null",
  "reasoning": "one sentence explanation",
  "new_entities_detected": ["any entities not seen in existing story"]
}}"""

    def _build_news_search_prompt(
        self,
        entities: str,
        today: str,
        yesterday: str,
        existing_story: Optional[Dict] = None,
    ) -> str:
        """
        Build the news search prompt.
        """
        development_context = ""
        if existing_story:
            timeline_text = "\n".join(
                f"- [{e['date']}] {e['event_title']}: {e.get('summary', '')}"
                for e in existing_story.get("timeline", [])
            )
            prior_event_kw: List[str] = []
            for e in existing_story.get("timeline", []):
                for tier_words in e.get("event_keywords", {}).values():
                    prior_event_kw.extend(tier_words)
            prior_kw_str = ", ".join(sorted(set(prior_event_kw))) or "none"

            last_event_date = (
                existing_story["timeline"][-1]["date"]
                if existing_story.get("timeline")
                else today
            )
            development_context = f"""
---

### Context — Existing Story

This is a NEW DEVELOPMENT search. Do NOT return articles already captured.
Focus only on what is new since {last_event_date}.

Story: "{existing_story['story_title']}"

Timeline so far:
{timeline_text}

Keywords already used in prior events (avoid repeating these in event_keywords):
{prior_kw_str}

Search specifically for: new statements, decisions, actors, escalations,
or reversals NOT already described in the timeline above.
"""

        is_development = existing_story is not None
        event_title_field = (
            '"event_title": "short title for this specific development (6-10 words)",'
            if is_development else ""
        )
        new_entities_field = (
            '"new_entities_introduced": ["entities appearing for first time in this story"],'
            if is_development else ""
        )
        keywords_delta_field = (
            '"keywords_delta": {"added": {"high": [], "medium": [], "low": []}, "removed": []},'
            if is_development else ""
        )

        return f"""You are a news intelligence agent. Today's date is {today}.

Your job is to find recent news coverage involving a given set of entities,
then return structured data that will be used to tag video titles.
{development_context}
---

### Input

Entities: {entities}

---

### Step 0 — Validate the Cluster

Before searching, evaluate whether these entities are specific enough
to point to a SINGLE distinguishable story.

Reject and return the null response if:
- The cluster contains only one entity and it is a geographic region
- The entities together are so broad that a search would return hundreds
  of unrelated stories

If rejecting, return the null response with a rejection_reason.

---

### Step 1 — Find the Story

Search for news articles published on {today} or {yesterday}
where these entities appear TOGETHER in the same event.

- Find 2-4 articles from different sources or angles
- If no qualifying story exists, return the null response

---

### Step 2 — Generate a Concise Story Title

Write a VERY CONCISE, high-level story title (3-6 words).
Example: "US Israel Iran War", "IPL 2024 Controversy", "Delhi Election Results".

---

### Step 3 — Identify Distinct Merit-worthy Events

Identify the most significant, distinct timeline events found in the news
which have actual merit (not just routine updates).
Example: "F-15 bomber crash", "Supreme leader assassination", "Major policy reversal".

Select the SINGLE most relevant/recent one as "event_title".
List all other significant ones in "distinct_events".

---

### Step 4 — Generate Keywords

#### 4A — story_keywords (Overall story)
#### 4B — event_keywords (This specific development only)

Rules: Single words only, surnames, orgs, locations, policy terms.
Exclude: news, today, latest, says, update, india, government.

---

### Output Format

Return ONLY valid JSON.

{{
  {event_title_field}
  {new_entities_field}
  {keywords_delta_field}
  "entities": [...],
  "story_title": "concise high-level title (3-6 words)",
  "distinct_events": ["list of other merit-worthy events found"],
  "keywords": {{
    "high": ["...", "..."],
    "medium": ["...", "..."],
    "low": ["...", "..."]
  }},
  "event_keywords": {{
    "high": ["...", "..."],
    "medium": ["...", "..."],
    "low": ["...", "..."]
  }},
  "articles": [
    {{
      "headline": "...",
      "summary": "...",
      "source": "...",
      "url": "...",
      "published_date": "YYYY-MM-DD"
    }}
  ],
  "confidence": "high | medium | low"
}}

If rejected:
{{
  "entities": [...],
  "story_title": null,
  "rejection_reason": "...",
  "distinct_events": [],
  "keywords": {{ "high": [], "medium": [], "low": [] }},
  "event_keywords": {{ "high": [], "medium": [], "low": [] }},
  "articles": [],
  "confidence": "low"
}}"""

    # ---------------------------------------------------------------------------
    # Registry operations
    # ---------------------------------------------------------------------------

    def _create_new_story(self, search_result: Dict, batch_id: str, today: str) -> Dict:
        """Create a brand new story record with its first timeline event."""
        event_id = str(uuid.uuid4())
        story_id = str(uuid.uuid4())

        event_keywords = search_result.get(
            "event_keywords",
            search_result.get("keywords", {"high": [], "medium": [], "low": []}),
        )

        event = {
            "event_id": event_id,
            "event_title": search_result.get("story_title", ""),
            "date": today,
            "batch_id": batch_id,
            "summary": " ".join(
                a.get("summary", "") for a in search_result.get("articles", [])[:1]
            ),
            "new_entities_introduced": search_result.get("entities", []),
            "distinct_events": search_result.get("distinct_events", []),
            "event_keywords": event_keywords,
            "keywords_delta": {
                "added": search_result.get("keywords", {"high": [], "medium": [], "low": []}),
                "removed": [],
            },
            "articles": search_result.get("articles", []),
            "videos_tagged": [],
        }

        return {
            "story_id": story_id,
            "story_title": search_result.get("story_title", ""),
            "canonical_entities": search_result.get("entities", []),
            "keywords": search_result.get("keywords", {"high": [], "medium": [], "low": []}),
            "status": "active",
            "first_seen": today,
            "last_updated": today,
            "timeline": [event],
        }

    def _append_development(
        self, story: Dict, search_result: Dict, batch_id: str, today: str
    ) -> Tuple[Dict, str]:
        """Append a new timeline event to an existing story and merge story-level keywords."""
        event_id = str(uuid.uuid4())

        existing_kw = story.get("keywords", {"high": [], "medium": [], "low": []})
        delta_added = search_result.get("keywords_delta", {}).get(
            "added", search_result.get("keywords", {})
        )
        for tier in ("high", "medium", "low"):
            existing_kw[tier] = list(set(existing_kw.get(tier, []) + delta_added.get(tier, [])))
        story["keywords"] = existing_kw

        new_entities = search_result.get("new_entities_introduced", [])
        story["canonical_entities"] = list(
            set(story.get("canonical_entities", []) + new_entities)
        )

        event_keywords = search_result.get(
            "event_keywords",
            search_result.get("keywords", {"high": [], "medium": [], "low": []}),
        )

        event = {
            "event_id": event_id,
            "event_title": search_result.get("event_title") or search_result.get("story_title", ""),
            "date": today,
            "batch_id": batch_id,
            "summary": " ".join(
                a.get("summary", "") for a in search_result.get("articles", [])[:1]
            ),
            "new_entities_introduced": new_entities,
            "distinct_events": search_result.get("distinct_events", []),
            "event_keywords": event_keywords,
            "keywords_delta": search_result.get(
                "keywords_delta",
                {"added": search_result.get("keywords", {}), "removed": []},
            ),
            "articles": search_result.get("articles", []),
            "videos_tagged": [],
        }

        story["timeline"].append(event)
        story["last_updated"] = today
        story["status"] = "active"
        return story, event_id
    
    # ==================== PHASE 1: TRANSLATE & EXTRACT ====================
    
    def translate_title(self, title: str) -> Dict:
        """Translate title to English"""
        if not title or not title.strip():
            return {
                'english_title': '',
                'detected_language': 'empty',
                'translation_success': False
            }
        
        original_title = title.strip()
        has_devanagari = bool(re.search(r'[\u0900-\u097F]', original_title))
        has_latin = bool(re.search(r'[a-zA-Z]', original_title))
        
        if has_latin and not has_devanagari:
            return {
                'english_title': original_title,
                'detected_language': 'english',
                'translation_success': True
            }
        
        try:
            time.sleep(0.1)
            translated_text = self.translator.translate(original_title)
            return {
                'english_title': translated_text,
                'detected_language': 'mixed' if (has_devanagari and has_latin) else ('hindi' if has_devanagari else 'other'),
                'translation_success': True
            }
        except Exception as e:
            print(f"    Translation error: {str(e)[:50]}")
            return {
                'english_title': original_title,
                'detected_language': 'error',
                'translation_success': False
            }
    
    def create_processed_title(self, english_title: str) -> str:
        """Create processed title by removing stopwords"""
        if not english_title or not english_title.strip():
            return ''
        
        hashtags = re.findall(r'#(\w+)', english_title)
        meaningful_hashtags = []
        for tag in hashtags:
            if tag.lower() not in self.stop_words and tag.lower() not in self.social_media_terms and len(tag) > 2:
                meaningful_hashtags.append(tag.lower())
        
        text_without_hashtags = re.sub(r'#\w+', ' ', english_title)
        tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text_without_hashtags)
        
        filtered_tokens = []
        for token in tokens:
            token_lower = token.lower().strip()
            if bool(re.search(r'\d', token)) or (len(token_lower) > 2 and token_lower not in self.stop_words and token_lower not in self.social_media_terms):
                filtered_tokens.append(token_lower)
        
        all_tokens = meaningful_hashtags + filtered_tokens
        unique_tokens = []
        seen = set()
        for token in all_tokens:
            if token not in seen:
                seen.add(token)
                unique_tokens.append(token)
        
        return ' '.join(unique_tokens)
    
    def extract_keywords(self, english_title: str) -> List[str]:
        """Extract keywords from English title"""
        if not english_title:
            return []
        
        hashtags = re.findall(r'#(\w+)', english_title)
        filtered_hashtags = [t.lower() for t in hashtags if t.lower() not in self.stop_words and t.lower() not in self.social_media_terms and len(t) > 2]
        
        title_without_hashtags = re.sub(r'#\w+', ' ', english_title)
        words = re.findall(r'\b[a-zA-Z]+\b', title_without_hashtags)
        
        filtered_words = [w.lower() for w in words if len(w) > 2 and w.lower() not in self.stop_words and w.lower() not in self.social_media_terms]
        
        return list(dict.fromkeys(filtered_hashtags + filtered_words))
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using NLTK"""
        entities = {'PERSON': [], 'GPE': [], 'ORG': []}
        if not text: return entities
            
        try:
            tokens = nltk.word_tokenize(text)
            pos_tags = nltk.pos_tag(tokens)
            chunks = nltk.ne_chunk(pos_tags)
            
            for chunk in chunks:
                if hasattr(chunk, 'label'):
                    label = chunk.label()
                    name = ' '.join(c[0] for c in chunk)
                    name_words = [w for w in name.split() if w.lower().strip() not in self.stop_words and w.lower().strip() not in self.social_media_terms]
                    name = ' '.join(name_words).strip()
                    name_lower = name.lower()
                    
                    if not name_lower or name_lower in self.ignore_news_entities: continue
                    if not set(name_lower.split()).isdisjoint(self.anchor_keywords): continue
                    
                    if any(c in name_lower for c in ['tv9', 'aaj tak', 'abp news', 'republic bharat', 'zee news', 'ndtv']): continue
                    
                    if label == 'PERSON': entities['PERSON'].append(name)
                    elif label in ['GPE', 'LOCATION']: entities['GPE'].append(name)
                    elif label in ['ORGANIZATION', 'ORG', 'FACILITY']: entities['ORG'].append(name)
            
            for l in entities: entities[l] = list(set(entities[l]))
            return entities
        except Exception:
            return entities
    
    def phase1_translate_extract(self, df: pd.DataFrame, output_base: str = None) -> pd.DataFrame:
        """Phase 1: Translate and extract keywords"""
        print(f"\n{'='*70}\nPHASE 1: TRANSLATE & EXTRACT KEYWORDS\n{'='*70}")
        
        df['english_title'] = ''
        df['detected_language'] = ''
        df['translation_success'] = False
        df['processed_title'] = ''
        df['all_keywords'] = None
        df['keyword_count'] = 0
        
        for idx, row in df.iterrows():
            res = self.translate_title(row.get('title', ''))
            df.at[idx, 'english_title'] = res['english_title']
            df.at[idx, 'detected_language'] = res['detected_language']
            df.at[idx, 'translation_success'] = res['translation_success']
            df.at[idx, 'processed_title'] = self.create_processed_title(res['english_title'])
            kw = self.extract_keywords(res['english_title'])
            df.at[idx, 'all_keywords'] = kw
            df.at[idx, 'keyword_count'] = len(kw)
            
            if (idx + 1) % 50 == 0: print(f"  Progress: {idx + 1}/{len(df)} videos")
        
        return df

    def phase1_1_ner_extraction(self, df: pd.DataFrame, output_base: str = None) -> pd.DataFrame:
        """Phase 1.1: NER Extraction and frequency analysis"""
        print(f"\n{'='*70}\nPHASE 1.1: NER EXTRACTION\n{'='*70}")
        
        df['entities_person'] = ''
        df['entities_gpe'] = ''
        df['entities_org'] = ''
        entity_combinations = Counter()
        
        for idx, row in df.iterrows():
            eng = row.get('english_title', '')
            if not eng: continue
            ents = self.extract_entities(eng)
            
            all_found = []
            for label, col in [('PERSON', 'entities_person'), ('GPE', 'entities_gpe'), ('ORG', 'entities_org')]:
                found = sorted(list(set(ents[label])))
                if found:
                    all_found.extend(found)
                    df.at[idx, col] = ', '.join(found)
            
            unique_found = sorted(list(set(all_found)))
            if unique_found:
                for r in range(1, min(len(unique_found) + 1, 4)):
                    for combo in itertools.combinations(unique_found, r):
                        entity_combinations[combo] += 1
                if len(unique_found) > 3:
                    entity_combinations[tuple(unique_found)] += 1
            
            if (idx + 1) % 100 == 0: print(f"    Progress: {idx + 1}/{len(df)} titles")

        if output_base and entity_combinations:
            freq_file = f"{output_base}_step1_entity_frequencies.csv"
            pd.DataFrame([{'Entity_Combination': ' + '.join(c), 'Frequency': cnt} for c, cnt in entity_combinations.most_common()]).to_csv(freq_file, index=False)
            
        return df

    def analyze_ner_with_gemini(self, df: pd.DataFrame, output_base: str):
        """Analyze NER frequencies using Gemini to group entities into News Story Clusters"""
        if not self.gemini_api_key: return []
            
        print(f"\n{'='*70}\nPHASE 1.5: GEMINI ANALYSIS (gemini-flash-latest)\n{'='*70}")
        
        entity_combinations = Counter()
        for _, row in df.iterrows():
            ents = []
            for col in ['entities_person', 'entities_gpe', 'entities_org']:
                val = str(row.get(col, ''))
                if val: ents.extend(val.split(', '))
            unique_ents = sorted(list(set([x for x in ents if x.strip()])))
            if unique_ents:
                for r in range(1, min(len(unique_ents) + 1, 4)):
                    for combo in itertools.combinations(unique_ents, r):
                        entity_combinations[combo] += 1
                        
        filtered_combos = {c: cnt for c, cnt in entity_combinations.items() if cnt >= 5}
        if not filtered_combos: return []

        combos_text = "\n".join([f"{' + '.join(c)}: {cnt}" for c, cnt in sorted(filtered_combos.items(), key=lambda x: x[1], reverse=True)])
        
        prompt = f"""Group these entity combinations into "News Story Clusters". Focus on shared entities and overlapping context. 
Avoid over-generalization. Rejected generic regions or topics with no specific named entity.
        
Output JSON:
[
  {{
    "cluster_entities": [...],
    "source_combinations": [...],
    "reasoning": "...",
    "search_query": "..."
  }}
]

ENTITY COMBINATIONS:
{combos_text}"""

        try:
            genai.configure(api_key=self.gemini_api_key)
            model = genai.GenerativeModel('gemini-flash-latest', generation_config={"response_mime_type": "application/json"})
            response = model.generate_content(prompt)
            
            try:
                result = json.loads(response.text)
            except json.JSONDecodeError:
                text = response.text
                if "```json" in text: text = text.split("```json")[1].split("```")[0].strip()
                result = json.loads(text)
            
            # Log token usage
            usage = response.usage_metadata
            print(f"    [Usage] Input: {usage.prompt_token_count}, Output: {usage.candidates_token_count}, Total: {usage.total_token_count}")
            
            formatted_data = []
            clusters = result if isinstance(result, list) else result.get('clusters', [])
            for c in clusters:
                formatted_data.append({
                    'Cluster Entities': ', '.join(c.get('cluster_entities', [])),
                    'Source Combinations': '; '.join(c.get('source_combinations', [])),
                    'Reasoning': c.get('reasoning', ''),
                    'Search Query': c.get('search_query', '')
                })
            
            if formatted_data:
                pd.DataFrame(formatted_data).to_csv(f"{output_base}_story_clusters.csv", index=False)
                return formatted_data
        except Exception as e:
            print(f"  ✗ Gemini Error: {e}")
        return []

    def _search_gemini_rest(self, prompt: str, model_name: str = "gemini-1.5-flash") -> str:
        """Call Gemini REST API directly to use Google Search grounding tool"""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={self.gemini_api_key}"
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "response_mime_type": "application/json"
            }
        }
        
        headers = {
            "Content-Type": "application/json"
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            if response.status_code != 200:
                raise Exception(f"REST API Error {response.status_code}: {response.text}")
                
            res_json = response.json()
            return res_json['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            raise Exception(f"REST Search Failed: {str(e)}")

    def search_news_for_clusters(
        self,
        clusters: List[Dict],
        output_base: str,
        registry_path: str = "story_registry.json",
        stale_hours: int = 24,
        batch_id: Optional[str] = None,
    ):
        """
        Phase 1.6: Find recent news coverage for each entity cluster using Gemini Search.
        """
        if not self.gemini_api_key:
            print("  ! Skipping News Search (API key missing)")
            return []

        if not clusters:
            print("  ! No clusters to search for news.")
            return []

        if batch_id is None:
            batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        today = datetime.now().strftime("%Y-%m-%d")
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

        print(f"\n{'='*70}")
        print(f"PHASE 1.6: GEMINI NEWS SEARCH  |  batch: {batch_id}")
        print(f"{'='*70}")

        # ── Load and age the registry ──────────────────────────────────────────
        registry = self._load_registry(registry_path)
        registry = self._mark_stale_stories(registry, stale_hours=stale_hours)
        active_stories = self._active_stories_summary(registry)
        print(f"  Registry: {len(registry['stories'])} total, "
              f"{len(active_stories)} active/stale")

        # ── Configure Gemini ───────────────────────────────────────────────────
        genai.configure(api_key=self.gemini_api_key)

        match_model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config={"response_mime_type": "application/json"},
        )
        # Use REST model name
        rest_model = "gemini-flash-latest"

        coverage_results = []

        for i, cluster in enumerate(clusters, 1):
            entities = cluster.get("Cluster Entities", "")
            if not entities:
                continue

            print(f"\n  [{i}/{len(clusters)}] {entities[:70]}...")

            # ── Step A: Registry matching ──────────────────────────────────────
            # ... (matching logic stays same) ...
            match_result = {
                "decision": "new_story",
                "matched_story_id": None,
                "reasoning": "No active stories",
            }
            if active_stories:
                try:
                    match_response = match_model.generate_content(
                        self._build_matching_prompt(entities, active_stories)
                    )
                    match_result = self._parse_json_response(match_response.text)
                except Exception as e:
                    print(f"    ! Matching error: {e}")

            decision = match_result.get("decision", "new_story")
            matched_story_id = match_result.get("matched_story_id")

            # ── Step B: Route by decision ──────────────────────────────────────

            if decision == "matched_no_update":
                matched_story = next((s for s in registry["stories"] if s["story_id"] == matched_story_id), None)
                if matched_story:
                    latest_ev = matched_story["timeline"][-1] if matched_story.get("timeline") else {}
                    coverage_results.append({
                        "entities": entities.split(", "), "decision": "matched_no_update",
                        "story_id": matched_story_id, "event_id": latest_ev.get("event_id"),
                        "story_title": matched_story["story_title"], "event_title": latest_ev.get("event_title"),
                        "keywords": matched_story["keywords"], "event_keywords": latest_ev.get("event_keywords", {}),
                        "articles": [], "confidence": "high", "note": "Reused existing event"
                    })
                    print(f"    → Reusing: '{matched_story['story_title']}'")
                    continue

            # Need to search for new info (either new story or new development)
            print(f"    → Grounded search ({decision})...")
            try:
                if decision == "matched_new_development":
                    matched_story = next((s for s in registry["stories"] if s["story_id"] == matched_story_id), None)
                    prompt = self._build_news_search_prompt(entities, today, yesterday, existing_story=matched_story)
                else:
                    prompt = self._build_news_search_prompt(entities, today, yesterday)

                # USE REST API FOR GROUNDED SEARCH
                res_text = self._search_gemini_rest(prompt, model_name=rest_model)
                search_result = self._parse_json_response(res_text)

                if search_result.get("story_title"):
                    if decision == "matched_new_development" and matched_story:
                        matched_story, new_event_id = self._append_development(matched_story, search_result, batch_id, today)
                        new_ev = matched_story["timeline"][-1]
                        result = {
                            **search_result, "decision": "matched_new_development",
                            "story_id": matched_story_id, "event_id": new_event_id,
                            "story_title": matched_story["story_title"], "event_title": new_ev.get("event_title"),
                            "keywords": matched_story["keywords"], "event_keywords": new_ev.get("event_keywords", {}),
                        }
                    else:
                        new_story = self._create_new_story(search_result, batch_id, today)
                        registry["stories"].append(new_story)
                        first_ev = new_story["timeline"][0]
                        result = {
                            **search_result, "decision": "new_story",
                            "story_id": new_story["story_id"], "event_id": first_ev["event_id"],
                            "story_title": new_story["story_title"], "event_title": first_ev["event_title"],
                            "keywords": new_story["keywords"], "event_keywords": first_ev.get("event_keywords", {}),
                        }
                        print(f"    ✓ Created: '{new_story['story_title']}'")
                else:
                    result = {**search_result, "decision": "rejected"}
                    print(f"    – Rejected: {search_result.get('rejection_reason', 'no coverage found')}")
                
                coverage_results.append(result)

            except Exception as e:
                print(f"    ✗ Grounded search error: {e}")
                coverage_results.append({
                    "entities": entities.split(", "), "story_title": None,
                    "rejection_reason": f"REST API Error: {str(e)}",
                    "keywords": {"high": [], "medium": [], "low": []},
                    "event_keywords": {"high": [], "medium": [], "low": []},
                    "articles": [], "confidence": "low",
                })
            
            # Avoid Gemini 15 RPM Rate Limit
            time.sleep(5)

        # ── Save registry ──────────────────────────────────────────────────────
        self._save_registry(registry, registry_path)
        total = len(registry["stories"])
        active = sum(1 for s in registry["stories"] if s.get("status") == "active")
        print(f"\n  ✓ Registry → {registry_path}  ({total} total, {active} active)")

        # ── Save per-batch JSON ────────────────────────────────────────────────
        json_output = f"{output_base}_step6_story_coverage.json"
        with open(json_output, "w", encoding="utf-8") as f:
            json.dump(coverage_results, f, indent=4, ensure_ascii=False)
        print(f"  ✓ Batch JSON → {json_output}")

        # ── Save per-batch CSV ─────────────────────────────────────────────────
        csv_output = f"{output_base}_step6_story_coverage.csv"
        csv_data = []
        for res in coverage_results:
            entities_val = res.get("entities", [])
            ev_kw = res.get("event_keywords", {})
            csv_data.append({
                "Decision": res.get("decision", ""),
                "Story ID": res.get("story_id", ""),
                "Event ID": res.get("event_id", ""),
                "Story Title": res.get("story_title", ""),
                "Event Title": res.get("event_title", ""),
                "Distinct Events": ", ".join(res.get("distinct_events", [])),
                "Entities": ", ".join(
                    entities_val if isinstance(entities_val, list) else [entities_val]
                ),
                "Confidence": res.get("confidence", ""),
                "Rejection Reason": res.get("rejection_reason", res.get("note", "")),
                "Story High KW": ", ".join(res.get("keywords", {}).get("high", [])),
                "Story Medium KW": ", ".join(res.get("keywords", {}).get("medium", [])),
                "Story Low KW": ", ".join(res.get("keywords", {}).get("low", [])),
                "Event High KW": ", ".join(ev_kw.get("high", [])),
                "Event Medium KW": ", ".join(ev_kw.get("medium", [])),
                "Event Low KW": ", ".join(ev_kw.get("low", [])),
                "Article Headlines": "; ".join(
                    a.get("headline", "") for a in res.get("articles", [])
                ),
                "Article URLs": "; ".join(
                    a.get("url", "") for a in res.get("articles", [])
                ),
            })

        if csv_data:
            pd.DataFrame(csv_data).to_csv(csv_output, index=False)
            print(f"  ✓ Batch CSV → {csv_output}")

        return coverage_results
    
    # ==================== MAIN PIPELINE ====================
    
    def run_pipeline(self, input_file: str):
        """Run standalone identification pipeline"""
        print(f"\nLoading input file: {input_file}")
        df = pd.read_excel(input_file)
        base_name = os.path.splitext(input_file)[0]
        
        # --- FIX: Normalize columns so the pipeline doesn't break ---
        rename_map = {}
        for col in df.columns:
            col_lower = col.strip().lower()
            if col_lower == 'title':
                rename_map[col] = 'title'
            elif col_lower == 'video id':
                rename_map[col] = 'video_id'
        if rename_map:
            df = df.rename(columns=rename_map)
            
        # --- FILTER: Keep only 1st April Data ---
        if 'Video Publish Date' in df.columns:
            mask = df['Video Publish Date'].astype(str).str.contains(r'\b0?1\s+Apr', regex=True, case=False, na=False)
            df = df[mask].reset_index(drop=True)
            print(f"  [Filtered] Processing {len(df)} videos from 1st April.")
        
        # Step 1: Translate
        s1_file = f"{base_name}_step1_translate_results.csv"
        if os.path.exists(s1_file): df = pd.read_csv(s1_file)
        else:
            df = self.phase1_translate_extract(df, base_name)
            df.to_csv(s1_file, index=False)
            
        # Step 1.1: NER
        s1_1_file = f"{base_name}_step1_1_ner_results.csv"
        if os.path.exists(s1_1_file): df = pd.read_csv(s1_1_file)
        else:
            df = self.phase1_1_ner_extraction(df, base_name)
            df.to_csv(s1_1_file, index=False)
            
        # Step 1.5: Clusters
        clusters = self.analyze_ner_with_gemini(df, base_name)
        
        # Step 1.6: News Search
        if clusters: self.search_news_for_clusters(clusters, base_name)
        
        # Step 2: Tag Videos (New!)
        print(f"\n{'='*70}\nSTEP 2: TAG VIDEOS TO STORY TIMELINE\n{'='*70}")
        df = self.tag_videos_batch(df)
        
        self.save_results(df, input_file)
        print(f"\n✓ Pipeline Complete! Results saved.")
        return df
    
    def save_results(self, df: pd.DataFrame, input_file: str):
        """Save results to CSV file"""
        res_file = f"{os.path.splitext(input_file)[0]}_identification_results.csv"
        df_out = df.copy()
        
        # Flatten story_tag if it exists
        if 'story_tag' in df_out.columns:
            def flatten_tag(tag, key):
                if isinstance(tag, dict):
                    return tag.get(key, '')
                return ''
            
            df_out['matched_story_id'] = df_out['story_tag'].apply(lambda x: flatten_tag(x, 'story_id'))
            df_out['matched_story_title'] = df_out['story_tag'].apply(lambda x: flatten_tag(x, 'story_title'))
            df_out['matched_event_id'] = df_out['story_tag'].apply(lambda x: flatten_tag(x, 'event_id'))
            df_out['matched_event_title'] = df_out['story_tag'].apply(lambda x: flatten_tag(x, 'event_title'))
            df_out['match_score'] = df_out['story_tag'].apply(lambda x: flatten_tag(x, 'score'))
            
            # Drop the original dict column for CSV
            df_out = df_out.drop(columns=['story_tag'])

        if 'all_keywords' in df_out.columns:
            df_out['all_keywords'] = df_out['all_keywords'].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x) if pd.notna(x) else '')
            
        df_out.to_csv(res_file, index=False)
        print(f"  ✓ Full results → {res_file}")

        # Final cleaner output for user
        final_clean_file = f"{os.path.splitext(input_file)[0]}_final_summary.csv"
        
        final_cols = {
            'video_id': 'video_id',
            'title': 'original_title',
            'english_title': 'translated_title',
            'matched_story_title': 'story_name',
            'matched_event_title': 'event_name'
        }
        
        # Ensure columns exist before subsetting
        existing_cols = [c for c in final_cols.keys() if c in df_out.columns]
        df_clean = df_out[existing_cols].copy()
        
        # Rename to requested headers
        df_clean = df_clean.rename(columns={k: v for k, v in final_cols.items() if k in existing_cols})
        
        # Fill missing columns with empty strings if they don't exist
        for target_col in final_cols.values():
            if target_col not in df_clean.columns:
                df_clean[target_col] = ''
                
        # Reorder to user preference
        preferred_order = ['video_id', 'original_title', 'translated_title', 'story_name', 'event_name']
        df_clean = df_clean[preferred_order]
        
        df_clean.to_csv(final_clean_file, index=False)
        print(f"  ✓ User summary → {final_clean_file}")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Story identification pipeline - stops after news search grounding')
    parser.add_argument('--input-file', required=False, default='23Apr.xlsx', help='Input Excel file')
    parser.add_argument('--groq-api-key', required=False, help='Groq API key')
    parser.add_argument('--gemini-api-key', required=False, help='Gemini API key')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    groq_key = args.groq_api_key or os.getenv('GROQ_API_KEY')
    gemini_key = args.gemini_api_key or os.getenv('GEMINI_API_KEY')
    
    categorizer = VideoCategorizer(groq_api_key=groq_key, gemini_api_key=gemini_key)
    print(f"  Input: {args.input_file}\n  Groq: {'Enabled' if groq_key else 'Disabled'}\n  Gemini: {'Enabled' if gemini_key else 'Disabled'}\n")
    
    try:
        categorizer.run_pipeline(args.input_file)
        print("\n✓ SUCCESS!")
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)