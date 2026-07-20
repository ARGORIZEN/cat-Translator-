-- ============================================================================
-- Cat Translator — Supabase Database Schema
-- ============================================================================
-- Run this SQL in your Supabase project's SQL Editor (Dashboard → SQL Editor)
-- This creates the translations table with Row Level Security (RLS) so each
-- user can only see their own translation history.
-- ============================================================================

-- ── Translations Table ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS translations (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_id UUID REFERENCES auth.users(id) ON DELETE CASCADE,
    predicted_class TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence FLOAT NOT NULL,
    probabilities JSONB,
    message TEXT,
    audio_filename TEXT,
    audio_storage_path TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);

-- ── Row Level Security ───────────────────────────────────────────────────────
-- Enable RLS so users can only access their own data
ALTER TABLE translations ENABLE ROW LEVEL SECURITY;

-- Users can view their own translations
CREATE POLICY "Users can view own translations"
    ON translations
    FOR SELECT
    USING (auth.uid() = user_id);

-- Users can insert their own translations
CREATE POLICY "Users can insert own translations"
    ON translations
    FOR INSERT
    WITH CHECK (auth.uid() = user_id);

-- Users can delete their own translations
CREATE POLICY "Users can delete own translations"
    ON translations
    FOR DELETE
    USING (auth.uid() = user_id);

-- ── Index for fast user lookups ──────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_translations_user_id
    ON translations(user_id);

CREATE INDEX IF NOT EXISTS idx_translations_created_at
    ON translations(created_at DESC);
