-- ============================================================================
-- Cat Translator — Supabase Storage Setup
-- ============================================================================
-- Run this SQL in your Supabase project's SQL Editor AFTER creating the
-- storage bucket manually in Dashboard → Storage → New Bucket:
--   Name: cat-audio
--   Public: OFF (private)
--   File size limit: 10 MB
--   Allowed MIME types: audio/wav, audio/x-wav, audio/wave
-- ============================================================================

-- ── Storage Policies ─────────────────────────────────────────────────────────
-- Files are stored as: {user_id}/{filename}
-- Each user can only access their own folder.

-- Users can upload audio to their own folder
CREATE POLICY "Users upload own audio"
    ON storage.objects
    FOR INSERT
    WITH CHECK (
        bucket_id = 'cat-audio'
        AND auth.uid()::text = (storage.foldername(name))[1]
    );

-- Users can read/download their own audio
CREATE POLICY "Users read own audio"
    ON storage.objects
    FOR SELECT
    USING (
        bucket_id = 'cat-audio'
        AND auth.uid()::text = (storage.foldername(name))[1]
    );

-- Users can delete their own audio
CREATE POLICY "Users delete own audio"
    ON storage.objects
    FOR DELETE
    USING (
        bucket_id = 'cat-audio'
        AND auth.uid()::text = (storage.foldername(name))[1]
    );
