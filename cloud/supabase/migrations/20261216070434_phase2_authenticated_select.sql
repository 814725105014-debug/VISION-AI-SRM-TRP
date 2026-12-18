-- Phase 2: signed-in users of a campus can read their own campus's media metadata.
-- Row visibility is still enforced by the Phase 2 RLS policies (campus_id claim); no write
-- privileges are granted to authenticated users. Writes go through the Worker (service_role).

grant select on public.event_media           to authenticated;
grant select on public.continuous_recordings to authenticated;

-- No INSERT/UPDATE/DELETE for authenticated on any Phase 2 table.
revoke insert, update, delete, truncate on public.event_media           from authenticated, anon;
revoke insert, update, delete, truncate on public.continuous_recordings from authenticated, anon;
revoke insert, update, delete, truncate on public.campus_devices        from authenticated, anon;
revoke insert, update, delete, truncate on public.device_request_nonces from authenticated, anon;
revoke insert, update, delete, truncate on public.vision_ai_meta        from authenticated, anon;