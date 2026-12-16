-- Phase 2 hardening: Supabase default privileges grant ALL on new public views to anon/authenticated.
-- Views must be read-only for signed-in users.

revoke all on public.campus_devices_status from anon, authenticated;
grant select on public.campus_devices_status to authenticated;

revoke all on public.event_media_ready from anon, authenticated;
grant select on public.event_media_ready to authenticated;

-- Functions: no anonymous execution of Phase 2 helpers/RPCs.
revoke all on function public.vision_ai_jwt_claim(text) from public, anon;
grant execute on function public.vision_ai_jwt_claim(text) to authenticated, service_role;
revoke all on function public.vision_ai_touch_updated_at() from public, anon, authenticated;
grant execute on function public.vision_ai_touch_updated_at() to service_role;

-- Keep default privileges for future Phase 2 objects tight: revoke defaults on all existing
-- public tables from anon (belt and braces; Phase 2 only).
revoke all on all tables in schema public from anon;