-- VISION AI Phase 2: Row Level Security and least-privilege grants for the Phase 2 tables.
-- ADDITIVE ONLY. No existing Phase 1 object, policy or grant is touched, disabled or modified.

alter table public.campus_devices          enable row level security;
alter table public.device_request_nonces   enable row level security;
alter table public.event_media             enable row level security;
alter table public.continuous_recordings   enable row level security;

revoke all on public.campus_devices        from anon, authenticated;
revoke all on public.device_request_nonces from anon, authenticated;
revoke all on public.event_media           from anon, authenticated;
revoke all on public.continuous_recordings from anon, authenticated;
revoke all on public.vision_ai_meta        from anon, authenticated;

grant usage on schema public to service_role;
grant all on public.campus_devices        to service_role;
grant all on public.device_request_nonces to service_role;
grant all on public.event_media           to service_role;
grant all on public.continuous_recordings to service_role;

create or replace function public.vision_ai_jwt_claim(claim text)
returns text language sql stable set search_path = public as $$
    select coalesce(
        nullif(auth.jwt() -> 'app_metadata' ->> claim, ''),
        nullif(auth.jwt() -> 'user_metadata' ->> claim, ''),
        ''
    );
$$;
grant execute on function public.vision_ai_jwt_claim(text) to authenticated, service_role;

drop policy if exists event_media_select_campus on public.event_media;
create policy event_media_select_campus on public.event_media
    for select to authenticated
    using (campus_id = public.vision_ai_jwt_claim('campus_id'));

drop policy if exists continuous_select_campus on public.continuous_recordings;
create policy continuous_select_campus on public.continuous_recordings
    for select to authenticated
    using (campus_id = public.vision_ai_jwt_claim('campus_id'));

drop policy if exists campus_devices_admin_select on public.campus_devices;
create policy campus_devices_admin_select on public.campus_devices
    for select to authenticated
    using (
        campus_id = public.vision_ai_jwt_claim('campus_id')
        and public.vision_ai_jwt_claim('role') in ('admin', 'head_admin')
    );

grant select (
    id, device_id, campus_id, gate_id, name, platform, agent_version,
    activated_at, revoked_at, revoked_reason, last_seen_at, created_at, updated_at
) on public.campus_devices to authenticated;

create or replace view public.campus_devices_status
with (security_invoker = true) as
select id, device_id, campus_id, gate_id, name, platform, agent_version,
       activated_at, revoked_at, revoked_reason, last_seen_at, created_at, updated_at
from public.campus_devices;
revoke all on public.campus_devices_status from anon;
grant select on public.campus_devices_status to authenticated;

create or replace view public.event_media_ready
with (security_invoker = true) as
select id, event_id, campus_id, gate_id, camera_id, kind, storage_key, content_type,
       file_name, bytes_uploaded, sha256_uploaded, verified_at, expires_at
from public.event_media
where status = 'ready';
revoke all on public.event_media_ready from anon;
grant select on public.event_media_ready to authenticated;

comment on policy event_media_select_campus on public.event_media is
    'Phase 2: authenticated users read evidence metadata of their own campus only.';