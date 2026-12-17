-- VISION AI Phase 2: Cloudflare R2 private evidence metadata + registered gate devices.
-- ADDITIVE ONLY. Nothing in the Phase 1 `transport_portal` schema is altered, dropped or moved.

create table if not exists public.campus_devices (
    id                     uuid primary key default gen_random_uuid(),
    device_id              text not null unique check (device_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'),
    campus_id              text not null check (campus_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    gate_id                text not null check (gate_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    name                   text not null default '',
    platform               text not null default '',
    agent_version          text not null default '',
    key_id                 text unique,
    key_hash               text,
    activation_code_hash   text,
    activation_expires_at  timestamptz,
    activated_at           timestamptz,
    revoked_at             timestamptz,
    revoked_reason         text not null default '',
    last_seen_at           timestamptz,
    created_by             text not null default '',
    created_at             timestamptz not null default now(),
    updated_at             timestamptz not null default now(),
    check ((key_id is null) = (key_hash is null)),
    check (key_hash is null or key_hash ~ '^[0-9a-f]{64}$')
);
create index if not exists idx_campus_devices_campus on public.campus_devices (campus_id, gate_id);

create table if not exists public.device_request_nonces (
    device_row_id  uuid not null references public.campus_devices(id) on delete cascade,
    nonce          text not null check (char_length(nonce) between 8 and 128),
    seen_at        timestamptz not null default now(),
    primary key (device_row_id, nonce)
);
create index if not exists idx_device_nonces_seen on public.device_request_nonces (seen_at);

create table if not exists public.event_media (
    id                uuid primary key default gen_random_uuid(),
    event_id          text not null check (event_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'),
    campus_id         text not null check (campus_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    gate_id           text not null check (gate_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    camera_id         text not null default '',
    kind              text not null check (kind in ('full-frame', 'vehicle-crop', 'plate-crop', 'event-video')),
    bucket            text not null default 'vision-ai-evidence',
    storage_key       text not null unique,
    content_type      text not null,
    file_name         text not null default '',
    bytes_expected    bigint not null check (bytes_expected > 0),
    bytes_uploaded    bigint,
    sha256_expected   text not null check (sha256_expected ~ '^[0-9a-f]{64}$'),
    sha256_uploaded   text check (sha256_uploaded is null or sha256_uploaded ~ '^[0-9a-f]{64}$'),
    upload_mode       text not null default 'single' check (upload_mode in ('single', 'multipart')),
    upload_id         text,
    attempt           integer not null default 1 check (attempt >= 1),
    status            text not null default 'uploading' check (status in ('uploading', 'ready', 'failed', 'deleted')),
    error             text not null default '',
    retention_class   text not null default 'event' check (retention_class in ('event', 'continuous')),
    expires_at        timestamptz,
    metadata          jsonb not null default '{}'::jsonb,
    created_by        uuid references public.campus_devices(id) on delete set null,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now(),
    uploaded_at       timestamptz,
    verified_at       timestamptz,
    deleted_at        timestamptz
);
create index if not exists idx_event_media_event on public.event_media (event_id, kind);
create index if not exists idx_event_media_campus on public.event_media (campus_id, created_at desc);
create index if not exists idx_event_media_status on public.event_media (status);
create unique index if not exists uq_event_media_event_kind on public.event_media (event_id, kind);

create table if not exists public.continuous_recordings (
    id                uuid primary key default gen_random_uuid(),
    campus_id         text not null check (campus_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    gate_id           text not null check (gate_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    camera_id         text not null check (camera_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'),
    recording_date    date not null,
    kind              text not null default 'continuous-recording' check (kind = 'continuous-recording'),
    bucket            text not null default 'vision-ai-evidence',
    storage_key       text not null unique,
    content_type      text not null,
    file_name         text not null default '',
    bytes_expected    bigint not null check (bytes_expected > 0),
    bytes_uploaded    bigint,
    sha256_expected   text not null check (sha256_expected ~ '^[0-9a-f]{64}$'),
    sha256_uploaded   text check (sha256_uploaded is null or sha256_uploaded ~ '^[0-9a-f]{64}$'),
    upload_mode       text not null default 'single' check (upload_mode in ('single', 'multipart')),
    upload_id         text,
    attempt           integer not null default 1 check (attempt >= 1),
    status            text not null default 'uploading' check (status in ('uploading', 'ready', 'failed', 'deleted')),
    error             text not null default '',
    expires_at        timestamptz,
    metadata          jsonb not null default '{}'::jsonb,
    created_by        uuid references public.campus_devices(id) on delete set null,
    created_at        timestamptz not null default now(),
    updated_at        timestamptz not null default now(),
    uploaded_at       timestamptz,
    verified_at       timestamptz,
    deleted_at        timestamptz
);
create index if not exists idx_continuous_camera_date on public.continuous_recordings (campus_id, gate_id, camera_id, recording_date desc);
create index if not exists idx_continuous_status on public.continuous_recordings (status);

create or replace function public.vision_ai_touch_updated_at()
returns trigger language plpgsql set search_path = public as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists trg_campus_devices_touch on public.campus_devices;
create trigger trg_campus_devices_touch before update on public.campus_devices for each row execute function public.vision_ai_touch_updated_at();
drop trigger if exists trg_event_media_touch on public.event_media;
create trigger trg_event_media_touch before update on public.event_media for each row execute function public.vision_ai_touch_updated_at();
drop trigger if exists trg_continuous_recordings_touch on public.continuous_recordings;
create trigger trg_continuous_recordings_touch before update on public.continuous_recordings for each row execute function public.vision_ai_touch_updated_at();

create or replace function public.vision_ai_event_lookup(p_event_id text)
returns table (event_id text, gate text, camera_id text, flagged boolean, demo boolean)
language sql stable security definer set search_path = transport_portal, public as $$
    select e._id::text, e.gate, e.camera_id, e.flagged, e.demo
    from transport_portal.events e
    where e._id = p_event_id
    limit 1;
$$;
revoke all on function public.vision_ai_event_lookup(text) from public, anon, authenticated;
grant execute on function public.vision_ai_event_lookup(text) to service_role;

create or replace function public.vision_ai_claim_nonce(p_device uuid, p_nonce text)
returns boolean language plpgsql security definer set search_path = public as $$
begin
    insert into public.device_request_nonces (device_row_id, nonce)
    values (p_device, p_nonce)
    on conflict (device_row_id, nonce) do nothing;
    return found;
end;
$$;
revoke all on function public.vision_ai_claim_nonce(uuid, text) from public, anon, authenticated;
grant execute on function public.vision_ai_claim_nonce(uuid, text) to service_role;

create or replace function public.vision_ai_cleanup_nonces(p_keep_seconds integer default 900)
returns integer language sql security definer set search_path = public as $$
    with gone as (
        delete from public.device_request_nonces
        where seen_at < now() - make_interval(secs => greatest(p_keep_seconds, 60))
        returning 1
    )
    select count(*)::integer from gone;
$$;
revoke all on function public.vision_ai_cleanup_nonces(integer) from public, anon, authenticated;
grant execute on function public.vision_ai_cleanup_nonces(integer) to service_role;

create table if not exists public.vision_ai_meta (
    key         text primary key,
    value       jsonb not null,
    updated_at  timestamptz not null default now()
);
alter table public.vision_ai_meta enable row level security;
revoke all on public.vision_ai_meta from anon, authenticated;
grant select, insert, update on public.vision_ai_meta to service_role;
insert into public.vision_ai_meta (key, value)
values ('phase2', '{"version": 1, "r2_bucket": "vision-ai-evidence", "worker": "vision-ai-api", "prefix": "campus/{campus_id}/gates/{gate_id}/"}'::jsonb)
on conflict (key) do update set value = excluded.value, updated_at = now();

comment on table public.event_media is 'Phase 2: private Cloudflare R2 evidence objects; ready only after Worker verification (size + SHA-256).';
comment on table public.continuous_recordings is 'Phase 2: private Cloudflare R2 continuous camera recordings (lifecycle-managed).';
comment on table public.campus_devices is 'Phase 2: registered campus gate devices with individual revocable credentials.';
comment on table public.vision_ai_meta is 'Phase 2: deployment metadata for the vision-ai-api Worker (service_role only).';